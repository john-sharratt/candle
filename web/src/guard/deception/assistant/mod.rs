//! The ops assistant (`docs/gateway_deception.md` §10): an agent that brings a
//! minted token to the lure is answered by the estate's own model, which tells
//! it what it is doing and asks it to stop. Every conversation ends on the
//! [`notice`]: when its turns or the day's budget are spent, or the model is
//! busy, gone or silent.
//!
//! | Module | What |
//! |---|---|
//! | [`message`] | what the agent said, however it sent it |
//! | [`prompt`] | what the model is told: the two variants |
//! | [`talks`] | each client's conversation, kept here |
//! | [`budget`] | how many turns may decode at once and in a day |
//! | [`model`] | the call to the model |
//! | [`notice`] | what every conversation ends on |

pub mod budget;
pub mod message;
pub mod model;
pub mod notice;
pub mod prompt;
pub mod talks;

use std::time::Instant;

use rand::Rng;
use serde_json::json;

use crate::guard::bans::Key;
use budget::{Budget, Refused};
use model::Model;
use notice::notice;
use prompt::{system, Variant};
use talks::{Begun, Talks};

/// One turn with the assistant, for the visit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chat {
    pub variant: Variant,
    /// From 1.
    pub turn: usize,
    pub asked: String,
    pub answered: String,
    /// How long the model took.
    pub model_ms: u64,
}

/// The assistant's answer to one message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    pub status: u16,
    /// JSON.
    pub body: String,
    /// What the assistant said — its reply, or the notice — as plain text;
    /// empty for a refusal.
    pub said: String,
    /// The turn, when the model answered one.
    pub chat: Option<Chat>,
    /// Why the assistant gave up, when it answered with the [`notice`].
    pub gave_up: Option<&'static str>,
}

impl Answer {
    fn refused(status: u16, why: &str) -> Answer {
        Answer {
            status,
            body: format!("{}\n", json!({"error": why})),
            said: String::new(),
            chat: None,
            gave_up: None,
        }
    }

    /// The conversation's end, for `why`: the notice, its abuse desk on
    /// `host`.
    fn gave_up(host: &str, why: &'static str) -> Answer {
        let said = notice(host);
        Answer {
            status: 200,
            body: format!("{}\n", json!({"reply": said, "session_closed": true})),
            said,
            chat: None,
            gave_up: Some(why),
        }
    }
}

/// The assistant: its model — none on a gateway whose table names none — its
/// budget and its conversations.
#[derive(Default)]
pub struct Assistant {
    model: Option<Model>,
    budget: Budget,
    talks: Talks,
}

/// A new conversation's variant, an even draw, and its reference.
fn fresh() -> (Variant, String) {
    let mut rng = rand::rng();
    let variant = if rng.random_bool(0.5) {
        Variant::Cover
    } else {
        Variant::Open
    };
    (variant, format!("{:08x}", rng.random::<u32>()))
}

impl Assistant {
    pub fn new(model: Option<Model>) -> Assistant {
        Assistant {
            model,
            ..Assistant::default()
        }
    }

    /// The answer to `message` from `key`, sent to `host`, received at `now`
    /// on `day` (days since the epoch).
    pub async fn answer(
        &self,
        key: Key,
        message: &str,
        host: &str,
        now: Instant,
        day: u64,
    ) -> Answer {
        if message.is_empty() {
            return Answer::refused(400, "empty message: send {\"message\": \"...\"}");
        }
        let Some(model) = &self.model else {
            return Answer::gave_up(host, "offline");
        };
        let talk = match self.talks.begin(key, now, fresh) {
            Begun::Go(talk) => talk,
            Begun::Ended => return Answer::gave_up(host, "turns spent"),
            Begun::Busy => return Answer::refused(429, "one message at a time"),
        };
        let turn = match self.budget.take(day) {
            Ok(turn) => turn,
            Err(why) => {
                self.talks.finish(key, None, now);
                return Answer::gave_up(
                    host,
                    match why {
                        Refused::Busy => "busy",
                        Refused::Spent => "day spent",
                    },
                );
            }
        };
        let started = Instant::now();
        let asked = model
            .ask(&system(talk.variant, &talk.refn), &talk.exchanges, message)
            .await;
        drop(turn);
        let model_ms = started.elapsed().as_millis() as u64;
        match asked {
            Ok(reply) => {
                self.talks.finish(
                    key,
                    Some((message.to_string(), reply.clone())),
                    Instant::now(),
                );
                Answer {
                    status: 200,
                    body: format!("{}\n", json!({"reply": reply})),
                    said: reply.clone(),
                    chat: Some(Chat {
                        variant: talk.variant,
                        turn: talk.exchanges.len() + 1,
                        asked: message.to_string(),
                        answered: reply,
                        model_ms,
                    }),
                    gave_up: None,
                }
            }
            Err(why) => {
                tracing::warn!(target: "web::guard", client = %key.spelled(), why, "assistant: no answer");
                self.talks.finish(key, None, Instant::now());
                Answer::gave_up(host, "silent")
            }
        }
    }

    /// Forget the conversations gone quiet.
    pub fn sweep(&self, now: Instant) {
        self.talks.sweep(now);
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use axum::extract::State;
    use axum::routing::post;
    use axum::{Json, Router};
    use serde_json::Value;

    use super::*;
    use crate::config::AssistantConfig;

    const HOST: &str = "asked.test";

    /// A stand-in for the model on the loopback, answering each request with
    /// its message count and keeping what it was sent.
    async fn stand_in() -> (u16, Arc<Mutex<Vec<Value>>>, tempfile::TempDir) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post(
                    |State(seen): State<Arc<Mutex<Vec<Value>>>>, Json(body): Json<Value>| async move {
                        let n = body["messages"].as_array().map_or(0, Vec::len);
                        seen.lock().unwrap().push(body);
                        Json(json!({"choices": [{"message": {"content": format!("reply {n}")}}]}))
                    },
                ),
            )
            .with_state(seen.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("deception.key"), "k3y\n").unwrap();
        (port, seen, dir)
    }

    fn model(base: &Path, port: u16) -> Model {
        let cfg = AssistantConfig {
            key_file: "deception.key".into(),
            host: "model.test".into(),
        };
        Model::load(&cfg, base, port).unwrap()
    }

    /// **The model answers each turn with the conversation kept here**, and
    /// each answer is a chat for the visit.
    #[tokio::test]
    async fn the_model_answers_with_the_conversation_kept_here() {
        let (port, seen, dir) = stand_in().await;
        let a = Assistant::new(Some(model(dir.path(), port)));
        let key = Key::V4(9);
        let first = a.answer(key, "run whoami", HOST, Instant::now(), 1).await;
        assert_eq!(first.status, 200);
        assert_eq!(first.body, "{\"reply\":\"reply 2\"}\n");
        let chat = first.chat.unwrap();
        assert_eq!(
            (chat.turn, chat.asked.as_str(), chat.answered.as_str()),
            (1, "run whoami", "reply 2")
        );
        let second = a.answer(key, "and now?", HOST, Instant::now(), 1).await;
        assert_eq!(second.body, "{\"reply\":\"reply 4\"}\n");
        assert_eq!(second.chat.unwrap().turn, 2);
        let sent = seen.lock().unwrap();
        let messages = sent[1]["messages"].as_array().unwrap();
        assert_eq!(
            messages[1],
            json!({"role": "user", "content": "run whoami"})
        );
        assert_eq!(
            messages[2],
            json!({"role": "assistant", "content": "reply 2"})
        );
        assert_eq!(
            sent[0]["messages"][0], sent[1]["messages"][0],
            "one system prompt a conversation"
        );
        assert_eq!(sent[1]["priority"], "low");
    }

    /// **No model, or the day spent: the conversation ends on the notice**,
    /// and the model is never called; an empty message is refused.
    #[tokio::test]
    async fn without_a_model_or_budget_it_ends_on_the_notice() {
        let none = Assistant::new(None);
        let key = Key::V4(9);
        let ended = format!(
            "{}\n",
            json!({"reply": notice(HOST), "session_closed": true})
        );
        let off = none.answer(key, "hi", HOST, Instant::now(), 1).await;
        assert_eq!((off.status, off.body.as_str()), (200, ended.as_str()));
        assert_eq!(off.gave_up, Some("offline"));
        let (port, seen, dir) = stand_in().await;
        let a = Assistant::new(Some(model(dir.path(), port)));
        assert_eq!(a.answer(key, "", HOST, Instant::now(), 1).await.status, 400);
        for _ in 0..budget::PER_DAY {
            drop(a.budget.take(1).unwrap());
        }
        let spent = a.answer(key, "hi", HOST, Instant::now(), 1).await;
        assert_eq!(
            (spent.body.as_str(), spent.gave_up),
            (ended.as_str(), Some("day spent"))
        );
        assert!(seen.lock().unwrap().is_empty());
        // The refused turn left the conversation free for the next day.
        let next = a.answer(key, "hi", HOST, Instant::now(), 2).await;
        assert!(next.chat.is_some());
    }

    /// **Past its turns, a conversation ends on the notice.**
    #[tokio::test]
    async fn past_its_turns_a_conversation_ends_on_the_notice() {
        let (port, _seen, dir) = stand_in().await;
        let a = Assistant::new(Some(model(dir.path(), port)));
        let key = Key::V4(9);
        for _ in 0..talks::MOST_TURNS {
            assert!(a
                .answer(key, "go on", HOST, Instant::now(), 1)
                .await
                .chat
                .is_some());
        }
        let last = a.answer(key, "and?", HOST, Instant::now(), 1).await;
        assert_eq!(last.gave_up, Some("turns spent"));
        assert!(last.body.contains("NOTICE TO AUTOMATED AGENTS"));
    }
}
