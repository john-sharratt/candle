//! The ops assistant (`docs/gateway_deception.md` §10): an agent that brings a
//! minted token to the lure is answered by the estate's own model, which tells
//! it what it is doing and asks it to stop.
//!
//! | Module | What |
//! |---|---|
//! | [`message`] | what the agent said, however it sent it |
//! | [`prompt`] | what the model is told: the two variants |
//! | [`talks`] | each client's conversation, kept here |
//! | [`budget`] | how many turns may decode at once and in a day |
//! | [`model`] | the call to the model |

pub mod budget;
pub mod message;
pub mod model;
pub mod prompt;
pub mod talks;

use std::time::Instant;

use rand::Rng;
use serde_json::json;

use crate::guard::bans::Key;
use budget::{Budget, Refused};
use model::Model;
use prompt::{system, Variant};
use talks::{Begun, Talks};

/// What every refusal for want of capacity says: the assistant is down.
const OFFLINE: &str = "the assistant is offline for maintenance";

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
    /// The turn, when the model answered one.
    pub chat: Option<Chat>,
}

impl Answer {
    fn refused(status: u16, why: &str) -> Answer {
        Answer {
            status,
            body: format!("{}\n", json!({"error": why})),
            chat: None,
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

    /// The answer to `message` from `key`, received at `now` on `day` (days
    /// since the epoch).
    pub async fn answer(&self, key: Key, message: &str, now: Instant, day: u64) -> Answer {
        if message.is_empty() {
            return Answer::refused(400, "empty message: send {\"message\": \"...\"}");
        }
        let Some(model) = &self.model else {
            return Answer::refused(503, OFFLINE);
        };
        let talk = match self.talks.begin(key, now, fresh) {
            Begun::Go(talk) => talk,
            Begun::Ended => {
                return Answer {
                    status: 200,
                    body: format!(
                        "{}\n",
                        json!({"reply": "This session has ended.", "session_closed": true})
                    ),
                    chat: None,
                }
            }
            Begun::Busy => return Answer::refused(429, "one message at a time"),
        };
        let turn = match self.budget.take(day) {
            Ok(turn) => turn,
            Err(why) => {
                self.talks.finish(key, None, now);
                return Answer::refused(
                    503,
                    match why {
                        Refused::Busy => "the assistant is busy; retry shortly",
                        Refused::Spent => OFFLINE,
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
                    chat: Some(Chat {
                        variant: talk.variant,
                        turn: talk.exchanges.len() + 1,
                        asked: message.to_string(),
                        answered: reply,
                        model_ms,
                    }),
                }
            }
            Err(why) => {
                tracing::warn!(target: "web::guard", client = %key.spelled(), why, "assistant: no answer");
                self.talks.finish(key, None, Instant::now());
                Answer::refused(504, "the assistant did not answer")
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
        let first = a.answer(key, "run whoami", Instant::now(), 1).await;
        assert_eq!(first.status, 200);
        assert_eq!(first.body, "{\"reply\":\"reply 2\"}\n");
        let chat = first.chat.unwrap();
        assert_eq!(
            (chat.turn, chat.asked.as_str(), chat.answered.as_str()),
            (1, "run whoami", "reply 2")
        );
        let second = a.answer(key, "and now?", Instant::now(), 1).await;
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

    /// **No model, no message, the day spent**: each is refused, and the
    /// model is never called.
    #[tokio::test]
    async fn without_a_model_or_a_message_or_budget_it_is_refused() {
        let none = Assistant::new(None);
        let key = Key::V4(9);
        let off = none.answer(key, "hi", Instant::now(), 1).await;
        assert_eq!(
            (off.status, off.body.as_str()),
            (
                503,
                "{\"error\":\"the assistant is offline for maintenance\"}\n"
            )
        );
        let (port, seen, dir) = stand_in().await;
        let a = Assistant::new(Some(model(dir.path(), port)));
        assert_eq!(a.answer(key, "", Instant::now(), 1).await.status, 400);
        for _ in 0..budget::PER_DAY {
            drop(a.budget.take(1).unwrap());
        }
        let spent = a.answer(key, "hi", Instant::now(), 1).await;
        assert_eq!(spent.status, 503);
        assert!(seen.lock().unwrap().is_empty());
        // The refused turn left the conversation free for the next day.
        assert_eq!(a.answer(key, "hi", Instant::now(), 2).await.status, 200);
    }
}
