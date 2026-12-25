//! Asking Zen (§5.2, §9): one chat completion through the gateway, as the
//! service `zenj` (a service key, as yenbot acts as itself), on the night's
//! own conversation — so every choice and its reason stays before Zen through
//! the night. No tools and no thinking: Zen chooses from what it is given,
//! inside a deadline, and a call that misses it is not waited for. The
//! night's pick is asked over its knowledge base (`ascent::pick`); a plain
//! question (`ask`) is a system prompt and a user line.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use reqwest::StatusCode;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::ascent::pick;
use crate::ascent::Question;
use crate::clock;

/// What ZenJ needs to reach Zen.
#[derive(Debug, Clone, Deserialize)]
pub struct ZenCfg {
    /// The gateway, `http://127.0.0.1`.
    pub gateway: String,
    /// The site zend is served at, named in `Host`.
    pub host: String,
    /// The service key's file (`web/secrets/zenj.key`).
    pub key_file: PathBuf,
    /// The night the conversation is kept for, `2026-12-31`: the conversation
    /// itself is [`conv_id`] of it.
    pub night: String,
    /// The minutes after its last turn that zend deletes a conversation of
    /// ZenJ's, whatever became of ZenJ (`docs/zenj.md` §5.2).
    #[serde(default = "an_hour")]
    pub delete_after_idle_min: u32,
}

fn an_hour() -> u32 {
    60
}

/// How long a choice may take. A pick is asked as the playing track comes on
/// air, minutes before its answer is needed, and the first of a night opens
/// its conversation, half a minute's work; when the next is needed sooner the
/// brain takes the shortlist's best without waiting (`brain::run`).
pub const DEADLINE: Duration = Duration::from_secs(90);

pub struct Zen {
    cfg: ZenCfg,
    key: String,
    http: reqwest::Client,
    /// How many of the night's conversations zend has failed a turn on, or no
    /// longer has, each left for a fresh one.
    left: AtomicU32,
}

/// The identity the gateway gives a request bearing ZenJ's service key.
const PROVIDER: &str = "service-key";
const SUBJECT: &str = "service:zenj";

/// The key ZenJ's records are kept under, as zend derives a caller's: the
/// first 16 hex digits of `sha256(provider \0 subject)`.
pub fn owner_key() -> String {
    let digest = Sha256::digest(format!("{PROVIDER}\0{SUBJECT}").as_bytes());
    digest[..8].iter().map(|b| format!("{b:02x}")).collect()
}

/// The conversation `night` is kept on. It names ZenJ as its owner, because
/// zend opens a conversation to anyone below an admin only when its id names
/// them (`zend::mcp::ownership`), and `service:zenj` is a user.
pub fn conv_id(night: &str) -> String {
    format!("mcp:{}:zenj/{night}", owner_key())
}

/// The request's body.
pub fn body(conversation: &str, system: &str, user: &str) -> Value {
    json!({
        "model": "zen-code",
        "conv_id": conversation,
        "stream": false,
        "think": false,
        "tools": "none",
        "max_tokens": 200,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    })
}

/// The reply's text: the first choice's message, with any thinking taken
/// out.
pub fn answer(text: &str) -> Result<String, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("{e}: {text}"))?;
    let content = v["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| format!("no answer in {text}"))?;
    let content = match content.find("</think>") {
        Some(at) => &content[at + "</think>".len()..],
        None => content,
    };
    Ok(content.trim().to_string())
}

impl Zen {
    pub fn new(cfg: ZenCfg, base: &Path) -> Result<Zen, String> {
        let path = base.join(&cfg.key_file);
        let key = fs::read_to_string(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .trim()
            .to_string();
        Ok(Zen {
            cfg,
            key,
            http: reqwest::Client::new(),
            left: AtomicU32::new(0),
        })
    }

    /// The conversation the night is kept on; a rehearsal's is its own, so
    /// the night's never remembers what was only rehearsed; and once zend has
    /// failed a turn on it, the next: `2026-12-31-2`.
    pub fn conversation(&self) -> String {
        let mut night = self.cfg.night.clone();
        if let Some(r) = clock::rehearsal() {
            night = format!("{night}-{r}");
        }
        match self.left.load(Ordering::SeqCst) {
            0 => conv_id(&night),
            n => conv_id(&format!("{night}-{}", n + 1)),
        }
    }

    /// Zen's answer to `user` under `system`, or why there is none in time.
    pub async fn ask(&self, system: &str, user: &str) -> Result<String, String> {
        self.turn(|on| body(on, system, user)).await
    }

    /// Zen's pick for `q`, or why there is none in time.
    pub async fn pick(&self, q: &Question) -> Result<String, String> {
        self.turn(|on| pick::body(on, q)).await
    }

    /// The answer to the turn `body` makes of a conversation, whole within
    /// the deadline, on a conversation zend deletes once it is idle. One zend
    /// no longer has is left for the next, however many are gone. One it fails
    /// a turn on fails every turn after it, so the turn is asked once more on a
    /// fresh one, which the night then goes on with: each question carries
    /// what has played.
    async fn turn(&self, body: impl Fn(&str) -> Value) -> Result<String, String> {
        let call = async {
            let mut failed = false;
            loop {
                let mut asked = body(&self.conversation());
                asked["delete_after_idle_min"] = json!(self.cfg.delete_after_idle_min);
                let why = match self.post(&asked).await {
                    Err(Failed::Gone(why)) => why,
                    Err(Failed::Turn(why)) if !failed => {
                        failed = true;
                        why
                    }
                    other => return other,
                };
                self.left.fetch_add(1, Ordering::SeqCst);
                let on = self.conversation();
                tracing::warn!("zenj: left Zen's conversation for {on}: {why}");
            }
        };
        let text = tokio::time::timeout(DEADLINE, call)
            .await
            .map_err(|_| format!("Zen did not answer within {} s", DEADLINE.as_secs()))?
            .map_err(|(Failed::Gone(e) | Failed::Turn(e) | Failed::Call(e))| e)?;
        answer(&text)
    }

    /// The gateway's reply to the completion `body`.
    async fn post(&self, body: &Value) -> Result<String, Failed> {
        let url = format!(
            "{}/v1/chat/completions",
            self.cfg.gateway.trim_end_matches('/')
        );
        let sent = self
            .http
            .post(&url)
            .header("host", &self.cfg.host)
            .bearer_auth(&self.key)
            .json(body)
            .send()
            .await;
        let res = sent.map_err(|e| Failed::Call(format!("{url}: {e}")))?;
        let status = res.status();
        let text = res.text().await.map_err(|e| Failed::Call(e.to_string()))?;
        let why = || format!("{url}: {status}: {text}");
        match status {
            s if s.is_success() => Ok(text),
            StatusCode::GONE => Err(Failed::Gone(why())),
            StatusCode::INTERNAL_SERVER_ERROR => Err(Failed::Turn(why())),
            _ => Err(Failed::Call(why())),
        }
    }
}

/// Why a turn has no answer.
enum Failed {
    /// The conversation is deleted or archived, and takes no more turns.
    Gone(String),
    /// zend took it and failed it: the conversation is broken.
    Turn(String),
    /// It did not reach a model, or was refused.
    Call(String),
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc::{channel, Receiver};
    use std::thread;

    use super::*;

    #[test]
    fn the_request_is_one_turn_on_the_nights_conversation() {
        assert_eq!(
            body(&conv_id("2026-12-31"), "S", "U").to_string(),
            r#"{"model":"zen-code","conv_id":"mcp:1f4a71d405ec76da:zenj/2026-12-31","stream":false,"think":false,"tools":"none","max_tokens":200,"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"}]}"#
        );
    }

    /// The key zend derives for `service:zenj` through the gateway's service
    /// key, read off a conversation it opened to ZenJ on BlackWorld.
    #[test]
    fn the_owner_key_is_zends_for_the_service() {
        assert_eq!(owner_key(), "1f4a71d405ec76da");
    }

    #[test]
    fn the_answer_is_the_first_choice_without_its_thinking() {
        let a = r#"{"choices": [{"message": {"role": "assistant", "content": "<think>hm</think>\n {\"pick\": 2} "}}]}"#;
        assert_eq!(answer(a).unwrap(), r#"{"pick": 2}"#);
        assert!(answer(r#"{"error": "x"}"#)
            .unwrap_err()
            .starts_with("no answer"));
    }

    /// A gateway that answers each request with the next of `replies`, and
    /// tells the conversation each was asked on.
    fn gateway(replies: Vec<(&'static str, &'static str)>) -> (String, Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = format!("http://{}", listener.local_addr().unwrap());
        let (tell, asked) = channel();
        thread::spawn(move || {
            for (status, reply) in replies {
                let (mut s, _) = listener.accept().unwrap();
                let mut read = BufReader::new(s.try_clone().unwrap());
                let (mut line, mut len) = (String::new(), 0);
                while read.read_line(&mut line).unwrap() > 2 {
                    if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
                        len = n.trim().parse().unwrap();
                    }
                    line.clear();
                }
                let mut body = vec![0; len];
                read.read_exact(&mut body).unwrap();
                let body: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(body["delete_after_idle_min"], 60);
                tell.send(body["conv_id"].as_str().unwrap().to_string())
                    .unwrap();
                let size = reply.len();
                write!(
                    s,
                    "HTTP/1.1 {status}\r\ncontent-length: {size}\r\nconnection: close\r\n\r\n{reply}"
                )
                .unwrap();
            }
        });
        (at, asked)
    }

    /// **A conversation zend has deleted, or fails a turn on, is left for a
    /// fresh one**, every turn asking that it be deleted once idle, the
    /// turn asked again there and the night kept on it; a gateway with no
    /// member to ask leaves the conversation as it is.
    #[tokio::test]
    async fn a_broken_conversation_is_left_for_a_fresh_one() {
        let good = r#"{"choices": [{"message": {"content": "yes"}}]}"#;
        let (gateway, asked) = gateway(vec![
            ("503 Service Unavailable", "none ready"),
            ("410 Gone", "conversation_deleted"),
            ("410 Gone", "conversation_deleted"),
            ("500 Internal Server Error", "turn_failed"),
            ("200 OK", good),
            ("200 OK", good),
        ]);
        let zen = Zen {
            cfg: ZenCfg {
                gateway,
                host: "zen".into(),
                key_file: PathBuf::new(),
                night: "2026-12-31".into(),
                delete_after_idle_min: 60,
            },
            key: "k".into(),
            http: reqwest::Client::new(),
            left: AtomicU32::new(0),
        };
        assert!(zen.ask("S", "U").await.unwrap_err().ends_with("none ready"));
        assert_eq!(zen.ask("S", "U").await.unwrap(), "yes");
        assert_eq!(zen.ask("S", "U").await.unwrap(), "yes");
        let first = "mcp:1f4a71d405ec76da:zenj/2026-12-31";
        let on = |n: u32| format!("{first}-{n}");
        assert_eq!(
            asked.iter().collect::<Vec<_>>(),
            [first.into(), first.into(), on(2), on(3), on(4), on(4)]
        );
    }
}
