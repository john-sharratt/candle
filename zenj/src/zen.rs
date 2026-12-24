//! Asking Zen (§5.2, §9): one chat completion through the gateway, as the
//! service `zenj` (a service key, as yenbot acts as itself), on the night's
//! own conversation — so every choice and its reason stays in Zen's memory of
//! the night. No tools and no thinking: Zen chooses from what it is given,
//! inside a deadline, and a call that misses it is not waited for. The
//! night's pick is asked over its knowledge base (`ascent::pick`); a plain
//! question (`ask`) is a system prompt and a user line.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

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
        })
    }

    /// The conversation the night is kept on; a rehearsal's is its own, so
    /// the night's never remembers what was only rehearsed.
    pub fn conversation(&self) -> String {
        match clock::rehearsal() {
            Some(r) => conv_id(&format!("{}-{r}", self.cfg.night)),
            None => conv_id(&self.cfg.night),
        }
    }

    /// Zen's answer to `user` under `system`, or why there is none in time.
    pub async fn ask(&self, system: &str, user: &str) -> Result<String, String> {
        self.post(body(&self.conversation(), system, user)).await
    }

    /// Zen's pick for `q`, or why there is none in time.
    pub async fn pick(&self, q: &Question) -> Result<String, String> {
        self.post(pick::body(&self.conversation(), q)).await
    }

    /// The answer to the completion `body`, whole within the deadline.
    async fn post(&self, body: Value) -> Result<String, String> {
        let url = format!(
            "{}/v1/chat/completions",
            self.cfg.gateway.trim_end_matches('/')
        );
        let call = async {
            let res = self
                .http
                .post(&url)
                .header("host", &self.cfg.host)
                .bearer_auth(&self.key)
                .json(&body)
                .send()
                .await
                .map_err(|e| format!("{url}: {e}"))?;
            let status = res.status();
            let text = res.text().await.map_err(|e| e.to_string())?;
            match status.is_success() {
                true => Ok(text),
                false => Err(format!("{url}: {status}: {text}")),
            }
        };
        let text = tokio::time::timeout(DEADLINE, call)
            .await
            .map_err(|_| format!("Zen did not answer within {} s", DEADLINE.as_secs()))??;
        answer(&text)
    }
}

#[cfg(test)]
mod tests {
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
}
