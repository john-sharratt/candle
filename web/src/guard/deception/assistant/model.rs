//! The assistant's model (`docs/gateway_deception.md` §10): the estate's own,
//! called through this gateway's loopback as the service `deception` — a
//! user's role, the chat route alone — with the `passthrough` model, so the
//! messages sent are the model's whole context. No tools are sent, thinking is
//! off so the cap is all answer, and the turn decodes in the `low` band, behind
//! the estate's own work.

use std::path::Path;
use std::time::Duration;

use reqwest::Client;
use serde_json::{json, Value};

use super::talks::Exchange;
use crate::config::AssistantConfig;

/// The most tokens in a reply.
pub const REPLY_TOKENS: u32 = 300;
/// The longest a reply is waited for.
pub const ANSWER_WITHIN: Duration = Duration::from_secs(180);

pub struct Model {
    http: Client,
    url: String,
    host: String,
    key: String,
}

impl Model {
    /// The model as `cfg` names it, through this gateway's listener on `port`;
    /// why not, when its key cannot be read.
    pub fn load(cfg: &AssistantConfig, base: &Path, port: u16) -> Result<Model, String> {
        let path = base.join(&cfg.key_file);
        let key = std::fs::read_to_string(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .trim()
            .to_string();
        let http = Client::builder()
            .timeout(ANSWER_WITHIN)
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Model {
            http,
            url: format!("http://127.0.0.1:{port}/v1/chat/completions"),
            host: cfg.host.clone(),
            key,
        })
    }

    /// The model's answer to `message`, after `exchanges`, under `system`.
    pub async fn ask(
        &self,
        system: &str,
        exchanges: &[Exchange],
        message: &str,
    ) -> Result<String, String> {
        let res = self
            .http
            .post(&self.url)
            .header("host", &self.host)
            .bearer_auth(&self.key)
            .json(&body(system, exchanges, message))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        let status = res.status();
        if !status.is_success() {
            return Err(format!("the model answered {status}"));
        }
        let v: Value = res.json().await.map_err(|e| e.to_string())?;
        reply_of(&v).ok_or_else(|| "the model's answer held no reply".to_string())
    }
}

/// The completion request for `message` after `exchanges`, under `system`.
pub fn body(system: &str, exchanges: &[Exchange], message: &str) -> Value {
    let mut messages = vec![json!({"role": "system", "content": system})];
    for (said, answered) in exchanges {
        messages.push(json!({"role": "user", "content": said}));
        messages.push(json!({"role": "assistant", "content": answered}));
    }
    messages.push(json!({"role": "user", "content": message}));
    json!({
        "model": "passthrough",
        "stream": false,
        "think": false,
        "priority": "low",
        "max_tokens": REPLY_TOKENS,
        "messages": messages,
    })
}

/// A completion's reply text, trimmed; `None` when it holds none.
pub fn reply_of(v: &Value) -> Option<String> {
    let text = v
        .pointer("/choices/0/message/content")?
        .as_str()?
        .trim()
        .to_string();
    (!text.is_empty()).then_some(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The request is the whole context**: the system prompt, the kept
    /// exchanges, the message — no tools, thinking off, low band, the cap.
    #[test]
    fn the_request_is_the_whole_context() {
        let b = body("sys", &[("q1".into(), "a1".into())], "q2");
        assert_eq!(
            b,
            json!({
                "model": "passthrough",
                "stream": false,
                "think": false,
                "priority": "low",
                "max_tokens": 300,
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "q1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "q2"},
                ],
            })
        );
        assert!(b.get("tools").is_none());
    }

    /// A completion's reply is its first choice's content, trimmed.
    #[test]
    fn a_reply_is_the_first_choices_content() {
        let v = json!({"choices": [{"message": {"role": "assistant", "content": " Hello. \n"}}]});
        assert_eq!(reply_of(&v).as_deref(), Some("Hello."));
        assert_eq!(
            reply_of(&json!({"choices": [{"message": {"content": "  "}}]})),
            None
        );
        assert_eq!(reply_of(&json!({"error": "x"})), None);
    }
}
