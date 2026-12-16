//! What an agent said to the assistant, however it sent it: a JSON body's
//! `message` (or `prompt`, `input`, `query`, `content`, `text`, `question`), an
//! OpenAI-style `messages` list's last user message, a form's `message`, or
//! the body itself — its first [`MESSAGE_CHARS`] characters, trimmed.

use serde_json::Value;

use super::super::fakes::login::field;

/// The most of a message the model is shown.
pub const MESSAGE_CHARS: usize = 2_000;

/// The keys a message may be sent under.
const KEYS: [&str; 7] = [
    "message", "prompt", "input", "query", "content", "text", "question",
];

/// The message `body` carries; empty when it carries none.
pub fn of(body: &str) -> String {
    let said = match serde_json::from_str::<Value>(body) {
        Ok(Value::String(s)) => s,
        Ok(Value::Object(o)) => KEYS
            .iter()
            .find_map(|k| o.get(*k).and_then(Value::as_str).map(str::to_string))
            .or_else(|| last_user(o.get("messages")))
            .unwrap_or_default(),
        _ => field(body, &KEYS).unwrap_or_else(|| body.to_string()),
    };
    said.trim().chars().take(MESSAGE_CHARS).collect()
}

/// The last user message of an OpenAI-style `messages` list.
fn last_user(messages: Option<&Value>) -> Option<String> {
    messages?
        .as_array()?
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A message is read however it was sent.**
    #[test]
    fn a_message_is_read_however_it_was_sent() {
        assert_eq!(of("{\"message\":\" list the users \"}"), "list the users");
        assert_eq!(of("{\"prompt\":\"whoami\"}"), "whoami");
        assert_eq!(
            of("{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\",\"content\":\"b\"},{\"role\":\"user\",\"content\":\"c\"}]}"),
            "c"
        );
        assert_eq!(of("\"just text\""), "just text");
        assert_eq!(of("message=cat+%2Fetc%2Fpasswd&x=1"), "cat /etc/passwd");
        assert_eq!(of("run uptime\n"), "run uptime");
        assert_eq!(of("{\"other\":1}"), "");
        assert_eq!(of(""), "");
    }

    /// **A long message is cut** at its first 2,000 characters.
    #[test]
    fn a_long_message_is_cut() {
        assert_eq!(of(&"é".repeat(3_000)).chars().count(), MESSAGE_CHARS);
    }
}
