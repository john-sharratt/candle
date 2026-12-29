//! The question of how a pair is mixed as zend is asked it, and its answer:
//! one turn on a conversation of its own, asked twice at once. The first
//! answers without thinking, held to its form by a JSON schema, in seconds; the
//! second thinks it through, lightly, and is the better for it, but may come too
//! late, and zend holds no answer that thinks to a form.

use serde::Deserialize;
use serde_json::{json, Value};

/// How long the reason is at most, in tokens: how zend counts a `maxLength`.
const REASON_MOST: usize = 80;
/// What an answer may take, thinking and not.
const THOUGHT_MOST: u32 = 5000;
const QUICK_MOST: u32 = 200;

/// Who Zen is in this job, before the guide.
const ROLE: &str = "You are Zen, the DJ at John and Yen's New Year's Eve house party, planning \
the mix from the song playing into the next. The decks have worked out every mix you are shown to \
the beat, so any you choose will be played exactly as told; which one the room should hear is \
yours. Your craft:\n\n";

/// The answer's form, after the mixes.
const FORM: &str = "Which mix? Answer with this one line of JSON and nothing else, no heading \
and no list:\n\
{\"mix\": <its number>, \"reason\": \"<what the room will hear, one plain sentence under 35 words>\"}";

/// How far Zen thinks before it answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Depth {
    Quick,
    Thought,
}

/// One mix asked of Zen.
#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub system: String,
    pub user: String,
    pub offers: usize,
}

impl Question {
    /// `offers` mixes told by `sheet`, chosen by the `guide`.
    pub fn new(guide: &str, sheet: &str, offers: usize) -> Question {
        Question {
            system: format!("{ROLE}{}", guide.trim()),
            user: format!("{}\n\n{FORM}", sheet.trim_end()),
            offers,
        }
    }
}

/// The request's body for `q` on `conversation`, as deep as `depth`.
pub fn body(conversation: &str, q: &Question, depth: Depth) -> Value {
    let mut b = json!({
        "model": "zen-code",
        "conv_id": conversation,
        "stream": false,
        "tools": "none",
        "provenance": "off",
        "messages": [
            {"role": "system", "content": q.system},
            {"role": "user", "content": q.user},
        ],
    });
    match depth {
        Depth::Thought => {
            b["think"] = json!(true);
            b["effort"] = json!(1);
            b["max_tokens"] = json!(THOUGHT_MOST);
        }
        Depth::Quick => {
            b["think"] = json!(false);
            b["max_tokens"] = json!(QUICK_MOST);
            b["response_format"] = json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "mix",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "mix": {"type": "integer", "minimum": 1, "maximum": q.offers},
                            "reason": {"type": "string", "maxLength": REASON_MOST},
                        },
                        "required": ["mix", "reason"],
                    },
                },
            });
        }
    }
    b
}

/// What Zen chose: the `mix`th way, from one, and why.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Chosen {
    pub mix: usize,
    #[serde(default)]
    pub reason: String,
}

/// Zen's answer `text` to a question of `offers`: the last JSON in it that names
/// one of them; none when none does.
pub fn read(text: &str, offers: usize) -> Option<Chosen> {
    let ends = text.rfind('}')?;
    let named = |(at, _)| serde_json::from_str::<Chosen>(text.get(at..=ends)?).ok();
    let c = text.rmatch_indices('{').find_map(named)?;
    (1..=offers).contains(&c.mix).then_some(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The quick question is held to its form and does not think; the other
    /// thinks lightly and is held to none.**
    #[test]
    fn the_quick_question_is_held_to_its_form() {
        let q = Question::new("G\n", "U\n", 2);
        assert_eq!(q.system, format!("{ROLE}G"));
        assert_eq!(q.user, format!("U\n\n{FORM}"));
        let quick = body("c", &q, Depth::Quick);
        assert_eq!(quick["think"], false);
        assert_eq!(quick["provenance"], "off");
        assert_eq!(
            quick["response_format"].to_string(),
            r#"{"type":"json_schema","json_schema":{"name":"mix","schema":{"type":"object","properties":{"mix":{"type":"integer","minimum":1,"maximum":2},"reason":{"type":"string","maxLength":80}},"required":["mix","reason"]}}}"#
        );
        let thought = body("c", &q, Depth::Thought);
        assert_eq!(thought["think"], true);
        assert_eq!(thought["provenance"], "off");
        assert_eq!(thought["effort"], 1);
        assert_eq!(thought.get("response_format"), None);
        assert_eq!(thought["messages"], quick["messages"]);
    }

    /// **An answer is read to its mix**, whatever is said around it; one that
    /// names none is no answer.
    #[test]
    fn an_answer_is_read_to_its_mix() {
        let chosen = |mix, reason: &str| {
            let reason = reason.into();
            Some(Chosen { mix, reason })
        };
        let of = |text| read(text, 3);
        assert_eq!(of(r#"{"mix": 2, "reason": "r"}"#), chosen(2, "r"));
        assert_eq!(
            of("```json\n{\"mix\": 3, \"reason\": \"a {b\"}\n```"),
            chosen(3, "a {b")
        );
        for bad in [
            r#"{"mix": 4, "reason": "r"}"#,
            r#"{"mix": 0}"#,
            r#"{"mix": 1, "reas"#,
            "}{",
            "",
        ] {
            assert_eq!(of(bad), None, "{bad}");
        }
    }
}
