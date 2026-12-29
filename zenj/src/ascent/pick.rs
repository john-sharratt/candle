//! The pick as zend is asked it (`docs/zenj.md` §5.2): one turn on the
//! night's conversation, with no tools, no thinking and nothing retrieved
//! (`provenance` off, which leaves a pin as it is), the knowledge base's
//! sections pinned whole in the question's order (`knowledge_base`), and
//! the answer held to its one form by a JSON schema (`response_format`) —
//! a shortlist number in range, a reason for John, a line for the room no
//! longer than a screen holds.

use serde::Deserialize;
use serde_json::{json, Value};

use super::question::Question;

/// The repository the knowledge base is checked in to, as zend names it.
pub const REPO: &str = "candle";
/// The longest screen line: about the eight words `craft.md` allows.
pub const SCREEN_MAX: usize = 60;
/// The longest reason: one sentence.
pub const REASON_MAX: usize = 300;
/// What a pick's answer may take.
pub const MAX_TOKENS: u32 = 400;

/// Who Zen is in this job, and where its craft is written.
pub const SYSTEM: &str = "You are Zen, the DJ at John and Yen's New Year's Eve house party. \
You pick the next track from a shortlist. How to choose is in the knowledge base (craft.md), \
with the night's ranking and a card for each track: read the cards of the playing track and \
of every candidate. Answer with the one line of JSON craft.md describes, and nothing else.";

/// The request's body for `q` on `conversation`.
pub fn body(conversation: &str, q: &Question) -> Value {
    let kb: Vec<String> = q
        .knowledge_base
        .iter()
        .map(|p| format!("{REPO}/{p}"))
        .collect();
    json!({
        "model": "zen-code",
        "conv_id": conversation,
        "stream": false,
        "think": false,
        "tools": "none",
        "provenance": "off",
        "max_tokens": MAX_TOKENS,
        "knowledge_base": kb,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "pick",
                "schema": {
                    "type": "object",
                    "properties": {
                        "pick": {"type": "integer", "minimum": 1, "maximum": q.offers},
                        "reason": {"type": "string", "maxLength": REASON_MAX},
                        "screen": {"type": "string", "maxLength": SCREEN_MAX},
                    },
                    "required": ["pick", "reason", "screen"],
                },
            },
        },
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": q.user},
        ],
    })
}

/// What Zen picked: the shortlist's `pick`th (from 1), why, and the line for
/// the room.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Picked {
    pub pick: usize,
    pub reason: String,
    pub screen: String,
}

/// Zen's answer `text` to a question of `offers`; `None` when it names no
/// offer. An answer cut off part way, its reason running past what it may
/// take, is still a pick: its number, and as much of its reason as came.
pub fn read(text: &str, offers: usize) -> Option<Picked> {
    let text = text.get(text.find('{')?..)?;
    let whole = text
        .rfind('}')
        .and_then(|end| serde_json::from_str::<Picked>(&text[..=end]).ok());
    let mut p = whole.or_else(|| cut_off(text))?;
    if !(1..=offers).contains(&p.pick) {
        return None;
    }
    p.reason = p.reason.trim().to_string();
    p.screen = p.screen.trim().to_string();
    Some(p)
}

/// The pick of an answer cut off within its reason or its screen line, which
/// is then left out rather than shown in part.
fn cut_off(text: &str) -> Option<Picked> {
    let (_, rest) = text.split_once("\"pick\":")?;
    let (pick, rest) = rest.split_once(',')?;
    let (_, rest) = rest.split_once("\"reason\":")?;
    let reason = rest.trim_start().strip_prefix('"')?;
    let end = reason.find("\", \"screen\"").unwrap_or(reason.len());
    Some(Picked {
        pick: pick.trim().parse().ok()?,
        reason: reason[..end].to_string(),
        screen: String::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The body pins the knowledge base in order and bounds the answer**:
    /// the pick within the offers, the screen line within a screen.
    #[test]
    fn the_body_pins_the_knowledge_base_and_bounds_the_answer() {
        let q = Question {
            user: "U".into(),
            knowledge_base: vec![
                "zenj/kb/nye/ranking.md".into(),
                "zenj/kb/nye/craft.md".into(),
            ],
            offers: 3,
        };
        let b = body("mcp:1f4a71d405ec76da:zenj/2026-12-31", &q);
        assert_eq!(
            b.to_string(),
            format!(
                r#"{{"model":"zen-code","conv_id":"mcp:1f4a71d405ec76da:zenj/2026-12-31","stream":false,"think":false,"tools":"none","provenance":"off","max_tokens":400,"knowledge_base":["candle/zenj/kb/nye/ranking.md","candle/zenj/kb/nye/craft.md"],"response_format":{{"type":"json_schema","json_schema":{{"name":"pick","schema":{{"type":"object","properties":{{"pick":{{"type":"integer","minimum":1,"maximum":3}},"reason":{{"type":"string","maxLength":300}},"screen":{{"type":"string","maxLength":60}}}},"required":["pick","reason","screen"]}}}}}},"messages":[{{"role":"system","content":{}}},{{"role":"user","content":"U"}}]}}"#,
                serde_json::to_string(SYSTEM).unwrap()
            )
        );
    }

    /// **An answer is read to its pick, reason and screen line**; one that
    /// names no offer is none.
    #[test]
    fn an_answer_is_read_to_its_pick() {
        assert_eq!(
            read(
                r#"{"pick": 2, "reason": " Adagio is the anthem. ", "screen": "Here it comes, the big one"}"#,
                3
            ),
            Some(Picked {
                pick: 2,
                reason: "Adagio is the anthem.".into(),
                screen: "Here it comes, the big one".into(),
            })
        );
        assert_eq!(
            read(
                r#"{"pick": 3, "reason": "The only one that rides.", "screen": "Felix, sing)"#,
                3
            ),
            Some(Picked {
                pick: 3,
                reason: "The only one that rides.".into(),
                screen: String::new(),
            }),
            "cut off in its screen line"
        );
        for nothing in [
            r#"{"pick": 4, "reason": "", "screen": ""}"#,
            r#"{"pick": 0, "reason": "", "screen": ""}"#,
            r#"{"pick": 1}"#,
            "no json",
            "{bad",
        ] {
            assert_eq!(read(nothing, 3), None, "{nothing}");
        }
    }
}
