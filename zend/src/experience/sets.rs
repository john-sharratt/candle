//! Calibration sets (`docs/conversation_experience.md` §3.2).
//!
//! A set is named by the run that made it. A conversation of it carries the name
//! from before its first turn, and one that is held to a set carries that name
//! instead; neither is ever given to a conversation that has begun, whose turns
//! were chosen under another rule.

use std::path::{Path, PathBuf};

use candle_conversation::projection::TimelineId;
use candle_conversation::ConversationEngine;
use serde::Deserialize;

/// Metadata key naming the set a conversation is of.
pub const SET_KEY: &str = "experience_set";
/// Metadata key naming the one set a conversation draws on.
pub const DRAWS_KEY: &str = "experience_draws";
/// Metadata key of a set's conversation that has ended, and how: from then on
/// it teaches.
pub const ENDED_KEY: &str = "experience_ended";

/// What a request asks of its conversation's experience.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExperienceAsk {
    /// It is one of this set's conversations.
    #[serde(default)]
    pub set: Option<String>,
    /// It draws on this set's conversations and no others.
    #[serde(default)]
    pub draws: Option<String>,
}

/// `name` as a set's: lower-case letters, digits and dashes, at most 48, as it
/// names a folder.
pub fn set_name(name: &str) -> Result<&str, String> {
    let fits = (1..=48).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
    match fits {
        true => Ok(name),
        false => Err(format!(
            "`{name}` does not name a set: 1 to 48 lower-case letters, digits and dashes"
        )),
    }
}

/// The value `key` is to hold, `None` when it holds it already. Refused for a
/// conversation that has begun under another.
fn marked<'a>(
    key: &str,
    held: Option<&str>,
    asked: &'a str,
    begun: bool,
) -> Result<Option<&'a str>, String> {
    match held {
        Some(h) if h == asked => Ok(None),
        _ if begun => Err(format!(
            "this conversation began with {key} {}; it cannot take `{asked}` now",
            held.map_or("unset".to_string(), |h| format!("`{h}`"))
        )),
        _ => Ok(Some(asked)),
    }
}

/// Record what `ask` asks of `timeline`'s conversation. Refused, changing
/// nothing, for a name that is no set's, a conversation begun under another rule,
/// or a set to draw on that holds no conversation.
pub fn record(
    engine: &ConversationEngine,
    timeline: TimelineId,
    ask: &ExperienceAsk,
) -> Result<(), String> {
    let begun = engine.timeline_turn_count(timeline) > 0;
    let mut writes = Vec::new();
    for (key, asked) in [(SET_KEY, &ask.set), (DRAWS_KEY, &ask.draws)] {
        let Some(asked) = asked.as_deref() else {
            continue;
        };
        let held = engine.conversation_metadata_value(timeline, key);
        if let Some(value) = marked(key, held.as_deref(), set_name(asked)?, begun)? {
            writes.push((key, value));
        }
    }
    if let Some(draws) = ask.draws.as_deref() {
        if !engine.conversation_metadata_values(SET_KEY).contains(draws) {
            return Err(format!("no conversation is of the set `{draws}`"));
        }
    }
    for (key, value) in writes {
        engine
            .set_conversation_metadata(timeline, key, value)
            .map_err(|e| format!("{key} was not recorded: {e}"))?;
    }
    Ok(())
}

/// Where set `set`'s windows of `timeline` are kept, under the workspace `root`.
pub fn windows_folder(root: &Path, set: &str, timeline: TimelineId) -> PathBuf {
    root.join("experience")
        .join(set)
        .join(timeline.raw().to_string())
}

/// Keep `timeline`'s windows when its conversation is of a set; whether it is.
pub fn keep_windows(engine: &ConversationEngine, root: &Path, timeline: TimelineId) -> bool {
    let Some(set) = engine.conversation_metadata_value(timeline, SET_KEY) else {
        return false;
    };
    if let Err(e) = engine.keep_windows(timeline, windows_folder(root, &set, timeline)) {
        tracing::error!(
            timeline = timeline.raw(),
            set,
            "the conversation's windows cannot be kept: {e}"
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A set's name is a folder's**: nothing that leaves it or spells it
    /// another way.
    #[test]
    fn a_sets_name_is_a_folders() {
        assert_eq!(set_name("walks-1"), Ok("walks-1"));
        for bad in ["", "..", "a/b", "A", "a b", &"x".repeat(49)] {
            assert!(set_name(bad).is_err(), "{bad}");
        }
    }

    /// **A conversation is marked before it begins or not at all.** Fresh, it
    /// takes the name; asked again for the one it holds, nothing is written;
    /// begun without it, or under another, it is refused.
    #[test]
    fn a_conversation_is_marked_before_it_begins() {
        assert_eq!(marked("k", None, "a", false), Ok(Some("a")));
        assert_eq!(marked("k", Some("a"), "a", true), Ok(None));
        assert!(marked("k", None, "a", true).is_err());
        assert!(marked("k", Some("b"), "a", true).is_err());
    }

    /// **A misspelt field is refused**, not run as an ask for nothing.
    #[test]
    fn a_misspelt_ask_is_refused() {
        let ask: ExperienceAsk = serde_json::from_str(r#"{"draws":"w"}"#).unwrap();
        assert_eq!((ask.set, ask.draws.as_deref()), (None, Some("w")));
        assert!(serde_json::from_str::<ExperienceAsk>(r#"{"draw":"w"}"#).is_err());
    }
}
