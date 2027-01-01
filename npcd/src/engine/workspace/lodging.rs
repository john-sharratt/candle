//! A mission that its owner gives a character of a world with a workspace
//! (`docs/world_workspace.md` §3): what the world is asked to keep, and what the
//! character is told of it.

use serde_json::{json, Map, Value};

use crate::engine::experience::line::first_sentence;

/// The most letters of the name a brief is given.
const NAME: usize = 60;

/// The mission `brief` with `steps` as the world begins one: named by the brief's first
/// sentence, and put before the others when it is to be carried at once.
pub fn begun(brief: &str, steps: &[String], start: bool) -> Map<String, Value> {
    let steps = steps.iter().map(|s| s.trim()).filter(|s| !s.is_empty());
    let fields = [
        ("name", json!(name(brief))),
        ("why", json!(brief)),
        ("steps", steps.collect()),
        ("first", json!(start)),
    ];
    fields
        .into_iter()
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

/// What rouses a character that is to carry `brief` at once.
pub fn told(brief: &str) -> String {
    format!("What has been asked of you: {brief}\nIt stands first among your missions. Begin.")
}

/// The first sentence of `brief`, cut at a word.
fn name(brief: &str) -> String {
    let whole = first_sentence(brief);
    let whole = whole.trim_end_matches('.');
    let cut: String = whole.chars().take(NAME).collect();
    if cut.len() == whole.len() {
        return cut;
    }
    let head = cut.rsplit_once(' ').map(|(head, _)| head);
    head.unwrap_or(&cut).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **It is named by its first sentence**, no longer than a name may be, and no step is
    /// added to those the lodger wrote.
    #[test]
    fn a_brief_becomes_a_mission_of_the_worlds() {
        let steps = ["count".to_string(), " ".to_string()];
        let asked = begun("Hold the shelf. Ann needs it.", &steps, true);
        assert_eq!(
            Value::Object(asked),
            json!({"name": "Hold the shelf", "why": "Hold the shelf. Ann needs it.",
                   "steps": ["count"], "first": true})
        );
        let long = format!("Hold {}", "shelves ".repeat(12));
        assert_eq!(name(&long), format!("Hold{}", " shelves".repeat(6)));
        assert!(told("Hold it.").starts_with("What has been asked of you: Hold it.\n"));
    }
}
