//! A calibration run's read of a knowledge-base file, answered by placement
//! (`docs/calibration_experience.md` §2): the read's sections are seated
//! beside the question at the next round's projection
//! (`ConversationEngine::files_promote`) and the tool answers in one line
//! where they are, instead of writing the file's text into the dialogue. It
//! costs no prefill and adds no KV.
//!
//! Only a `file_read` of a file the knowledge base holds, unchanged by the
//! conversation, is placed; every other call runs as it does live.

use candle_conversation::projection::{Conversation, Schema};
use candle_conversation::provenance::three_phase::chosen::ChosenSection;
use serde_json::{json, Value};
use zend_vfs::{RepoFiles, Workspace};

use crate::tools::ToolCall;
use crate::working_set::corpus::{file_key_of, read_target};

/// A read answered by placement: the sections it places and the tool's
/// one-line answer.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedRead {
    pub sections: Vec<ChosenSection>,
    pub response: Value,
}

/// `84` or `120-180` as the lines it names, from 1, inclusive; `None` for any
/// other text.
fn line_range(text: &str) -> Option<(u32, u32)> {
    let number = |s: &str| {
        let s = s.trim();
        s.bytes()
            .all(|b| b.is_ascii_digit())
            .then(|| s.parse::<u32>().ok())
            .flatten()
            .filter(|&n| n >= 1)
    };
    let (first, last) = match text.split_once(['-', '–']) {
        Some((a, b)) => (number(a)?, number(b)?),
        None => {
            let n = number(text)?;
            (n, n)
        }
    };
    (first <= last).then_some((first, last))
}

/// The one line a placed read answers with: where what it asked for is.
fn note(repo: &str, rel: &str, lines: Option<(u32, u32)>) -> String {
    match lines {
        Some((first, last)) if first == last => {
            format!("`{repo}/{rel}` line {first} is in the knowledge base above.")
        }
        Some((first, last)) => {
            format!("`{repo}/{rel}` lines {first}-{last} are in the knowledge base above.")
        }
        None => format!("`{repo}/{rel}` is in the knowledge base above."),
    }
}

/// `call` answered by placement, when it is a `file_read` of a file the
/// knowledge base holds: the sections it places — of the lines it names, or
/// every section — and its answer. `None` for any other call, a file the
/// conversation has changed, or one no kind of `schema` holds.
pub fn placed_read(
    conversation: &Conversation,
    schema: &Schema,
    files: &RepoFiles,
    workspace: &Workspace,
    call: &ToolCall,
) -> Option<PlacedRead> {
    let (repo, rel) = read_target(call, workspace)?;
    let key = file_key_of(files, &repo, &rel)?;
    let lines = call
        .arguments
        .get("lines")
        .and_then(Value::as_str)
        .and_then(line_range);
    let sections = conversation.read_sections(schema, &key, lines);
    (!sections.is_empty()).then(|| PlacedRead {
        sections,
        response: json!(note(&repo, &rel, lines)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A read's lines are a number or a range of them, from 1**; anything
    /// else names none.
    #[test]
    fn a_reads_lines_are_a_number_or_a_range() {
        assert_eq!(line_range("84"), Some((84, 84)));
        assert_eq!(line_range("120-180"), Some((120, 180)));
        assert_eq!(line_range(" 3 – 9 "), Some((3, 9)));
        for bad in ["0", "9-3", "+3", "a-b", ""] {
            assert_eq!(line_range(bad), None, "{bad:?}");
        }
    }

    /// **A placed read says in one line where its text is.**
    #[test]
    fn a_placed_read_says_where_its_text_is() {
        assert_eq!(
            note("candle", "src/a.rs", Some((120, 180))),
            "`candle/src/a.rs` lines 120-180 are in the knowledge base above."
        );
        assert_eq!(
            note("candle", "src/a.rs", Some((7, 7))),
            "`candle/src/a.rs` line 7 is in the knowledge base above."
        );
        assert_eq!(
            note("candle", "src/a.rs", None),
            "`candle/src/a.rs` is in the knowledge base above."
        );
    }
}
