//! The tools a turn is nudged to follow with another call
//! (`docs/stencil_tree.md` §9.4): those that only read.
//!
//! A turn's calls are written before any of their results is seen. A second
//! read beside a first costs nothing; a call after an edit, a commit or a
//! command acts on something the model has not read. So the nudge follows a
//! tool named here and no other, and a tool added to the catalog takes none
//! until it is.

use std::sync::{Arc, OnceLock};

use candle_conversation::stencil::GoAgain;

use crate::journal::notes::JOURNAL_NOTE_TOOL;

/// The log-odds added to another call after a turn's first read.
const NUDGE: f32 = 2.0;

/// The tools that read and change nothing.
const READING: [&str; 21] = [
    "file_read",
    "file_list",
    "file_grep",
    "file_search",
    "git_grep",
    "git_log",
    "git_refs",
    "git_show",
    "git_status",
    "guide_list",
    "guide_read",
    "job_grep",
    "job_list",
    "job_read",
    "journal_grep",
    "journal_read",
    "notes_list",
    "notes_read",
    "notes_search",
    "web_fetch",
    "web_search",
];

/// The rule every dialogue's rounds are nudged by. The journal note a round
/// opens on is the grammar's choice and not counted
/// (`docs/zend_journal.md` §5.2).
pub fn toward_another_read() -> Arc<GoAgain> {
    static RULE: OnceLock<Arc<GoAgain>> = OnceLock::new();
    Arc::clone(RULE.get_or_init(|| Arc::new(GoAgain::new(NUDGE, READING, [JOURNAL_NOTE_TOOL]))))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::repeat_guard::mutates;
    use crate::tool_def;
    use crate::tools::ToolCall;

    /// **Every tool named here is in the catalog and none changes anything**:
    /// a renamed one would silently lose its nudge, and a writer would be
    /// followed by a call that had not seen what it wrote.
    #[test]
    fn every_reading_tool_exists_and_changes_nothing() {
        for name in READING {
            assert!(
                tool_def::all().iter().any(|d| d.name == name),
                "{name} is not in the catalog"
            );
            let call = ToolCall {
                name: name.to_string(),
                arguments: json!({}),
            };
            assert!(!mutates(&call), "{name} changes something");
        }
    }
}
