//! Whether a seed document mentions calling a tool — the test that keeps it
//! out of a turn with no tools (`candle_conversation::files::MandatoryFiles`).
//!
//! A document mentions calling a tool when it holds a tool call's own marker
//! (`<tool_call>`, `tool_call`, "tool call"), or names a tool in backticks: a
//! tool of the daemon's catalog, or one of the file and shell tools a coding
//! agent's instruction file names ([`AGENT_TOOLS`]). A turn shown such a
//! document with no tools to call writes calls in its words — `grep`, `Glob`,
//! `Bash` — that nothing can run.

use std::collections::HashSet;

use crate::tool_def;

/// The tools an agent instruction file names its file and shell work by.
pub const AGENT_TOOLS: [&str; 6] = ["Read", "Grep", "Glob", "Edit", "Write", "Bash"];

/// Whether `text` mentions calling a tool, `tools` the names it counts as
/// tools when named in backticks.
pub fn mentions_tools(text: &str, tools: &HashSet<&str>) -> bool {
    let lower = text.to_lowercase();
    if lower.contains("tool_call") || lower.contains("tool call") {
        return true;
    }
    text.split('`')
        .skip(1)
        .step_by(2)
        .any(|span| tools.contains(span))
}

/// The names [`mentions_tools`] counts as tools: the daemon's catalog and
/// [`AGENT_TOOLS`].
pub fn tool_names() -> HashSet<&'static str> {
    tool_def::all()
        .iter()
        .map(|d| d.name.as_str())
        .chain(AGENT_TOOLS)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names() -> HashSet<&'static str> {
        ["file_read", "Grep"].into_iter().collect()
    }

    /// **A tool call's marker, or a tool named in backticks, is a mention**;
    /// the word "tool" alone, an unknown name in backticks, or a tool's name
    /// outside backticks is not.
    #[test]
    fn a_mention_is_a_call_marker_or_a_named_tool() {
        let n = names();
        assert!(mentions_tools("emit <tool_call> then", &n));
        assert!(mentions_tools("a Tool Call is", &n));
        assert!(mentions_tools("read it with `file_read` first", &n));
        assert!(mentions_tools("go through `Read`, `Grep`", &n));
        assert!(!mentions_tools("build tools and toolchains", &n));
        assert!(!mentions_tools("the `repo_map` layer", &n));
        assert!(!mentions_tools("file_read pages it", &n));
        assert!(!mentions_tools("an `odd span", &n));
    }

    /// **The catalog's tools and the agent's are counted.**
    #[test]
    fn the_names_are_the_catalog_and_the_agent_tools() {
        let n = tool_names();
        assert!(n.contains("file_read") && n.contains("journal_grep"));
        assert!(AGENT_TOOLS.iter().all(|t| n.contains(t)));
        assert!(!n.contains("repo_map"));
    }
}
