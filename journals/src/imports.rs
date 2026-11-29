//! Journals imported from elsewhere, beside the journals (`docs/memories.md`
//! §6): `imports/<source>/<name>.md`, one markdown journal a conversation
//! held somewhere else — `imports/claude-ai/` holds claude.ai's. They are
//! written as `docs/journal_markdown.md` §3 sets a journal out, and wait here
//! for that format's migration to place them in a group's `conversations/`;
//! until then no journal's, and never read as one. npcd's Zen holds them in
//! its memory layer.

/// The folder they are kept in.
pub const IMPORTS: &str = "imports";

/// Whether `path` is in [`IMPORTS`] at all.
pub fn in_imports(path: &str) -> bool {
    path.strip_prefix(IMPORTS)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// Whether `path` is an imported journal: `imports/<source>/<name>.md`,
/// never a README.
pub fn is_import(path: &str) -> bool {
    let Some(rest) = path.strip_prefix(IMPORTS).and_then(|r| r.strip_prefix('/')) else {
        return false;
    };
    match rest.split_once('/') {
        Some((source, file)) => {
            !source.is_empty()
                && !file.contains('/')
                && file.ends_with(".md")
                && file.len() > ".md".len()
                && file != "README.md"
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_import_is_a_sources_markdown_journal() {
        assert!(is_import("imports/claude-ai/2026-05-04-1037-pump.md"));
        assert!(!is_import("imports/claude-ai/README.md"));
        assert!(!is_import("imports/README.md"));
        assert!(!is_import("imports/claude-ai/deep/x.md"));
        assert!(!is_import("imports/claude-ai/x.yaml"));
        assert!(!is_import("importsx/claude-ai/x.md"));
        assert!(in_imports("imports/README.md"));
        assert!(in_imports("imports"));
        assert!(!in_imports("imports-old/x.md"));
    }
}
