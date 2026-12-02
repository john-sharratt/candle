//! Which of a tree's files an ingest layer reads — decided from the listing
//! alone, before any file is opened (`docs/zend_branch_ingest.md` §5).

use super::ignore::Ignore;
use crate::memory_paths::{is_conversation, is_memory_repo, owner, Owner};
use crate::repo_scan::types::Language;

/// The largest file an ingest layer reads: 256 KiB.
///
/// Profiled over every file the workspace's ingest admits (8,541 on
/// 2026-12-01), it kept out eight, in bytes, and seven were then split so
/// that every part is read:
///
/// | Bytes | File (candle) | Now |
/// |---:|---|---|
/// | 999,698 | `candle-transformers/src/models/moshi/fixtures/speech_dialogue.json` | kept out: data |
/// | 461,053 | `zend/examples/calibrate_alignment.rs` | `calibrate_alignment/`, a file a section arc |
/// | 409,251 | `docs/replicated_substrate.md` | the overview, and appendices in `replicated_substrate/` |
/// | 346,646 | `zend/web/index.html` | the shell, and its code in `index/` |
/// | 325,501 | `candle-nn/src/kv_cache/chunked/sampled_selection/tests/projection.rs` | `projection/` |
/// | 313,728 | `candle-nn/src/kv_cache/chunked/tests/kv_selection_tests.rs` | `kv_selection_tests/` |
/// | 313,185 | `candle-nn/src/kv_cache/chunked/sampled_selection/tests/projection_tables.rs` | `projection_tables/` |
/// | 265,484 | `candle-conversation/examples/substrate_inspect.rs` | `substrate_inspect/` |
///
/// The speech fixture is data that is text by extension: its 57K lines of
/// numbers held a member's ingest ~20 minutes, then overran the 1M-position
/// RoPE schedule. The largest file read is `docs/tool-system.md` (254,588),
/// and the paper, `docs/unbounded_agents.md` (208,464), is read whole. A file
/// that should be read and is over the cap is split (`split-module`).
pub const MAX_FILE_BYTES: u64 = 256 * 1024;

/// Where one ingest layer reads: a folder of the workspace (`--ingest-dir`),
/// a depth bound (`--max-depth`), and the paths it never reads (`--ignore`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct IngestScope {
    /// Workspace-relative, no leading or trailing `/`: empty for every
    /// repository, a repository's name for all of it, or a folder inside
    /// one (`candle/zend/src`).
    folder: String,
    /// Path components below the walk's start — the repository's root, or
    /// `folder` — so `1` is the start's own files. `None` is unbounded.
    max_depth: Option<usize>,
    /// The paths it never reads, at any depth ([`Ignore`]).
    ignore: Ignore,
}

impl IngestScope {
    pub fn new(folder: &str, max_depth: Option<usize>) -> Self {
        let folder = folder.trim_matches('/');
        Self {
            folder: if folder == "." { "" } else { folder }.to_string(),
            max_depth,
            ignore: Ignore::default(),
        }
    }

    /// The same scope, never reading what `ignore` names.
    pub fn ignoring(self, ignore: Ignore) -> Self {
        Self { ignore, ..self }
    }

    /// The same scope at full depth — what a layer's held units are judged
    /// against. A unit past the depth bound is not read, but it is kept while
    /// a branch still holds it, so narrowing the bound drops nothing already
    /// ingested; and since a unit's key does not depend on the bound, the
    /// units found at full depth are the ones the layer holds.
    pub fn full_depth(&self) -> Self {
        Self {
            folder: self.folder.clone(),
            max_depth: None,
            ignore: self.ignore.clone(),
        }
    }

    /// Whether the scope reaches into `repo` at all.
    pub fn reaches(&self, repo: &str) -> bool {
        self.folder.is_empty() || self.folder.split('/').next() == Some(repo)
    }

    /// The language `repo`'s file at `path` (repository-relative), of `size`
    /// bytes, is read as — `None` when the layer does not read it: outside
    /// the scope or past the depth bound, hidden (any component starting
    /// with `.`), off the extension allowlist, over [`MAX_FILE_BYTES`], a
    /// conversation's journal in the memory — what a session's calls wrote,
    /// which no other conversation retrieves
    /// (`docs/zen_memory_and_guides.md` D3) — or anything under the memory's
    /// `.diaries/`, sealed and no one's to read (`docs/private_mode.md` §5.2).
    pub fn admits(&self, repo: &str, path: &str, size: u64) -> Option<Language> {
        if size > MAX_FILE_BYTES || path.split('/').any(|c| c.starts_with('.')) {
            return None;
        }
        if is_memory_repo(repo) && (is_conversation(path) || owner(path) == Owner::Diaries) {
            return None;
        }
        let key = format!("{repo}/{path}");
        if self.ignore.matches(&key) {
            return None;
        }
        let below = if self.folder.is_empty() {
            path
        } else {
            key.strip_prefix(&self.folder)?.strip_prefix('/')?
        };
        if self.max_depth.is_some_and(|d| below.split('/').count() > d) {
            return None;
        }
        language_of(path)
    }
}

/// The language a path's name says it is in, if it is one read at all: its
/// extension's, or for a file the ecosystem names whole — a `Makefile`, a
/// `Dockerfile`, a `go.mod` — its name's. Taken from the extension alone, a
/// `Makefile` was never ingested, and a question about one of its targets
/// found nothing to place (BlackWorld, 2026-11-28).
pub fn language_of(path: &str) -> Option<Language> {
    let basename = path.rsplit('/').next().unwrap_or(path);
    match basename {
        "go.mod" | "go.sum" => return Some(Language::Go),
        "Makefile" | "makefile" | "GNUmakefile" | "Dockerfile" | "Justfile" | "justfile"
        | "Procfile" => return Some(Language::PlainText),
        "Rakefile" | "Gemfile" => return Some(Language::Ruby),
        _ => {}
    }
    let (stem, ext) = basename.rsplit_once('.')?;
    if stem.is_empty() {
        return None;
    }
    Language::from_extension(&ext.to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An ignored path is not read, at any depth**, and the scope at full
    /// depth — what a layer's held units are judged against — ignores it too,
    /// so its reading is not retained either.
    #[test]
    fn an_ignored_path_is_neither_read_nor_retained() {
        let s = IngestScope::new("", Some(5))
            .ignoring(Ignore::new(&["candle/docs/results/dependency_battery_*"]));
        assert_eq!(
            s.admits(
                "candle",
                "docs/results/dependency_battery_2026-11-11.md",
                10
            ),
            None
        );
        assert_eq!(
            s.full_depth().admits(
                "candle",
                "docs/results/dependency_battery_2026-11-11.md",
                10
            ),
            None
        );
        assert_eq!(
            s.admits(
                "candle",
                "docs/results/theorem_depth_tests_2026-11-10.md",
                10
            ),
            Some(Language::Markdown)
        );
    }

    #[test]
    fn an_unbounded_scope_reads_every_allowlisted_file() {
        let s = IngestScope::new("", None);
        assert_eq!(s.admits("r", "src/deep/x.rs", 10), Some(Language::Rust));
        assert_eq!(s.admits("r", "README.md", 10), Some(Language::Markdown));
        assert_eq!(s.admits("r", "go.mod", 10), Some(Language::Go));
        assert_eq!(s.admits("r", "k/decode.CU", 10), Some(Language::Cpp));
        assert!(s.reaches("r") && s.reaches("other"));
    }

    /// **A build file named without an extension is read by its name**: a
    /// `Makefile` — candle's `clean-ptx` lives in one — a `Dockerfile` or a
    /// `Justfile` as text, a `Rakefile` or `Gemfile` as Ruby; a name that only
    /// ends like one is not.
    #[test]
    fn a_build_file_named_without_an_extension_is_read() {
        let s = IngestScope::new("", None);
        for name in [
            "Makefile",
            "makefile",
            "GNUmakefile",
            "Dockerfile",
            "Justfile",
            "justfile",
            "Procfile",
        ] {
            assert_eq!(s.admits("r", name, 10), Some(Language::PlainText), "{name}");
        }
        assert_eq!(
            s.admits("r", "crates/x/Makefile", 10),
            Some(Language::PlainText)
        );
        assert_eq!(s.admits("r", "Rakefile", 10), Some(Language::Ruby));
        assert_eq!(s.admits("r", "Gemfile", 10), Some(Language::Ruby));
        assert_eq!(s.admits("r", "OldMakefile", 10), None);
    }

    #[test]
    fn hidden_unlisted_and_oversize_files_are_not_read() {
        let s = IngestScope::new("", None);
        assert_eq!(s.admits("r", ".github/ci.yml", 10), None);
        assert_eq!(s.admits("r", "src/.cache/x.rs", 10), None);
        assert_eq!(s.admits("r", "LICENSE", 10), None);
        assert_eq!(s.admits("r", "shape.svg", 10), None);
        assert_eq!(
            s.admits("r", "src/.rs", 10),
            None,
            "a dotfile, not an extension"
        );
        assert_eq!(s.admits("r", "big.rs", MAX_FILE_BYTES + 1), None);
        assert_eq!(
            s.admits("r", "big.rs", MAX_FILE_BYTES),
            Some(Language::Rust)
        );
    }

    /// **The gate reads the documents and keeps out the outsized.** Sizes are
    /// the workspace's own: the largest file read and the paper are read; the
    /// smallest file kept out, the speech fixture, a SASS listing and a bulk
    /// JSON data file are not.
    #[test]
    fn the_size_gate_reads_large_source_and_skips_dumps() {
        let s = IngestScope::new("", None);
        assert_eq!(MAX_FILE_BYTES, 262_144);
        assert_eq!(
            s.admits("candle", "docs/tool-system.md", 254_588),
            Some(Language::Markdown)
        );
        assert_eq!(
            s.admits(
                "candle",
                "candle-conversation/examples/substrate_inspect.rs",
                265_484
            ),
            None
        );
        assert_eq!(
            s.admits("candle", "docs/unbounded_agents.md", 208_464),
            Some(Language::Markdown)
        );
        assert_eq!(
            s.admits(
                "candle",
                "candle-transformers/src/models/moshi/fixtures/speech_dialogue.json",
                999_698
            ),
            None
        );
        assert_eq!(
            s.admits(
                "candle",
                "candle-flash-attn/precompiled/hdim128_sass.txt",
                2_807_684
            ),
            None
        );
        assert_eq!(
            s.admits("battle-cities", "crates/lore/src/lore.json", 12_961_528),
            None
        );
    }

    /// **A conversation's journal in the memory is not read**; the memory's
    /// other journals are, and a `conversations` folder elsewhere is a folder.
    #[test]
    fn a_conversations_journal_in_the_memory_is_not_read() {
        let s = IngestScope::new("", None);
        let episode =
            "groups/zen/conversations/2026-11-08-0308-claude-code/2026-11-08-0315-1989.yaml";
        assert_eq!(s.admits("journals", episode, 10), None);
        assert_eq!(
            s.admits("journals", "groups/zen/conversations/journal.yaml", 10),
            None
        );
        assert_eq!(
            s.admits(
                "journals",
                "groups/zen/topics/candle/2026-10-31-0034-7c25.yaml",
                10
            ),
            Some(Language::Yaml)
        );
        assert_eq!(
            s.admits("candle", "groups/zen/conversations/notes.md", 10),
            Some(Language::Markdown)
        );
    }

    /// **Nothing under the memory's `.diaries/` is ingested**, whatever its
    /// name says it is.
    #[test]
    fn nothing_under_the_memorys_diaries_is_read() {
        let s = IngestScope::new("", None);
        for path in [".diaries/salt", ".diaries/notes.md", ".diaries/x.yaml"] {
            assert_eq!(s.admits("journals", path, 10), None, "{path}");
        }
        assert_eq!(
            s.admits("candle", "diaries/notes.md", 10),
            Some(Language::Markdown),
            "another repository's folder is a folder"
        );
    }

    /// `1` is a repository's own files; `2` adds one folder down.
    #[test]
    fn depth_counts_from_the_repository_root() {
        let s = IngestScope::new("", Some(2));
        assert!(s.admits("r", "a.rs", 1).is_some());
        assert!(s.admits("r", "src/b.rs", 1).is_some());
        assert!(s.admits("r", "src/deep/c.rs", 1).is_none());
        assert!(IngestScope::new("", Some(1))
            .admits("r", "src/b.rs", 1)
            .is_none());
    }

    /// Full depth drops the bound and keeps the folder.
    #[test]
    fn full_depth_keeps_the_folder_and_drops_the_bound() {
        let s = IngestScope::new("alpha/src", Some(1));
        assert_eq!(s.full_depth(), IngestScope::new("alpha/src", None));
        assert!(s.full_depth().admits("alpha", "src/deep/x.rs", 1).is_some());
        assert!(s.full_depth().admits("alpha", "docs/a.md", 1).is_none());
    }

    /// A scope folder narrows the walk to one folder of one repository, and
    /// the depth bound counts from that folder.
    #[test]
    fn a_scope_folder_narrows_and_rebases_the_depth() {
        let s = IngestScope::new("/alpha/src/", Some(1));
        assert!(s.reaches("alpha") && !s.reaches("beta"));
        assert!(s.admits("alpha", "src/lib.rs", 1).is_some());
        assert!(
            s.admits("alpha", "src/deep/x.rs", 1).is_none(),
            "past the bound"
        );
        assert!(
            s.admits("alpha", "srcx/lib.rs", 1).is_none(),
            "a sibling, not inside"
        );
        assert!(s.admits("alpha", "docs/a.md", 1).is_none());
        assert!(s.admits("beta", "src/lib.rs", 1).is_none());
        let whole = IngestScope::new("alpha", None);
        assert!(whole.admits("alpha", "docs/a.md", 1).is_some());
        assert!(whole.admits("alphabet", "a.md", 1).is_none());
        assert_eq!(IngestScope::new(".", None), IngestScope::new("", None));
    }
}
