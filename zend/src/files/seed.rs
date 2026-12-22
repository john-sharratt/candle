//! The seed: the knowledge base's mandatory files
//! (`docs/placed_section_layout.md` §3.5b) — for each repository, in the
//! workspace's order, its root listing and its anchor documents (README,
//! ARCHITECTURE, AGENTS, CLAUDE) as its default branch holds them.
//!
//! They are ingested as every file is, each cut into sections and sealed
//! alone, and named here at startup as the files every free knowledge base the
//! seed dial leaves on places whole, inside the `files` range and outside the
//! competition. The range must hold them with room for the rest; a schema
//! whose range does not is refused.
//!
//! A turn with no tools opens on the seed without an agent's instruction files
//! ([`AGENT_FILES`]), whatever they name, and without the anchor documents
//! that mention calling a tool (`tool_free`): the listings, and each README
//! or ARCHITECTURE that never does. An instruction file is written to an agent
//! that has tools, and a turn shown it reads it as its own instructions.

use std::collections::HashSet;

use candle_conversation::files::{leaves_room, mandatory_records, MandatoryFiles};
use candle_conversation::projection::{Builder, SystemPromptItem};
use candle_conversation::ConversationEngine;
use zend_vfs::vfs::Tree;
use zend_vfs::{GitError, RepoPath, Rev};

use super::tool_free::{mentions_tools, tool_names};
use super::{records, FILES_COLLECTION};
use crate::branch_ingest::walk::RepoBranches;
use crate::journal::opening::SeedRead;

/// Anchor documents, in seed order after a repository's root listing.
/// Matched case-insensitively against the repository's own root files —
/// never a subfolder's.
pub const ANCHOR_FILES: [&str; 4] = ["README.md", "ARCHITECTURE.md", "AGENTS.md", "CLAUDE.md"];

/// The anchor documents that are an agent's instructions: placed on a turn
/// with tools only.
pub const AGENT_FILES: [&str; 2] = ["AGENTS.md", "CLAUDE.md"];

/// The workspace paths of one repository's seed: its root listing, then each
/// anchor document its default branch holds at the root, matched
/// case-insensitively, in [`ANCHOR_FILES`] order — every one for a turn with
/// tools, and for a turn without, those that are no agent's instructions
/// ([`AGENT_FILES`]) and never mention a tool of `tools` ([`mentions_tools`]).
/// A repository with no branch contributes nothing.
pub fn repo_seed(repo: &RepoBranches, tools: &HashSet<&str>) -> Result<MandatoryFiles, GitError> {
    let Some(tip) = repo.tips.first() else {
        return Ok(MandatoryFiles::default());
    };
    let rev = Rev::Oid(tip.tip.clone());
    let blobs = repo.repo.blobs();
    let Some((_, tree_id)) = blobs.commit_of(&rev)? else {
        return Ok(MandatoryFiles::default());
    };
    let tree = Tree::read(&repo.repo, &tree_id)?;
    let children = tree.children("");
    let listing = format!("{}/", repo.name);
    let mut out = MandatoryFiles {
        with_tools: vec![listing.clone()],
        without_tools: vec![listing],
    };
    for anchor in ANCHOR_FILES {
        let found = children
            .iter()
            .find(|(path, _, is_dir)| !is_dir && path.eq_ignore_ascii_case(anchor));
        if let Some((path, _, _)) = found {
            let at = format!("{}/{path}", repo.name);
            let text = blobs
                .read_at(&rev, &RepoPath::parse(path)?)?
                .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                .unwrap_or_default();
            if !AGENT_FILES.contains(&anchor) && !mentions_tools(&text, tools) {
                out.without_tools.push(at.clone());
            }
            out.with_tools.push(at);
        }
    }
    Ok(out)
}

/// What the seed's `paths` read: each root listing by its repository, each
/// anchor by its path — what a dialogue's journal opens by saying it read.
pub fn seed_read(paths: &[String]) -> SeedRead {
    let mut read = SeedRead::default();
    for path in paths {
        match path.strip_suffix('/') {
            Some(repo) => read.listings.push(repo.to_string()),
            None => read.documents.push(path.clone()),
        }
    }
    read
}

/// The positions `builder`'s `files` collection reserves on an engine of
/// `native` context; `None` when it reserves none.
fn files_range(builder: &Builder, native: Option<usize>) -> Option<usize> {
    builder
        .schema()
        .system_prompt
        .items
        .iter()
        .find_map(|item| match item {
            SystemPromptItem::Collection(c) if c.name == FILES_COLLECTION => c.range,
            _ => None,
        })
        .map(|range| range.positions(native))
}

/// Name the seed of `repos` as `engine`'s mandatory files, returning them. A
/// repository whose tree cannot be read is left out of the seed, and said so.
/// Refused when the mandatory files the substrate already holds take more
/// than half of `builder`'s `files` range.
pub fn install(
    engine: &ConversationEngine,
    builder: &Builder,
    repos: &[RepoBranches],
) -> anyhow::Result<MandatoryFiles> {
    let tools = tool_names();
    let mut files = MandatoryFiles::default();
    for repo in repos {
        match repo_seed(repo, &tools) {
            Ok(of_repo) => {
                files.with_tools.extend(of_repo.with_tools);
                files.without_tools.extend(of_repo.without_tools);
            }
            Err(e) => tracing::warn!(
                repo = %repo.name,
                "the seed leaves this repository out: its tree could not be read: {e}"
            ),
        }
    }
    let conversation = engine.conversation();
    let native = conversation.read().trained_window();
    if let Some(positions) = files_range(builder, native) {
        let held = records::all(&conversation);
        let mandatory = mandatory_records(&held, &files.with_tools);
        anyhow::ensure!(
            leaves_room(&mandatory, positions),
            "the seed's {} files take {} tokens, more than half the knowledge base's \
             {positions}-position range",
            mandatory.len(),
            mandatory.iter().map(|r| r.tokens()).sum::<u32>(),
        );
    }
    engine.set_mandatory_files(files.clone());
    let left_out: Vec<&String> = files
        .with_tools
        .iter()
        .filter(|p| !files.without_tools.contains(p))
        .collect();
    tracing::info!(
        files = files.with_tools.len(),
        ?left_out,
        "seed installed: the repositories' roots, the knowledge base's mandatory files; \
         a turn with no tools leaves out the agents' instruction files and the documents \
         that mention calling a tool",
    );
    Ok(files)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::process::Command;

    use zend_vfs::Repo;

    use super::*;

    fn git(dir: &Path, args: &[&str]) {
        let out = Command::new("git")
            .args(args)
            .current_dir(dir)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}: {out:?}");
    }

    fn write(dir: &Path, rel: &str, text: &str) {
        let path = dir.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    fn repo() -> (tempfile::TempDir, RepoBranches) {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        git(dir, &["init", "-q", "-b", "main"]);
        git(dir, &["config", "user.email", "t@t"]);
        git(dir, &["config", "user.name", "t"]);
        write(dir, "README.md", "# R\n");
        write(dir, "agents.md", "read files with `Read` only");
        write(dir, "CLAUDE.md", "Read the architecture page first.\n");
        write(dir, "src/lib.rs", "fn x() {}\n");
        write(dir, "docs/README.md", "not the root's\n");
        git(dir, &["add", "-A"]);
        git(dir, &["commit", "-q", "-m", "c"]);
        let branches = RepoBranches::read("r", Repo::open(dir).unwrap()).unwrap();
        (tmp, branches)
    }

    /// **The seed names a repository's root listing and its anchor
    /// documents**: the listing first, then README and the lower-case
    /// `agents.md` matched as AGENTS, then CLAUDE, a subfolder's README left
    /// out. A turn with no tools leaves out both instruction files:
    /// `agents.md`, which names a tool, and `CLAUDE.md`, which names none.
    #[test]
    fn the_seed_names_the_root_listing_and_its_anchor_documents() {
        let (_tmp, repo) = repo();
        let tools: HashSet<&str> = ["Read"].into_iter().collect();
        let seed = repo_seed(&repo, &tools).unwrap();
        assert_eq!(
            seed.with_tools,
            ["r/", "r/README.md", "r/agents.md", "r/CLAUDE.md"]
        );
        assert_eq!(seed.without_tools, ["r/", "r/README.md"]);
        let read = seed_read(&seed.with_tools);
        assert_eq!(read.listings, ["r"]);
        assert_eq!(
            read.documents,
            ["r/README.md", "r/agents.md", "r/CLAUDE.md"]
        );
    }

    /// **The files range is read off the schema** for the engine's context.
    #[test]
    fn the_files_range_is_read_off_the_schema() {
        let yaml = r#"
system_prompt:
  items:
    - kind: section
      id: open
      content: "open"
    - kind: collection
      name: files
      selection: { kind: always_visible }
      range: { tokens: 1000, small_context: 100 }
      sections: []
layers:
  - name: dialogue
    window: 4000
    score_formula: max
    budget: { priority: 100 }
    summary:
      turns:
        max_tokens: 256
        user: { system_prompt: c, user_prompt: c }
        assistant: { system_prompt: c, user_prompt: c }
    groups:
      - id: convo
        selection: { kind: always_visible }
"#;
        let b = Builder::from_yaml(yaml).unwrap();
        assert_eq!(files_range(&b, Some(262_144)), Some(1_000));
        assert_eq!(files_range(&b, Some(32_768)), Some(100));
    }
}
