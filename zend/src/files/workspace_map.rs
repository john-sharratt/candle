//! The workspace map: the section of the system prompt just ahead of the
//! knowledge base (`workspace_map` in `projection.yaml`) that names each
//! repository the workspace holds, what it is, its main files — the seed's
//! anchor documents — and its crates (`docs/placed_section_layout.md` §3.5h).
//!
//! The knowledge base places several repositories' documents side by side, and
//! a document that lists its own project's parts says nothing of whose they
//! are where it is quoted. The map says once, before any file, that a file
//! speaks for its own repository alone, and which crates each holds: a crate a
//! document names belongs to the repository whose line has it. Every query
//! attends it whole (`pin: true` in `projection.yaml`).
//!
//! This module names no repository's paths: it is a file of the knowledge base
//! itself, and an example of a mistaken one reads there as evidence for it.
//!
//! It names no tool, since a turn with none reads it too: saying how "a file
//! tool" names a file, it had such a turn reach for one. How a file tool takes
//! a repository is said by the persona of a turn that has tools.
//!
//! Written at startup from the repositories and the seed, so it changes only
//! when they do; the section is sealed by its content, prefilled again only
//! then, and its slot keeps the knowledge base where it stands. The members
//! are addressed behind their recorded frame (§3.5g), so the map's text never
//! readdresses a file.

use std::collections::BTreeMap;

use candle_conversation::files::MandatoryFiles;
use zend_vfs::vfs::Tree;
use zend_vfs::{GitError, RepoPath, Rev};

use crate::branch_ingest::walk::RepoBranches;

/// The schema's name for the map's section.
pub const WORKSPACE_MAP_SECTION: &str = "workspace_map";

/// The most characters of a README's opening paragraph the map keeps.
const ABOUT_CHARS: usize = 200;

/// One repository as the map names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapEntry {
    pub name: String,
    /// What it is, from its README ([`about`]).
    pub about: Option<String>,
    /// Its main files, by their path in it.
    pub files: Vec<String>,
    /// Its crates ([`crates`]).
    pub crates: Vec<String>,
}

/// The map of `repos`, each with the seed's anchor documents of it.
pub fn text(repos: &[RepoBranches], seed: &MandatoryFiles) -> String {
    let entries: Vec<MapEntry> = repos
        .iter()
        .map(|repo| {
            let (about, crates) = match root(repo) {
                Ok((readme, crates)) => (readme.as_deref().and_then(about), crates),
                Err(e) => {
                    tracing::warn!(repo = %repo.name, "the workspace map reads no tree: {e}");
                    (None, Vec::new())
                }
            };
            let inside = format!("{}/", repo.name);
            let files = seed
                .with_tools
                .iter()
                .filter_map(|path| path.strip_prefix(&inside))
                .filter(|path| !path.is_empty())
                .map(str::to_string)
                .collect();
            MapEntry {
                name: repo.name.clone(),
                about,
                files,
                crates,
            }
        })
        .collect();
    render(&entries)
}

/// The map's text for `entries`, in order; nothing when there are none.
pub fn render(entries: &[MapEntry]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let holds = match entries.len() {
        1 => "one repository".to_string(),
        n => format!("{n} repositories"),
    };
    let mut out = format!(
        "# Workspace\n\nThe workspace holds {holds}, each with files of its own: a path is \
         relative to its repository. A file speaks only for its own repository: what it says a \
         project is, holds or runs is true there and nowhere else, so files that seem to \
         disagree may simply describe different repositories.\n\n"
    );
    for entry in entries {
        out.push_str(&format!("- `{}`", entry.name));
        if let Some(about) = &entry.about {
            out.push_str(&format!(": {about}"));
        }
        if !entry.files.is_empty() {
            let files: Vec<String> = entry.files.iter().map(|f| format!("`{f}`")).collect();
            out.push_str(&format!("\n  Main files: {}.", files.join(", ")));
        }
        if !entry.crates.is_empty() {
            out.push_str(&format!("\n  Its crates: {}.", entry.crates.join("; ")));
        }
        out.push('\n');
    }
    out
}

/// What a README says its repository is: its title, then its opening
/// paragraph — the first lines of prose after the title, past pictures,
/// badges, quotes and headings — with its emphasis and links' targets taken
/// out and cut at a word to [`ABOUT_CHARS`].
pub fn about(readme: &str) -> Option<String> {
    let lines: Vec<&str> = readme.lines().map(str::trim).collect();
    let mut at = 0;
    let mut title = None;
    while at < lines.len() {
        let line = lines[at];
        if let Some(heading) = line.strip_prefix("# ") {
            title = Some(heading.trim().to_string());
            at += 1;
            break;
        }
        let underlined = lines
            .get(at + 1)
            .is_some_and(|next| !next.is_empty() && next.chars().all(|c| c == '='));
        if !line.is_empty() && underlined {
            title = Some(line.to_string());
            at += 2;
            break;
        }
        if !line.is_empty() {
            break;
        }
        at += 1;
    }
    let prose = |line: &str| {
        !line.is_empty()
            && !line.starts_with('#')
            && !line.starts_with('>')
            && !line.starts_with("![")
            && !line.starts_with("[![")
            && !line.starts_with('<')
            && !line.chars().all(|c| c == '=' || c == '-')
    };
    let paragraph: Vec<&str> = lines[at..]
        .iter()
        .skip_while(|line| !prose(line))
        .take_while(|line| prose(line))
        .copied()
        .collect();
    let paragraph = cut(&unlink(&paragraph.join(" ").replace("**", "")), ABOUT_CHARS);
    match (title, paragraph.is_empty()) {
        (Some(title), false) => Some(format!("{title} — {paragraph}")),
        (Some(title), true) => Some(title),
        (None, false) => Some(paragraph),
        (None, true) => None,
    }
}

/// `text` with each markdown link `[words](target)` as its words.
fn unlink(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let Some(close) = rest[open..].find("](").map(|c| open + c) else {
            break;
        };
        let Some(end) = rest[close + 2..].find(')').map(|e| close + 2 + e) else {
            break;
        };
        out.push_str(&rest[..open]);
        out.push_str(&rest[open + 1..close]);
        rest = &rest[end + 1..];
    }
    out.push_str(rest);
    out
}

/// `text` cut to at most `chars` characters at a word, an ellipsis saying so.
fn cut(text: &str, chars: usize) -> String {
    if text.chars().count() <= chars {
        return text.to_string();
    }
    let head: String = text.chars().take(chars).collect();
    let at_word = head
        .rfind(' ')
        .map_or(head.as_str(), |space| &head[..space]);
    format!("{}…", at_word.trim_end_matches([',', ';', ':']))
}

/// The crates of a repository whose files are `paths`: the folders at its root
/// that hold a `Cargo.toml`, by name, then each folder that holds several, with
/// theirs — `crates/ holds client, server`. A folder deeper, or alone in its
/// folder, is not named: the map is what tells one repository from another, not
/// an index of either.
pub fn crates<'a>(paths: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut at_root = Vec::new();
    let mut under: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for folder in paths.filter_map(|p| p.strip_suffix("/Cargo.toml")) {
        match folder.split_once('/') {
            None => at_root.push(folder),
            Some((parent, name)) if !name.contains('/') => {
                under.entry(parent).or_default().push(name)
            }
            Some(_) => {}
        }
    }
    let mut out = Vec::new();
    if !at_root.is_empty() {
        out.push(at_root.join(", "));
    }
    for (parent, names) in under {
        // A folder that is a crate is named, whatever examples it holds.
        if names.len() > 1 && !at_root.contains(&parent) {
            out.push(format!("{parent}/ holds {}", names.join(", ")));
        }
    }
    out
}

/// The README at `repo`'s root on its default branch, matched as the seed
/// matches it, `None` when it has none; and its crates.
fn root(repo: &RepoBranches) -> Result<(Option<String>, Vec<String>), GitError> {
    let none = (None, Vec::new());
    let Some(tip) = repo.tips.first() else {
        return Ok(none);
    };
    let rev = Rev::Oid(tip.tip.clone());
    let blobs = repo.repo.blobs();
    let Some((_, tree_id)) = blobs.commit_of(&rev)? else {
        return Ok(none);
    };
    let tree = Tree::read(&repo.repo, &tree_id)?;
    let crates = crates(tree.files().map(|(path, _, _)| path));
    let Some((path, _, _)) = tree
        .children("")
        .into_iter()
        .find(|(path, _, is_dir)| !is_dir && path.eq_ignore_ascii_case("README.md"))
    else {
        return Ok((None, crates));
    };
    let text = blobs
        .read_at(&rev, &RepoPath::parse(&path)?)?
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned());
    Ok((text, crates))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A README's title and opening paragraph say what its repository is**:
    /// past a picture, badges and a quote, its emphasis and its links'
    /// targets taken out, an `=`-underlined title read as a `#` one.
    #[test]
    fn a_readme_says_what_its_repository_is() {
        assert_eq!(
            about(
                "# One Card, One Stack\n\n**Constraint-Driven Architecture for Asymptotically \
                 Stable Inference over Unbounded Agent Memory**\n\n> Research fork of \
                 [Hugging Face Candle](https://github.com/huggingface/candle).\n"
            )
            .as_deref(),
            Some(
                "One Card, One Stack — Constraint-Driven Architecture for Asymptotically \
                 Stable Inference over Unbounded Agent Memory"
            )
        );
        assert_eq!(
            about(
                "Battle Cities - The Awakening of Zen\n=====\n\n![til](./title.gif)\n\n\
                 [![License](https://x/badge.svg)](LICENSE.md)\n\n> *\"The age of Battle \
                 Cities... had begun.\"*\n\nA massively multiplayer online strategy game.\n"
            )
            .as_deref(),
            Some("Battle Cities - The Awakening of Zen — A massively multiplayer online strategy game.")
        );
        assert_eq!(
            about(
                "# Yen Bot\n\n**Made by Zen.** Yen Bot ([yenbot.com.au](https://yenbot.com.au)) \
                 is a site\nof small apps.\n\nOne Rust binary.\n"
            )
            .as_deref(),
            Some("Yen Bot — Made by Zen. Yen Bot (yenbot.com.au) is a site of small apps.")
        );
        assert_eq!(about("").as_deref(), None);
        assert_eq!(about("# Notes\n").as_deref(), Some("Notes"));
    }

    /// **A long opening is cut at a word**, an ellipsis saying so.
    #[test]
    fn a_long_opening_is_cut_at_a_word() {
        assert_eq!(cut("one two three", 9), "one two…");
        assert_eq!(cut("one two, three", 9), "one two…");
        assert_eq!(cut("short", 9), "short");
    }

    /// **A repository's crates are the folders its manifests stand in**: those
    /// at its root by name, a folder of several with what it holds, and none of
    /// a crate's own examples, a lone patch or anything deeper.
    #[test]
    fn a_repositorys_crates_are_where_its_manifests_stand() {
        let paths = [
            "Cargo.toml",
            "README.md",
            "core/Cargo.toml",
            "core/src/lib.rs",
            "nn/Cargo.toml",
            "nn/bert/Cargo.toml",
            "nn/yolo/Cargo.toml",
            "crates/client/Cargo.toml",
            "crates/server/Cargo.toml",
            "crates/server/fuzz/Cargo.toml",
            "patches/one/Cargo.toml",
        ];
        assert_eq!(
            crates(paths.into_iter()),
            ["core, nn", "crates/ holds client, server"]
        );
        assert!(crates(["README.md"].into_iter()).is_empty());
    }

    /// **The map names each repository, what it is, its main files and its
    /// crates**, and no tool.
    #[test]
    fn the_map_names_each_repository_and_its_main_files() {
        let entries = vec![
            MapEntry {
                name: "candle".into(),
                about: Some("One Card, One Stack".into()),
                files: vec!["README.md".into(), "AGENTS.md".into()],
                crates: vec!["core, nn".into(), "crates/ holds client, server".into()],
            },
            MapEntry {
                name: "journals".into(),
                about: None,
                files: Vec::new(),
                crates: Vec::new(),
            },
        ];
        assert_eq!(
            render(&entries),
            "# Workspace\n\nThe workspace holds 2 repositories, each with files of its own: a \
             path is relative to its repository. A file speaks only for its own repository: what \
             it says a project is, holds or runs is true there and nowhere else, so files that \
             seem to disagree may simply describe different repositories.\n\n- `candle`: One Card, One Stack\n  Main files: \
             `README.md`, `AGENTS.md`.\n  Its crates: core, nn; crates/ holds client, server.\n- `journals`\n"
        );
        assert!(render(&entries[..1]).contains("holds one repository,"));
        assert_eq!(render(&[]), "");
    }
}
