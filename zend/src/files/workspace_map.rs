//! The workspace map: the section of the system prompt just ahead of the
//! knowledge base (`workspace_map` in `projection.yaml`) that names each
//! repository the workspace holds, what it is, and its main files — the seed's
//! anchor documents (`docs/placed_section_layout.md` §3.5h).
//!
//! The knowledge base places several repositories' READMEs and AGENTS files
//! side by side, each fenced by its path, and nothing said which repository
//! was which: a tour of `candle` (2026-12-18) took battle-cities' documents
//! for candle's, asked candle for `docs/architecture.md` and `crates/sim/`, and
//! described one project made of both. The map says it once, before any file,
//! and says that a file speaks for its own repository alone: with the map but
//! not that, a tour (2026-12-22) still read battle-cities' folder map against
//! candle's tree and called it stale.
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
}

/// The map of `repos`, each with the seed's anchor documents of it.
pub fn text(repos: &[RepoBranches], seed: &MandatoryFiles) -> String {
    let entries: Vec<MapEntry> = repos
        .iter()
        .map(|repo| {
            let about = match readme(repo) {
                Ok(text) => text.as_deref().and_then(about),
                Err(e) => {
                    tracing::warn!(repo = %repo.name, "the workspace map reads no README: {e}");
                    None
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

/// The README at `repo`'s root on its default branch, matched as the seed
/// matches it; `None` when it has none.
fn readme(repo: &RepoBranches) -> Result<Option<String>, GitError> {
    let Some(tip) = repo.tips.first() else {
        return Ok(None);
    };
    let rev = Rev::Oid(tip.tip.clone());
    let blobs = repo.repo.blobs();
    let Some((_, tree_id)) = blobs.commit_of(&rev)? else {
        return Ok(None);
    };
    let tree = Tree::read(&repo.repo, &tree_id)?;
    let Some((path, _, _)) = tree
        .children("")
        .into_iter()
        .find(|(path, _, is_dir)| !is_dir && path.eq_ignore_ascii_case("README.md"))
    else {
        return Ok(None);
    };
    Ok(blobs
        .read_at(&rev, &RepoPath::parse(&path)?)?
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned()))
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

    /// **The map names each repository, what it is and its main files**, and
    /// no tool.
    #[test]
    fn the_map_names_each_repository_and_its_main_files() {
        let entries = vec![
            MapEntry {
                name: "candle".into(),
                about: Some("One Card, One Stack".into()),
                files: vec!["README.md".into(), "AGENTS.md".into()],
            },
            MapEntry {
                name: "journals".into(),
                about: None,
                files: Vec::new(),
            },
        ];
        assert_eq!(
            render(&entries),
            "# Workspace\n\nThe workspace holds 2 repositories, each with files of its own: a \
             path is relative to its repository. A file speaks only for its own repository: what \
             it says a project is, holds or runs is true there and nowhere else, so files that \
             seem to disagree may simply describe different repositories.\n\n- `candle`: One Card, One Stack\n  Main files: \
             `README.md`, `AGENTS.md`.\n- `journals`\n"
        );
        assert!(render(&entries[..1]).contains("holds one repository,"));
        assert_eq!(render(&[]), "");
    }
}
