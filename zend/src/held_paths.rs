//! What a round holds its file calls' repositories and search prefixes to
//! (`docs/stencil_tree.md` §9.2): the workspace's repositories, and each one's
//! directories as the conversation's store holds them now, its own writes
//! included.
//!
//! **A path is not held.** Held to the files that exist, a path the model
//! guessed wrong was not refused but finished, a token at a time, as whichever
//! file shared its start: `docs/architecture.md`, for the root's
//! `ARCHITECTURE.md`, was written `docs/archived/kv_tier_migration.md`, round
//! after round, each read answered as though it had found what it asked for.
//! The file tools resolve a path themselves (`zend_tools`' `file::locate`): the
//! repository's name in front of it is taken off, and a path that names nothing
//! is refused with the closest files the repository holds.

use std::collections::{BTreeSet, HashMap};
use std::iter;

use candle_conversation::stencil::FieldHold;
use zend_tools::registry;
use zend_vfs::RepoFiles;

/// The tools whose `repo` names one repository of the workspace.
const ONE_REPO: [&str; 10] = [
    "file_read",
    "file_edit",
    "file_delete",
    "file_move",
    "file_upload",
    "file_image",
    "file_list",
    "file_present",
    "write",
    "file_download",
];

/// The tools whose `repo` names a repository or `*`, every one of them.
const ANY_REPO: [&str; 2] = ["file_grep", "file_search"];

/// What `repo` takes in [`ANY_REPO`] to cover every repository.
const EVERY: &str = "*";

/// `tools` and every alias each answers to.
fn names_of(tools: &[&str]) -> Vec<String> {
    tools
        .iter()
        .flat_map(|tool| iter::once(*tool).chain(registry::aliases(tool).iter().copied()))
        .map(str::to_string)
        .collect()
}

/// Every directory `files` lie in, by its path: `a/b/c.rs` lies in `a` and
/// `a/b`.
fn dirs_of(files: &[String]) -> BTreeSet<String> {
    let mut dirs = BTreeSet::new();
    for file in files {
        let mut at = 0;
        while let Some(slash) = file[at..].find('/') {
            at += slash;
            dirs.insert(file[..at].to_string());
            at += 1;
        }
    }
    dirs
}

/// The holds of a workspace whose repositories hold `repos`' files, each
/// `(repository, its files)`.
pub fn holds_of(repos: &[(String, Vec<String>)]) -> Vec<FieldHold> {
    let names: Vec<String> = repos.iter().map(|(name, _)| name.clone()).collect();
    let mut prefixes = HashMap::new();
    let mut every_prefix = BTreeSet::new();
    for (repo, paths) in repos {
        // A search prefix is a directory, with or without its closing `/`.
        let prefix: BTreeSet<String> = dirs_of(paths)
            .iter()
            .flat_map(|d| [d.clone(), format!("{d}/")])
            .collect();
        every_prefix.extend(prefix.iter().cloned());
        prefixes.insert(vec![repo.clone()], prefix.into_iter().collect());
    }
    prefixes.insert(vec![EVERY.to_string()], every_prefix.into_iter().collect());
    let unkeyed = |values: Vec<String>| HashMap::from([(Vec::new(), values)]);
    let any_repo: Vec<String> = names.iter().cloned().chain([EVERY.to_string()]).collect();
    let hold = |tools: &[&str], field: &str, on: &[&str], table| FieldHold {
        tools: names_of(tools),
        field: field.to_string(),
        on: on.iter().map(|f| f.to_string()).collect(),
        table,
    };
    vec![
        hold(&ONE_REPO, "repo", &[], unkeyed(names)),
        hold(&ANY_REPO, "repo", &[], unkeyed(any_repo)),
        hold(&ANY_REPO, "prefix", &["repo"], prefixes),
    ]
}

/// The holds of `files` as the conversation's store holds them now.
pub fn holds(files: &RepoFiles) -> Vec<FieldHold> {
    let repos: Vec<(String, Vec<String>)> = files
        .all()
        .into_iter()
        .map(|(name, store)| (name, store.paths("")))
        .collect();
    holds_of(&repos)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repos() -> Vec<(String, Vec<String>)> {
        vec![
            (
                "candle".to_string(),
                vec![
                    "README.md".to_string(),
                    "candle-conversation/src/turn_layout.rs".to_string(),
                    "candle-conversation/build.rs".to_string(),
                ],
            ),
            (
                "journals".to_string(),
                vec!["groups/zen/journal.yaml".to_string()],
            ),
        ]
    }

    fn table<'a>(
        holds: &'a [FieldHold],
        tool: &str,
        field: &str,
    ) -> &'a HashMap<Vec<String>, Vec<String>> {
        &holds
            .iter()
            .find(|h| h.field == field && h.tools.iter().any(|t| t == tool))
            .unwrap_or_else(|| panic!("{tool}.{field} is not held"))
            .table
    }

    fn key(repo: &str) -> Vec<String> {
        vec![repo.to_string()]
    }

    /// **A file call names a repository the workspace has**, and a search may
    /// name every one.
    #[test]
    fn a_repo_is_one_of_the_workspaces() {
        let holds = holds_of(&repos());
        assert_eq!(
            table(&holds, "file_read", "repo")[&Vec::new()],
            ["candle", "journals"]
        );
        assert_eq!(
            table(&holds, "write", "repo")[&Vec::new()],
            ["candle", "journals"]
        );
        assert_eq!(
            table(&holds, "file_grep", "repo")[&Vec::new()],
            ["candle", "journals", "*"]
        );
    }

    /// **No tool's path is held**: a path the model guessed wrong is the
    /// tool's to refuse with the files it was closest to, never the grammar's
    /// to finish as another file.
    #[test]
    fn no_path_is_held() {
        let holds = holds_of(&repos());
        assert!(!holds.iter().any(|h| h.field == "path"));
    }

    /// **A search prefix is a directory, with or without its `/`, and across
    /// every repository for `*`.**
    #[test]
    fn directories_are_held_for_searches() {
        let holds = holds_of(&repos());
        assert_eq!(
            table(&holds, "file_search", "prefix")[&key("journals")],
            ["groups", "groups/", "groups/zen", "groups/zen/"]
        );
        let every = &table(&holds, "file_grep", "prefix")[&key("*")];
        assert!(every.contains(&"candle-conversation/src/".to_string()));
        assert!(every.contains(&"groups/zen".to_string()));
    }

    #[test]
    fn a_files_directories_are_every_folder_it_lies_in() {
        let dirs = dirs_of(&[
            "a/b/c.rs".to_string(),
            "a/d.rs".to_string(),
            "e.rs".to_string(),
        ]);
        assert_eq!(dirs.into_iter().collect::<Vec<_>>(), ["a", "a/b"]);
    }
}
