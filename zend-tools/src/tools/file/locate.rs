//! The file or folder a call names, resolved as a reader would: the path as
//! written in the repository named, the path less that repository's name in
//! front of it, the path in the repository whose name it does begin with, or
//! the path in the one other repository that holds it. When none holds it, a
//! refusal that names the closest paths the repository holds.
//!
//! **A wrong path is refused, never turned into another file.** Every read
//! fence names its file `<repo>/<path>`, so a path written with a repository's
//! name in front is the tools' own teaching, and it is read as the path it
//! means: `candle/ARCHITECTURE.md` in `candle`, and `candle` alone, for a
//! listing, its root. A model that believes a folder lives in the wrong
//! repository — `crates/sim/src` in `candle`, which `battle-cities` holds — is
//! answered from the repository that has it, and the answer names that
//! repository. Anything else that names nothing is the model's guess, and the
//! way out is to say so with what it was closest to: a model that wrote
//! `docs/architecture.md` for the root's `ARCHITECTURE.md` was once held, a
//! token at a time, to the paths that exist, and read
//! `docs/archived/kv_tier_migration.md` for it round after round — each call
//! answered as though it had found what it asked for.
//!
//! **A change is made only where it was named.** A call that writes —
//! `file_edit`, `file_delete`, `file_move` — follows the repository's own name
//! off its path, but a file another repository holds is named in the refusal,
//! never edited there ([`Reach::Named`]).

use std::cmp::Reverse;
use std::sync::Arc;

use zend_vfs::{RepoFiles, VfsStore};

use super::FileError;

/// The most paths a refusal names.
pub(crate) const NEAREST: usize = 3;

/// What a call names: a file, or a folder to list (`""`, the root).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    File,
    Folder,
}

/// How far a call's path is followed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reach {
    /// Into whichever repository holds it — a call that only reads.
    Workspace,
    /// In the repository named alone — a call that changes what it names.
    Named,
}

/// Where a call's path resolved: the repository, its store, and the path in
/// it.
pub(crate) struct Located {
    pub repo: String,
    pub store: Arc<VfsStore>,
    pub path: String,
}

/// The file or folder `path` names in `files`, `repo` named, as
/// [`resolutions`] orders the readings. When none holds it, `refuse` is given
/// what was not found and the closest paths the repository named holds
/// ([`missing`]), and the other repositories that hold `path` as written when
/// `reach` keeps the call where it was named.
pub(crate) fn locate(
    files: &RepoFiles,
    repo: &str,
    path: &str,
    kind: Kind,
    reach: Reach,
    refuse: impl FnOnce(String) -> FileError,
) -> Result<Located, FileError> {
    let named = files.repo(repo)?;
    let others: Vec<(String, Arc<VfsStore>)> =
        files.all().into_iter().filter(|(n, _)| n != repo).collect();
    let names: Vec<&str> = others.iter().map(|(n, _)| n.as_str()).collect();
    let mut elsewhere = Vec::new();
    for (in_repo, at) in resolutions(repo, path, &names) {
        let store = match in_repo == repo {
            true => Arc::clone(&named),
            false => match others.iter().find(|(n, _)| *n == in_repo) {
                Some((_, store)) => Arc::clone(store),
                None => continue,
            },
        };
        if !holds(&store, &at, kind)? {
            continue;
        }
        if in_repo != repo && reach == Reach::Named {
            elsewhere.push(format!("{in_repo}/{at}"));
            continue;
        }
        return Ok(Located {
            repo: in_repo,
            store,
            path: at,
        });
    }
    // The path as written, in every other repository: one holding it is the
    // answer a reader wants, several are named for the caller to choose.
    let mut holders = Vec::new();
    for (name, store) in &others {
        if holds(store, path, kind)? {
            holders.push((name.clone(), Arc::clone(store)));
        }
    }
    if reach == Reach::Workspace && holders.len() == 1 {
        let (repo, store) = holders.remove(0);
        return Ok(Located {
            repo,
            store,
            path: path.to_string(),
        });
    }
    elsewhere.extend(holders.iter().map(|(name, _)| format!("{name}/{path}")));
    let held = match kind {
        Kind::File => named.paths(""),
        Kind::Folder => folders_of(&named.paths("")),
    };
    let mut what = missing(repo, path, &held);
    if !elsewhere.is_empty() {
        what.push_str(&format!(
            "; held elsewhere: {} — name that repository as `repo`",
            quoted(&elsewhere)
        ));
    }
    Err(refuse(what))
}

/// Every reading of `path` named in `repo`, in the order they are tried, as
/// `(repository, path in it)`: as written; less `<repo>/` in front, or `repo`
/// alone as its root; and less another repository's name in front, of those
/// `others` names, in that repository.
fn resolutions(repo: &str, path: &str, others: &[&str]) -> Vec<(String, String)> {
    let mut readings = vec![(repo.to_string(), path.to_string())];
    if let Some(rest) = after_name(repo, path) {
        readings.push((repo.to_string(), rest.to_string()));
    }
    for other in others {
        if let Some(rest) = after_name(other, path) {
            readings.push((other.to_string(), rest.to_string()));
        }
    }
    readings
}

/// What follows the repository's `name` at the front of `path` — `""` when
/// `path` is the name alone, its root — if `path` begins with it as a whole
/// first component.
fn after_name<'a>(name: &str, path: &'a str) -> Option<&'a str> {
    let rest = path.strip_prefix(name)?;
    match rest {
        "" | "/" => Some(""),
        _ => rest.strip_prefix('/'),
    }
}

/// Whether `store` holds `path` as `kind`: a file, or a folder (`""`, its
/// root, always).
fn holds(store: &VfsStore, path: &str, kind: Kind) -> Result<bool, FileError> {
    Ok(match kind {
        Kind::File => !path.is_empty() && store.read_bytes(path)?.is_some(),
        Kind::Folder => path.is_empty() || store.list_dir(path)?.is_some(),
    })
}

/// `path` named as not found in `repo`, with the closest of the paths it
/// holds, `held` ([`nearest`]).
pub(crate) fn missing(repo: &str, path: &str, held: &[String]) -> String {
    let near = nearest(path, held);
    match near.is_empty() {
        true => format!("{path} in repository `{repo}`"),
        false => format!(
            "{path} in repository `{repo}`; the closest it holds: {}",
            quoted(&near)
        ),
    }
}

/// `paths`, each in backquotes, comma separated.
fn quoted<S: AsRef<str>>(paths: &[S]) -> String {
    paths
        .iter()
        .map(|p| format!("`{}`", p.as_ref()))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Up to [`NEAREST`] of `held` closest to `path`. Those with its file name,
/// case aside, come first — `docs/architecture.md` is the root's
/// `ARCHITECTURE.md` — and failing any, those sharing the most leading folders
/// with it. Either way the nearer to `path` from its root, by folders shared
/// and then by the characters its start shares, comes first.
pub(crate) fn nearest<'a>(path: &str, held: &'a [String]) -> Vec<&'a str> {
    let name = file_name(path);
    let named: Vec<&str> = held
        .iter()
        .map(String::as_str)
        .filter(|h| file_name(h).eq_ignore_ascii_case(name))
        .collect();
    let mut near = match named.is_empty() {
        false => named,
        true => {
            let most = held.iter().map(|h| folders_shared(path, h)).max();
            match most {
                Some(most) if most > 0 => held
                    .iter()
                    .map(String::as_str)
                    .filter(|h| folders_shared(path, h) == most)
                    .collect(),
                _ => Vec::new(),
            }
        }
    };
    near.sort_by_key(|h| {
        (
            Reverse(folders_shared(path, h)),
            Reverse(start_shared(path, h)),
            *h,
        )
    });
    near.truncate(NEAREST);
    near
}

/// Every folder `files` lie in, by its path, sorted: `a/b/c.rs` lies in `a`
/// and `a/b` — what a refused listing names the closest of.
pub(crate) fn folders_of(files: &[String]) -> Vec<String> {
    let mut folders: Vec<String> = files
        .iter()
        .flat_map(|f| f.match_indices('/').map(move |(at, _)| f[..at].to_string()))
        .collect();
    folders.sort();
    folders.dedup();
    folders
}

/// The last component of `path`.
fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// How many of `a`'s and `b`'s folders, from the root, are the same, case
/// aside.
fn folders_shared(a: &str, b: &str) -> usize {
    let folders = |p: &str| -> Vec<String> {
        let mut parts: Vec<String> = p.split('/').map(str::to_ascii_lowercase).collect();
        parts.pop();
        parts
    };
    folders(a)
        .iter()
        .zip(folders(b).iter())
        .take_while(|(x, y)| x == y)
        .count()
}

/// How many characters `a` and `b` share from their start, case aside.
fn start_shared(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(x, y)| x.eq_ignore_ascii_case(y))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held() -> Vec<String> {
        [
            "ARCHITECTURE.md",
            "README.md",
            "docs/README.md",
            "docs/archived/kv_tier_migration.md",
            "docs/archived/README.md",
            "zend/src/session/mod.rs",
            "zend/src/api/mod.rs",
            "zend/src/main.rs",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    }

    /// **The file name finds the file, wherever and however it is cased**:
    /// `docs/architecture.md` is the root's `ARCHITECTURE.md`, never the
    /// archived document that shares its start.
    #[test]
    fn the_file_name_finds_the_file_case_aside() {
        assert_eq!(
            nearest("docs/architecture.md", &held()),
            ["ARCHITECTURE.md"]
        );
    }

    /// **Of the files with its name, the nearer by folders comes first**, and
    /// at most three are named.
    #[test]
    fn of_the_same_name_the_nearer_comes_first() {
        assert_eq!(
            nearest("docs/crates/readme.md", &held()),
            ["docs/README.md", "docs/archived/README.md", "README.md"]
        );
    }

    /// **With no file of its name, the paths sharing the most folders**, the
    /// one whose start it shares most first: a misspelt folder finds the
    /// folder it meant.
    #[test]
    fn with_no_file_of_its_name_the_folders_decide() {
        assert_eq!(
            nearest("zend/src/sesion/lib.rs", &held()),
            [
                "zend/src/session/mod.rs",
                "zend/src/api/mod.rs",
                "zend/src/main.rs"
            ]
        );
    }

    /// **A path near nothing names nothing.**
    #[test]
    fn a_path_near_nothing_names_nothing() {
        assert!(nearest("nowhere/at/all.txt", &held()).is_empty());
        assert_eq!(
            missing("candle", "nowhere/at/all.txt", &held()),
            "nowhere/at/all.txt in repository `candle`"
        );
    }

    #[test]
    fn a_refusal_names_the_closest_paths() {
        assert_eq!(
            missing("candle", "docs/architecture.md", &held()),
            "docs/architecture.md in repository `candle`; the closest it holds: `ARCHITECTURE.md`"
        );
    }

    #[test]
    fn a_files_folders_are_every_folder_it_lies_in() {
        let files = ["a/b/c.rs", "a/d.rs", "e.rs"].map(String::from);
        assert_eq!(folders_of(&files), ["a", "a/b"]);
    }

    /// **A wrong folder names the folder it meant**: `zend/src/sesion` is none
    /// of the repository's folders, and of those beside it `zend/src/session`
    /// shares the most of its start.
    #[test]
    fn a_wrong_folder_names_the_nearest_folders() {
        let folders = folders_of(&held());
        assert_eq!(
            missing("candle", "zend/src/sesion", &folders),
            "zend/src/sesion in repository `candle`; the closest it holds: \
             `zend/src/session`, `zend/src/api`"
        );
    }

    /// **A repository's name in front is taken off, and alone it is the
    /// root** — only as a whole first component.
    #[test]
    fn a_repositorys_name_in_front_is_taken_off() {
        assert_eq!(
            after_name("candle", "candle/zend/src/main.rs"),
            Some("zend/src/main.rs")
        );
        assert_eq!(after_name("candle", "candle"), Some(""));
        assert_eq!(after_name("candle", "candle/"), Some(""));
        assert_eq!(after_name("candle", "candle-conversation/src/lib.rs"), None);
        assert_eq!(after_name("candle", "zend/src/main.rs"), None);
    }

    /// **The readings, in order**: as written, less the named repository's
    /// name, then in the repository whose name it begins with.
    #[test]
    fn the_readings_of_a_path_in_order() {
        let r = |a: &str, b: &str| (a.to_string(), b.to_string());
        assert_eq!(
            resolutions("candle", "candle/docs", &["battle-cities"]),
            [r("candle", "candle/docs"), r("candle", "docs")]
        );
        assert_eq!(
            resolutions("candle", "battle-cities/crates", &["battle-cities"]),
            [
                r("candle", "battle-cities/crates"),
                r("battle-cities", "crates")
            ]
        );
        assert_eq!(
            resolutions("candle", "crates", &["battle-cities"]),
            [r("candle", "crates")]
        );
    }
}
