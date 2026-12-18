//! The file a call names: the path as written, or the path less the
//! repository's own name in front of it; and when neither is there, a refusal
//! that names the closest paths the repository holds.
//!
//! **A wrong path is refused, never turned into another file.** Every read
//! fence names its file `<repo>/<path>`, so a path written with the
//! repository's name in front is the tools' own teaching, and it is read as
//! the path it means. Anything else that names no file is the model's guess,
//! and the way out is to say so with the files it was closest to: a model that
//! wrote `docs/architecture.md` for the root's `ARCHITECTURE.md` was held, a
//! token at a time, to the paths that exist, and read
//! `docs/archived/kv_tier_migration.md` for it round after round — each call
//! answered as though it had found what it asked for.

use std::cmp::Reverse;

use zend_vfs::VfsStore;

use super::FileError;

/// The most paths a refusal names.
pub(crate) const NEAREST: usize = 3;

/// The path in `store`, repository `repo`, that `path` names: `path` itself
/// when the store holds it, or what follows `<repo>/` when `path` begins with
/// the repository's name and the store holds that. Otherwise `refuse` is given
/// what was not found and the closest paths the repository holds
/// ([`missing`]).
pub(crate) fn locate(
    store: &VfsStore,
    repo: &str,
    path: &str,
    refuse: impl FnOnce(String) -> FileError,
) -> Result<String, FileError> {
    if store.read_bytes(path)?.is_some() {
        return Ok(path.to_string());
    }
    if let Some(rest) = unprefixed(repo, path) {
        if store.read_bytes(rest)?.is_some() {
            return Ok(rest.to_string());
        }
    }
    Err(refuse(missing(repo, path, &store.paths(""))))
}

/// What follows `<repo>/` at the front of `path`, if anything does.
fn unprefixed<'a>(repo: &str, path: &'a str) -> Option<&'a str> {
    path.strip_prefix(repo)?
        .strip_prefix('/')
        .filter(|rest| !rest.is_empty())
}

/// `path` named as not found in `repo`, with the closest of the paths it
/// holds, `held` ([`nearest`]).
pub(crate) fn missing(repo: &str, path: &str, held: &[String]) -> String {
    let near = nearest(path, held);
    match near.is_empty() {
        true => format!("{path} in repository `{repo}`"),
        false => format!(
            "{path} in repository `{repo}`; the closest it holds: {}",
            near.iter()
                .map(|p| format!("`{p}`"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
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

    /// **The repository's own name in front is taken off**, and only a whole
    /// first component that is it.
    #[test]
    fn the_repositorys_name_in_front_is_taken_off() {
        assert_eq!(
            unprefixed("candle", "candle/zend/src/main.rs"),
            Some("zend/src/main.rs")
        );
        assert_eq!(unprefixed("candle", "candle-conversation/src/lib.rs"), None);
        assert_eq!(unprefixed("candle", "candle/"), None);
        assert_eq!(unprefixed("candle", "zend/src/main.rs"), None);
    }
}
