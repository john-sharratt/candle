//! The files that go in with a service's binary (`docs/battlecities_app.md`
//! §3.2): what it hands out or reads at its start and is built apart from it,
//! such as the game's client and its packed folders.
//!
//! **A set is of one commit, and is named by it.** Under
//! [`CompanionsCfg::sets`] each folder is a commit's: `<sets>/<commit>/…`. A
//! trial takes the set of the commit its binary says it was built from
//! (`--build-info`) and no other, so a client of another commit never goes in
//! beside a server it does not fit.
//!
//! **Only what changed goes in.** A staged file whose bytes are those already
//! installed is left out, and so is one the set does not hold, unless the
//! config calls it required: then the trial is refused before anything is
//! stopped.
//!
//! How they go in and come back with the binary is `swap`'s; how a set is
//! brought here from the machine that built it is `set`'s.

use std::fs::{self, File};
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

use serde::Deserialize;

/// The fewest digits a set's folder may name its commit by.
const SHORTEST: usize = 7;

/// A service's companions, in keep's config.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompanionsCfg {
    /// The folder of the sets, one folder a commit.
    pub sets: PathBuf,
    pub files: Vec<CompanionCfg>,
}

/// One companion: a file, or a folder whose files each go in under their own
/// names.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompanionCfg {
    /// In the set.
    pub from: PathBuf,
    /// Where it is installed: a file for a file, a folder for a folder.
    pub to: PathBuf,
    /// Whether a trial without it is refused.
    #[serde(default)]
    pub required: bool,
}

/// A staged file and the path it goes in at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Companion {
    pub staged: PathBuf,
    pub installed: PathBuf,
}

/// Whether `folder`, a set's name, and `hash`, a build's, name one commit:
/// either may be cut shorter than the other.
fn names_commit(folder: &str, hash: &str) -> bool {
    folder.len().min(hash.len()) >= SHORTEST
        && folder.bytes().all(|b| b.is_ascii_hexdigit())
        && (folder.starts_with(hash) || hash.starts_with(folder))
}

/// The set of commit `hash` under `sets`, if one is staged.
pub fn set_of(sets: &Path, hash: &str) -> Result<Option<PathBuf>, String> {
    let entries = match fs::read_dir(sets) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", sets.display())),
    };
    let mut found: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok())
        .filter(|entry| names_commit(&entry.file_name().to_string_lossy(), hash))
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    match found.len() {
        0 | 1 => Ok(found.pop()),
        n => Err(format!(
            "{} holds {n} sets of commit {hash}: leave one",
            sets.display()
        )),
    }
}

/// The files that go in with a binary built from commit `hash`, or why it may
/// not go in: a required companion is not staged for that commit.
pub fn planned(cfg: &CompanionsCfg, hash: &str) -> Result<Vec<Companion>, String> {
    let set = set_of(&cfg.sets, hash)?;
    let mut out = Vec::new();
    for file in &cfg.files {
        let staged = set.as_ref().map(|set| set.join(&file.from));
        let gone_in = match &staged {
            Some(staged) => held(staged, &file.to)
                .map_err(|e| format!("the companion {}: {e}", staged.display()))?,
            None => Vec::new(),
        };
        if gone_in.is_empty() && file.required {
            return Err(format!(
                "{} of commit {hash} is not staged: {} holds no set of that commit with it, and \
                 one of another commit does not go in",
                file.from.display(),
                cfg.sets.display()
            ));
        }
        out.extend(gone_in);
    }
    Ok(out)
}

/// What is staged at `staged`, to go in at `to`: the file itself, or each file
/// of the folder. Nothing when nothing is there.
fn held(staged: &Path, to: &Path) -> io::Result<Vec<Companion>> {
    if staged.is_file() {
        return Ok(vec![Companion {
            staged: staged.to_path_buf(),
            installed: to.to_path_buf(),
        }]);
    }
    if !staged.is_dir() {
        return Ok(Vec::new());
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(staged)? {
        let entry = entry?;
        if entry.path().is_file() {
            files.push(Companion {
                staged: entry.path(),
                installed: to.join(entry.file_name()),
            });
        }
    }
    files.sort_by(|a, b| a.installed.cmp(&b.installed));
    Ok(files)
}

/// `companions` without those already installed byte for byte.
pub fn changed(companions: Vec<Companion>) -> io::Result<Vec<Companion>> {
    let mut out = Vec::new();
    for companion in companions {
        if !same_bytes(&companion.staged, &companion.installed)? {
            out.push(companion);
        }
    }
    Ok(out)
}

/// Whether the files at `a` and `b` hold the same bytes; no file at `b` is not
/// the same.
fn same_bytes(a: &Path, b: &Path) -> io::Result<bool> {
    let there = match File::open(b) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    let here = File::open(a)?;
    let size = here.metadata()?.len();
    if size != there.metadata()?.len() {
        return Ok(false);
    }
    const PIECE: usize = 1 << 20;
    let (mut here, mut there) = (BufReader::new(here), BufReader::new(there));
    let (mut x, mut y) = (vec![0u8; PIECE], vec![0u8; PIECE]);
    let mut left = size;
    while left > 0 {
        let n = left.min(PIECE as u64) as usize;
        here.read_exact(&mut x[..n])?;
        there.read_exact(&mut y[..n])?;
        if x[..n] != y[..n] {
            return Ok(false);
        }
        left -= n as u64;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::scratch::scratch;

    const COMMIT: &str = "22e9ecf8d1f0c4b7e9a3552f6c1d8e0b9a7f6e5d";

    fn cfg(dir: &Path) -> CompanionsCfg {
        CompanionsCfg {
            sets: dir.join("sets"),
            files: vec![
                CompanionCfg {
                    from: "client.exe".into(),
                    to: dir.join("stable/client.exe"),
                    required: true,
                },
                CompanionCfg {
                    from: "packed".into(),
                    to: dir.join("live/packed"),
                    required: false,
                },
            ],
        }
    }

    fn write(path: PathBuf, bytes: &[u8]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    /// **The set of the binary's own commit goes in**, a folder's files each
    /// under its name, whichever of the two names is the longer.
    #[test]
    fn the_set_of_the_binarys_commit_goes_in() {
        let dir = scratch("companions");
        let cfg = cfg(&dir);
        let set = dir.join("sets").join(COMMIT);
        write(set.join("client.exe"), b"client");
        write(set.join("packed/b.folder"), b"b");
        write(set.join("packed/a.folder"), b"a");
        let planned = planned(&cfg, "22e9ecf8d").unwrap();
        let names: Vec<(PathBuf, PathBuf)> = planned
            .into_iter()
            .map(|c| (c.staged, c.installed))
            .collect();
        assert_eq!(
            names,
            [
                (set.join("client.exe"), dir.join("stable/client.exe")),
                (set.join("packed/a.folder"), dir.join("live/packed/a.folder")),
                (set.join("packed/b.folder"), dir.join("live/packed/b.folder")),
            ]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// **A client of another commit is refused**, and so is none at all.
    #[test]
    fn a_set_of_another_commit_is_refused() {
        let dir = scratch("companions");
        let mut cfg = cfg(&dir);
        assert!(planned(&cfg, "22e9ecf8d").is_err(), "no sets at all");
        write(dir.join("sets/4be2fbd5e/client.exe"), b"client");
        let why = planned(&cfg, "22e9ecf8d").unwrap_err();
        assert!(
            why.starts_with("client.exe of commit 22e9ecf8d is not staged: "),
            "{why}"
        );
        // One that is not required leaves the binary to go in alone.
        cfg.files[0].required = false;
        assert_eq!(planned(&cfg, "22e9ecf8d"), Ok(Vec::new()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_commit_is_named_by_seven_digits_at_the_least() {
        assert!(names_commit(COMMIT, "22e9ecf8d"));
        assert!(names_commit("22e9ecf", "22e9ecf8d"));
        assert!(!names_commit("22e9ec", "22e9ecf8d"));
        assert!(!names_commit("22e9ecf8d-new", "22e9ecf8d"));
        assert!(!names_commit("4be2fbd5e", "22e9ecf8d"));
        assert!(!names_commit(COMMIT, ""));
    }

    #[test]
    fn two_sets_of_one_commit_are_refused() {
        let dir = scratch("companions");
        let cfg = cfg(&dir);
        write(dir.join("sets/22e9ecf8d/client.exe"), b"1");
        write(dir.join("sets/22e9ecf8d1/client.exe"), b"2");
        assert!(planned(&cfg, "22e9ecf8d").unwrap_err().contains("2 sets"));
        let _ = fs::remove_dir_all(&dir);
    }

    /// **Only what changed goes in**: a file with the installed one's bytes is
    /// left out, one of the same length and other bytes is not.
    #[test]
    fn a_file_already_installed_is_left_out() {
        let dir = scratch("companions");
        let pair = |name: &str, staged: &[u8], installed: Option<&[u8]>| {
            let c = Companion {
                staged: dir.join("set").join(name),
                installed: dir.join("live").join(name),
            };
            write(c.staged.clone(), staged);
            if let Some(bytes) = installed {
                write(c.installed.clone(), bytes);
            }
            c
        };
        let same = pair("same", b"abc", Some(b"abc"));
        let other = pair("other", b"abc", Some(b"abd"));
        let longer = pair("longer", b"abcd", Some(b"abc"));
        let new = pair("new", b"abc", None);
        let went = changed(vec![same, other.clone(), longer.clone(), new.clone()]).unwrap();
        assert_eq!(went, [other, longer, new]);
        let _ = fs::remove_dir_all(&dir);
    }
}
