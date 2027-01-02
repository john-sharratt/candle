//! `set.json`, in a whole set: every file the sender declared, those left out
//! of the set because they were installed already among them. It is written
//! before the set takes its name, so a set that has one is whole.
//!
//! **A file left out is part of the set all the same.** Another set may go in
//! between this one's arrival and its trial, so a trial checks that what was
//! left out is still installed with the declared bytes.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::digest::{digest_whole, Stamp};
use super::SetFile;
use crate::companions::{set_of, CompanionsCfg};

/// The manifest's name, in the set.
pub const MANIFEST: &str = "set.json";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub commit: String,
    /// By path.
    pub files: Vec<SetFile>,
    /// The files left out of the set, by their paths in it.
    #[serde(default)]
    pub left_out: BTreeMap<String, LeftOut>,
}

/// A file that was installed with the declared bytes when the set was made.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeftOut {
    pub installed: PathBuf,
    /// What it was then: with the same stamp it is not read again.
    pub stamp: Stamp,
}

/// The JSON at `path`; `None` when nothing is there.
pub fn read(path: &Path) -> io::Result<Option<Manifest>> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Written beside itself and moved into place, so it is never read half
/// written.
pub fn write(path: &Path, manifest: &Manifest) -> io::Result<()> {
    let next = path.with_extension("next");
    fs::write(&next, serde_json::to_vec_pretty(manifest)?)?;
    fs::File::options().write(true).open(&next)?.sync_all()?;
    fs::rename(&next, path)
}

/// Whether the set of commit `hash` is here with its manifest.
pub fn is_whole(cfg: &CompanionsCfg, hash: &str) -> bool {
    matches!(set_of(&cfg.sets, hash), Ok(Some(set)) if set.join(MANIFEST).is_file())
}

/// Why the set of commit `hash` may not go in as it stands, though it is here:
/// a file it was made without is not installed with the declared bytes any
/// more. A set with no manifest, laid by hand, says nothing of the files it
/// does not hold.
pub fn still_fits(cfg: &CompanionsCfg, hash: &str) -> Result<(), String> {
    let Some(set) = set_of(&cfg.sets, hash)? else {
        return Ok(());
    };
    let at = set.join(MANIFEST);
    let Some(manifest) = read(&at).map_err(|e| format!("{}: {e}", at.display()))? else {
        return Ok(());
    };
    for file in &manifest.files {
        let Some(left) = manifest.left_out.get(&file.path) else {
            continue;
        };
        if set.join(&file.path).is_file() {
            continue;
        }
        let same = same(file, left)
            .map_err(|e| format!("the companion {}: {e}", left.installed.display()))?;
        if !same {
            return Err(format!(
                "{} of commit {hash} is not staged: it was left out of the set because {} had \
                 its bytes, and has others now; send the set again, and it is brought",
                file.path,
                left.installed.display()
            ));
        }
    }
    Ok(())
}

/// Whether what was left out is installed as it was declared.
fn same(file: &SetFile, left: &LeftOut) -> io::Result<bool> {
    let Some(stamp) = Stamp::of(&left.installed)? else {
        return Ok(false);
    };
    if stamp == left.stamp {
        return Ok(true);
    }
    if stamp.size != file.size {
        return Ok(false);
    }
    Ok(digest_whole(&left.installed, stamp)? == file.sha256)
}
