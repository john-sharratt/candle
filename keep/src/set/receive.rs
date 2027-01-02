//! The answer to a declared set: what is lacking, or, with nothing lacking,
//! the set put in its place.
//!
//! What has arrived lies in `<sets>/<commit>.part`, a name no trial takes for
//! a commit's: each file under `pieces/` by its SHA-256, so the bytes of
//! another build of the same file are never gone on from, and the declaration
//! they are for in `declared.json`. Once every file is there and its bytes are
//! the declared ones, the set is assembled in `<commit>.part/set` and renamed
//! to `<sets>/<commit>`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use cluster::disk::volume_of;

use super::digest::{digest, Stamp};
use super::manifest::{self, LeftOut, Manifest, MANIFEST};
use super::names::{placed, Placed};
use super::{Declared, Lacking, Refusal, SetFile, Told};
use crate::companions::{set_of, CompanionsCfg};
use crate::place::retrying;

/// What a volume must have left once a set is on it: the services' own data
/// may be there.
const LEFT_FREE: u64 = 5 << 30;

/// One declaration at a time is compared and put in place.
static ONE: Mutex<()> = Mutex::new(());

/// Where what has arrived of the set of `commit` lies.
pub fn part_of(sets: &Path, commit: &str) -> PathBuf {
    sets.join(format!("{commit}.part"))
}

/// Where the bytes of the file whose SHA-256 is `sha256` arrive.
pub fn piece_of(part: &Path, sha256: &str) -> PathBuf {
    part.join("pieces").join(sha256)
}

/// The declaration the pieces in `part` are for.
pub fn declared_in(part: &Path) -> PathBuf {
    part.join("declared.json")
}

/// Where a declared file stands.
enum Stand {
    /// In the set that is in place, with the declared bytes.
    InSet,
    /// Installed with the declared bytes, and not required in the set.
    LeftOut(LeftOut),
    /// Its whole piece is here, with the declared bytes.
    Arrived,
    /// To be sent, from this byte on.
    Lacking(u64),
    /// It arrived with other bytes than declared, and is to be sent anew.
    Wrong,
}

impl Stand {
    /// The byte a file to be sent is to be sent from.
    fn lacking(&self) -> Option<u64> {
        match self {
            Stand::Lacking(held) => Some(*held),
            Stand::Wrong => Some(0),
            Stand::InSet | Stand::LeftOut(_) | Stand::Arrived => None,
        }
    }
}

fn broken(what: &Path, e: &io::Error) -> Refusal {
    Refusal::new(500, format!("{}: {e}", what.display()))
}

/// The answer to `declared` for the service whose companions are `cfg`,
/// reading files until `until`.
pub fn declare(
    cfg: &CompanionsCfg,
    declared: &Declared,
    until: Instant,
) -> Result<Told, Refusal> {
    let files = placed(cfg, declared)?;
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let set = set_of(&cfg.sets, &declared.commit).map_err(|why| Refusal::new(409, why))?;
    let before = match &set {
        Some(set) => agrees(set, &files)?,
        None => None,
    };
    let part = part_of(&cfg.sets, &declared.commit);
    let mut stands = Vec::new();
    for (at, file) in files.iter().enumerate() {
        match stand_of(file, set.as_deref(), &part, until)? {
            Some(stand) => stands.push(stand),
            None => {
                return Ok(Told::Reading {
                    read: at,
                    of: files.len(),
                })
            }
        }
    }
    let lacking = lacking(&files, &stands);
    let dropped: Vec<&SetFile> = files
        .iter()
        .zip(&stands)
        .filter(|(_, stand)| matches!(stand, Stand::Wrong))
        .map(|(f, _)| &f.file)
        .collect();
    let lacks = |files| Told::Lacks {
        files,
        dropped: dropped.iter().map(|f| f.path.clone()).collect(),
    };
    if let (Some(set), None, Some(first)) = (&set, &before, lacking.first()) {
        return Err(Refusal::new(
            409,
            format!(
                "{} is there already, laid by hand, and has no {} of these bytes",
                set.display(),
                first.path
            ),
        ));
    }
    if declared.plan {
        return Ok(lacks(lacking));
    }
    for file in &dropped {
        let piece = piece_of(&part, &file.sha256);
        if piece.exists() {
            retrying(|| fs::remove_file(&piece)).map_err(|e| broken(&piece, &e))?;
        }
    }
    let whole = Manifest {
        commit: declared.commit.clone(),
        files: files.iter().map(|f| f.file.clone()).collect(),
        left_out: left_out(&files, &stands),
    };
    if !lacking.is_empty() {
        expect(cfg, &part, &whole, &lacking)?;
        return Ok(lacks(lacking));
    }
    match &set {
        Some(set) => complete(set, &part, &files, &stands, &whole),
        None => put_in_place(&cfg.sets, &part, &files, &stands, &whole),
    }
    .map_err(|e| broken(&part, &e))?;
    Ok(Told::Whole { waited: None })
}

/// Whether `set`, in place already, may be the one declared: its manifest, if
/// it has one, names the same files with the same bytes, and it holds no file
/// that was not declared. Answers the manifest.
fn agrees(set: &Path, files: &[Placed]) -> Result<Option<Manifest>, Refusal> {
    let refuse = |why: String| {
        Err(Refusal::new(
            409,
            format!(
                "{} is there already and is another set: {why}",
                set.display()
            ),
        ))
    };
    let at = set.join(MANIFEST);
    let before = manifest::read(&at).map_err(|e| broken(&at, &e))?;
    if let Some(before) = &before {
        let declared = files.iter().map(|f| &f.file);
        if !before.files.iter().eq(declared) {
            return refuse("it was declared with other files or other bytes".into());
        }
    }
    let named: BTreeSet<String> = files
        .iter()
        .map(|f| f.file.path.to_ascii_lowercase())
        .collect();
    for path in held_in(set).map_err(|e| broken(set, &e))? {
        if path != MANIFEST && !named.contains(&path.to_ascii_lowercase()) {
            return refuse(format!("it holds {path}, which is not declared"));
        }
    }
    Ok(before)
}

/// The files in `folder` and in the folders in it, by their paths from it.
fn held_in(folder: &Path) -> io::Result<Vec<String>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.path().is_dir() {
            let inner = held_in(&entry.path())?;
            out.extend(inner.into_iter().map(|path| format!("{name}/{path}")));
        } else {
            out.push(name);
        }
    }
    Ok(out)
}

/// Where `file` stands; `None` when the time to read files has passed.
fn stand_of(
    file: &Placed,
    set: Option<&Path>,
    part: &Path,
    until: Instant,
)-> Result<Option<Stand>, Refusal> {
    let SetFile { path, size, sha256 } = &file.file;
    // Whether the file at `at` has the declared bytes, and its stamp; `None`
    // within when the time has passed.
    let compare = |at: &Path| -> Result<Option<(bool, Option<Stamp>)>, Refusal> {
        let stamp = Stamp::of(at).map_err(|e| broken(at, &e))?;
        let Some(there) = stamp.filter(|s| s.size == *size) else {
            return Ok(Some((false, stamp)));
        };
        let sum = digest(at, there, until).map_err(|e| broken(at, &e))?;
        Ok(sum.map(|sum| (sum == *sha256, stamp)))
    };
    if let Some(set) = set {
        match compare(&set.join(path))? {
            None => return Ok(None),
            Some((true, _)) => return Ok(Some(Stand::InSet)),
            Some((false, Some(_))) => {
                return Err(Refusal::new(
                    409,
                    format!(
                        "{} is there already, and its {path} has other bytes",
                        set.display()
                    ),
                ))
            }
            Some((false, None)) => {}
        }
    }
    if !file.required {
        match compare(&file.installed)? {
            None => return Ok(None),
            Some((true, Some(stamp))) => {
                return Ok(Some(Stand::LeftOut(LeftOut {
                    installed: file.installed.clone(),
                    stamp,
                })))
            }
            Some(_) => {}
        }
    }
    let piece = piece_of(part, sha256);
    Ok(Some(match compare(&piece)? {
        None => return Ok(None),
        Some((true, _)) => Stand::Arrived,
        Some((false, None)) => Stand::Lacking(0),
        Some((false, Some(stamp))) if stamp.size < *size => Stand::Lacking(stamp.size),
        Some((false, Some(_))) => Stand::Wrong,
    }))
}

/// The files to be sent, each run of bytes once.
fn lacking(files: &[Placed], stands: &[Stand]) -> Vec<Lacking> {
    let mut seen = BTreeSet::new();
    files
        .iter()
        .zip(stands)
        .filter_map(|(f, stand)| Some((&f.file, stand.lacking()?)))
        .filter(|(file, _)| seen.insert(&file.sha256))
        .map(|(file, held)| Lacking {
            path: file.path.clone(),
            size: file.size,
            sha256: file.sha256.clone(),
            held,
        })
        .collect()
}

fn left_out(files: &[Placed], stands: &[Stand]) -> BTreeMap<String, LeftOut> {
    files
        .iter()
        .zip(stands)
        .filter_map(|(f, stand)| match stand {
            Stand::LeftOut(left) => Some((f.file.path.clone(), left.clone())),
            _ => None,
        })
        .collect()
}

/// Whether a volume with `free` bytes takes `coming` and keeps what it must.
fn has_room(free: u64, coming: u64) -> bool {
    free >= coming.saturating_add(LEFT_FREE)
}

/// Make `part` ready for the bytes of `lacking`: the volume has the room, the
/// declaration is written, and a piece of no declared file is let go.
fn expect(
    cfg: &CompanionsCfg,
    part: &Path,
    declared: &Manifest,
    lacking: &[Lacking],
) -> Result<(), Refusal> {
    let pieces = part.join("pieces");
    fs::create_dir_all(&pieces).map_err(|e| broken(&pieces, &e))?;
    let coming: u64 = lacking
        .iter()
        .fold(0, |sum, f| sum.saturating_add(f.size.saturating_sub(f.held)));
    if let Some((free, _)) = volume_of(&cfg.sets) {
        if !has_room(free, coming) {
            return Err(Refusal::new(
                507,
                format!(
                    "{} MB are to come and the volume of {} has {} MB free, of which {} MB stay \
                     free",
                    coming >> 20,
                    cfg.sets.display(),
                    free >> 20,
                    LEFT_FREE >> 20
                ),
            ));
        }
    }
    let at = declared_in(part);
    manifest::write(&at, declared).map_err(|e| broken(&at, &e))?;
    let wanted: BTreeSet<&str> = declared.files.iter().map(|f| f.sha256.as_str()).collect();
    for entry in fs::read_dir(&pieces).map_err(|e| broken(&pieces, &e))? {
        let entry = entry.map_err(|e| broken(&pieces, &e))?;
        if !wanted.contains(entry.file_name().to_string_lossy().as_ref()) {
            retrying(|| fs::remove_file(entry.path())).map_err(|e| broken(&entry.path(), &e))?;
        }
    }
    Ok(())
}

/// Move the arrived files of `files` from `part` to their paths in `into`.
fn lay(into: &Path, part: &Path, files: &[Placed], stands: &[Stand]) -> io::Result<()> {
    let arrived: Vec<&SetFile> = files
        .iter()
        .zip(stands)
        .filter(|(_, stand)| matches!(stand, Stand::Arrived))
        .map(|(f, _)| &f.file)
        .collect();
    for (i, file) in arrived.iter().enumerate() {
        let (piece, to) = (piece_of(part, &file.sha256), into.join(&file.path));
        if let Some(folder) = to.parent() {
            fs::create_dir_all(folder)?;
        }
        // Two files of the same bytes arrived as one piece.
        if arrived[i + 1..].iter().any(|f| f.sha256 == file.sha256) {
            let next = part.join("copy");
            fs::copy(&piece, &next)?;
            sync(&next)?;
            retrying(|| fs::rename(&next, &to))?;
        } else {
            sync(&piece)?;
            retrying(|| fs::rename(&piece, &to))?;
        }
    }
    Ok(())
}

/// The file's bytes are on the disk, not only in memory.
fn sync(path: &Path) -> io::Result<()> {
    File::options().write(true).open(path)?.sync_all()
}

/// Assemble the set in `part` and give it its commit's name.
fn put_in_place(
    sets: &Path,
    part: &Path,
    files: &[Placed],
    stands: &[Stand],
    whole: &Manifest,
) -> io::Result<()> {
    let set = part.join("set");
    if set.exists() {
        retrying(|| fs::remove_dir_all(&set))?;
    }
    fs::create_dir_all(&set)?;
    lay(&set, part, files, stands)?;
    manifest::write(&set.join(MANIFEST), whole)?;
    retrying(|| fs::rename(&set, sets.join(&whole.commit)))?;
    retrying(|| fs::remove_dir_all(part))
}

/// Bring to `set`, in place already, the files it was made without and that
/// have arrived since, and then its manifest. Until the last of them is in, a
/// trial refuses it (`manifest::still_fits`).
fn complete(
    set: &Path,
    part: &Path,
    files: &[Placed],
    stands: &[Stand],
    whole: &Manifest,
) -> io::Result<()> {
    lay(set, part, files, stands)?;
    manifest::write(&set.join(MANIFEST), whole)?;
    if part.exists() {
        retrying(|| fs::remove_dir_all(part))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A set never fills the volume, whatever size is declared.
    #[test]
    fn a_volume_keeps_its_room() {
        assert!(has_room(LEFT_FREE + 10, 10));
        assert!(!has_room(LEFT_FREE + 10, 11));
        assert!(!has_room(u64::MAX - 1, u64::MAX));
    }
}
