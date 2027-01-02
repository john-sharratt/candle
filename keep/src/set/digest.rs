//! SHA-256 of files of hundreds of megabytes, asked for by requests that may
//! not take long. What was read is remembered by the file's path, size and time
//! of change, so a request that runs out of time is asked again and goes on
//! from there.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant, UNIX_EPOCH};

use cluster::upgrade::sum::{file_sha256, hex};
use serde::{Deserialize, Serialize};

/// How long a request reads files before it answers that it is not done.
pub const READ_FOR: Duration = Duration::from_secs(20);

/// What tells a file changed without reading it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stamp {
    pub size: u64,
    /// Nanoseconds since the Unix epoch.
    pub changed_ns: u64,
}

impl Stamp {
    /// The stamp of the file at `path`; `None` when no file is there.
    pub fn of(path: &Path) -> io::Result<Option<Stamp>> {
        let meta = match fs::metadata(path) {
            Ok(meta) => meta,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        if !meta.is_file() {
            return Ok(None);
        }
        let changed = meta.modified()?.duration_since(UNIX_EPOCH);
        Ok(Some(Stamp {
            size: meta.len(),
            changed_ns: changed.map_or(0, |d| d.as_nanos() as u64),
        }))
    }
}

static READ: LazyLock<Mutex<HashMap<PathBuf, (Stamp, String)>>> = LazyLock::new(Mutex::default);

fn read() -> MutexGuard<'static, HashMap<PathBuf, (Stamp, String)>> {
    READ.lock().unwrap_or_else(|e| e.into_inner())
}

/// The SHA-256 of the file at `path`, stamped `stamp`, in hex. `None` when it
/// is not known and `until` has passed.
pub fn digest(path: &Path, stamp: Stamp, until: Instant) -> io::Result<Option<String>> {
    match known(path, stamp) {
        Some(sum) => Ok(Some(sum)),
        None if Instant::now() >= until => Ok(None),
        None => digest_whole(path, stamp).map(Some),
    }
}

/// [`digest`], however long it takes.
pub fn digest_whole(path: &Path, stamp: Stamp) -> io::Result<String> {
    if let Some(sum) = known(path, stamp) {
        return Ok(sum);
    }
    let sum = hex(&file_sha256(path)?);
    read().insert(path.to_path_buf(), (stamp, sum.clone()));
    Ok(sum)
}

fn known(path: &Path, stamp: Stamp) -> Option<String> {
    let read = read();
    let (at, sum) = read.get(path)?;
    (*at == stamp).then(|| sum.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::scratch::scratch;

    /// The published digest of `abc`.
    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    /// **A file is read once until it changes**, and not at all past the time.
    #[test]
    fn a_file_is_read_within_the_time_and_remembered() {
        let dir = scratch("digest");
        let path = dir.join("a");
        assert_eq!(Stamp::of(&path).unwrap(), None);
        fs::write(&path, b"abc").unwrap();
        let stamp = Stamp::of(&path).unwrap().unwrap();
        let past = Instant::now();
        assert_eq!(digest(&path, stamp, past).unwrap(), None);
        let later = past + Duration::from_secs(60);
        assert_eq!(digest(&path, stamp, later).unwrap().as_deref(), Some(ABC));
        assert_eq!(digest(&path, stamp, past).unwrap().as_deref(), Some(ABC));
        fs::write(&path, b"abcd").unwrap();
        let stamp = Stamp::of(&path).unwrap().unwrap();
        assert_eq!(digest(&path, stamp, past).unwrap(), None, "it changed");
        let _ = fs::remove_dir_all(&dir);
    }
}
