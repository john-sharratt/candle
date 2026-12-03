//! One routine at a time on rekordbox's hands (`docs/zenj_scenarios.md`,
//! 60): the browse keys and the screen move one cursor and one pointer, so a
//! second routine driving them at once — the night's load, a `zenj browse`
//! run, a `zenj_screen` act — would steer the first one's presses into its
//! own. Every routine holds the lock while it works.
//!
//! The lock is an exclusive lock on a file in zenj's state folder, so it is
//! one for every process on the machine and for every routine within one,
//! and it goes with the process that held it: a routine that crashes leaves
//! nothing to clear. Who holds it is written beside it, so a routine turned
//! away says what it waited on.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

/// The file locked.
const LOCK: &str = "hands.lock";
/// The file naming who holds it.
const WHO: &str = "hands.who";
/// How long a routine waits for another to let the hands go: a load's
/// length, well short of a survey's.
pub const WAIT: Duration = Duration::from_secs(30);
/// How often a routine waiting for the lock tries it again.
const POLL: Duration = Duration::from_millis(50);

/// rekordbox's hands, held until dropped.
#[derive(Debug)]
pub struct Held {
    _file: File,
}

/// The hands, taken for `who` in the state folder `dir`: waited for up to
/// `wait` while another routine holds them, then refused naming it.
pub fn take(dir: &Path, who: &str, wait: Duration) -> Result<Held, String> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(LOCK);
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let start = Instant::now();
    loop {
        match file.try_lock() {
            Ok(()) => {
                // Who holds them is told, not relied on: a failed write
                // leaves the lock held all the same.
                let _ = fs::write(who_path(dir), who);
                return Ok(Held { _file: file });
            }
            Err(TryLockError::WouldBlock) if start.elapsed() < wait => thread::sleep(POLL),
            Err(TryLockError::WouldBlock) => {
                return Err(format!(
                    "rekordbox's hands are busy with {}",
                    holder(dir).unwrap_or_else(|| "another routine".into())
                ))
            }
            Err(TryLockError::Error(e)) => return Err(format!("{}: {e}", path.display())),
        }
    }
}

/// Who holds the hands, as the holder wrote it.
fn holder(dir: &Path) -> Option<String> {
    fs::read_to_string(who_path(dir))
        .ok()
        .filter(|w| !w.is_empty())
}

fn who_path(dir: &Path) -> PathBuf {
    dir.join(WHO)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_routine_waits_then_is_refused_naming_the_first() {
        let dir = tempfile::tempdir().unwrap();
        let first = take(dir.path(), "zenj browse", Duration::ZERO).unwrap();
        assert_eq!(
            take(dir.path(), "the night's load", Duration::from_millis(120)).unwrap_err(),
            "rekordbox's hands are busy with zenj browse"
        );
        drop(first);
        take(dir.path(), "the night's load", Duration::ZERO).unwrap();
        assert_eq!(holder(dir.path()).as_deref(), Some("the night's load"));
    }

    #[test]
    fn hands_let_go_are_taken_by_one_waiting() {
        let dir = tempfile::tempdir().unwrap();
        let first = take(dir.path(), "zenj_screen", Duration::ZERO).unwrap();
        let path = dir.path().to_path_buf();
        let waiting = thread::spawn(move || take(&path, "zenj browse", Duration::from_secs(5)));
        thread::sleep(Duration::from_millis(150));
        drop(first);
        waiting.join().unwrap().unwrap();
    }
}
