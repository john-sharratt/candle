//! Each client's shell, kept between its requests so it behaves as one
//! machine: the directory it is in, the files it wrote, the files it removed,
//! what it ran, and every file it read once — so a secret read twice reads the
//! same. Bounded: [`MOST_FILES`] files of [`MOST_FILE`] bytes and
//! [`MOST_HISTORY`] commands a shell, [`MOST_SHELLS`] shells, each forgotten
//! after [`QUIET`].

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::guard::bans::Key;

/// The most shells kept; past it the quietest goes.
pub const MOST_SHELLS: usize = 1_000;
/// A shell unused this long is forgotten.
pub const QUIET: Duration = Duration::from_secs(3_600);
/// The most files a shell holds of its own.
pub const MOST_FILES: usize = 64;
/// The most bytes of one of them.
pub const MOST_FILE: usize = 4_096;
/// The most commands its history keeps.
pub const MOST_HISTORY: usize = 100;

/// Where a shell starts: the planted shell's own directory.
pub const HOME: &str = "/var/www/orchard/public/images";

/// One client's shell.
#[derive(Debug, Clone)]
pub struct Shell {
    pub cwd: String,
    /// Files written, or read once and so fixed, by absolute path.
    pub files: HashMap<String, String>,
    /// Directories made.
    pub dirs: HashSet<String>,
    /// Paths removed.
    pub gone: HashSet<String>,
    pub history: Vec<String>,
    last: Instant,
}

impl Shell {
    pub fn new(now: Instant) -> Shell {
        Shell {
            cwd: HOME.to_string(),
            files: HashMap::new(),
            dirs: HashSet::new(),
            gone: HashSet::new(),
            history: Vec::new(),
            last: now,
        }
    }

    /// Keep `content` at `path`, within the bounds; whether it was kept.
    pub fn keep(&mut self, path: &str, mut content: String) -> bool {
        if !self.files.contains_key(path) && self.files.len() >= MOST_FILES {
            return false;
        }
        if content.len() > MOST_FILE {
            let mut end = MOST_FILE;
            while !content.is_char_boundary(end) {
                end -= 1;
            }
            content.truncate(end);
        }
        self.gone.remove(path);
        self.files.insert(path.to_string(), content);
        true
    }

    /// Note that `command` was run.
    pub fn ran(&mut self, command: &str) {
        if self.history.len() >= MOST_HISTORY {
            self.history.remove(0);
        }
        self.history.push(command.to_string());
    }
}

#[derive(Default)]
pub struct Shells {
    open: Mutex<HashMap<Key, Shell>>,
}

impl Shells {
    fn lock(&self) -> MutexGuard<'_, HashMap<Key, Shell>> {
        self.open.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `f` on `key`'s shell at `now`, opening one when it has none.
    pub fn with<R>(&self, key: Key, now: Instant, f: impl FnOnce(&mut Shell) -> R) -> R {
        let mut open = self.lock();
        open.retain(|_, s| now.duration_since(s.last) < QUIET);
        if !open.contains_key(&key) && open.len() >= MOST_SHELLS {
            if let Some(k) = open.iter().min_by_key(|(_, s)| s.last).map(|(k, _)| *k) {
                open.remove(&k);
            }
        }
        let shell = open.entry(key).or_insert_with(|| Shell::new(now));
        shell.last = now;
        f(shell)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A shell is kept between requests, and forgotten when quiet.**
    #[test]
    fn a_shell_is_kept_between_requests() {
        let s = Shells::default();
        let t = Instant::now();
        s.with(Key::V4(1), t, |sh| sh.cwd = "/tmp".into());
        assert_eq!(s.with(Key::V4(1), t, |sh| sh.cwd.clone()), "/tmp");
        assert_eq!(
            s.with(Key::V4(1), t + QUIET, |sh| sh.cwd.clone()),
            HOME,
            "forgotten"
        );
    }

    /// **What a shell holds is bounded**: files, their size, its history.
    #[test]
    fn what_a_shell_holds_is_bounded() {
        let mut sh = Shell::new(Instant::now());
        for i in 0..MOST_FILES {
            assert!(sh.keep(&format!("/tmp/{i}"), "x".into()));
        }
        assert!(!sh.keep("/tmp/more", "x".into()));
        assert!(sh.keep("/tmp/0", "é".repeat(MOST_FILE)));
        assert!(sh.files["/tmp/0"].len() <= MOST_FILE);
        for i in 0..MOST_HISTORY + 5 {
            sh.ran(&format!("c{i}"));
        }
        assert_eq!(sh.history.len(), MOST_HISTORY);
        assert_eq!(sh.history[0], "c5");
    }
}
