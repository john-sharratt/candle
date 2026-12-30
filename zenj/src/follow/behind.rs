//! What a follower's machine shows while the scenes are not up
//! (`docs/zenj.md` §8.1): another program, kept running underneath for as long
//! as the follower runs, and the hours of the night the scenes are over it. On
//! the party's television it is Battle Cities, spectating.
//!
//! The scenes only ever cover it: nothing is said to the program, which is
//! there at once when they close. It is looked for by its name, not held as a
//! child: one that brings itself up to date ends and begins its successor, and
//! one an earlier follower began is still there for this one.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use chrono::NaiveTime;
use serde::Deserialize;

use crate::rekordbox::process::running;

/// How often it is looked whether the program runs.
const LOOK: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Deserialize)]
pub struct Behind {
    /// The program, run in its own folder.
    pub exe: PathBuf,
    #[serde(default)]
    pub args: Vec<String>,
    /// When the scenes are over it, by the night's clock.
    pub scenes: Hours,
}

/// From a time of the day until another, through midnight where the second is
/// the earlier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct Hours {
    pub from: NaiveTime,
    pub until: NaiveTime,
}

impl Hours {
    pub fn hold(&self, at: NaiveTime) -> bool {
        match self.from <= self.until {
            true => (self.from..self.until).contains(&at),
            false => at >= self.from || at < self.until,
        }
    }
}

impl Behind {
    /// Keep the program running, on a thread of its own, for as long as this
    /// process runs.
    pub fn keep(self) {
        let name = self.exe.file_name().unwrap_or_default();
        let name = name.to_string_lossy().into_owned();
        thread::spawn(move || {
            let mut fails = false;
            loop {
                if !running(&name) {
                    match self.start() {
                        Ok(()) => tracing::info!("follow: {name} is begun behind the scenes"),
                        Err(e) if !fails => {
                            tracing::warn!("follow: {} does not start: {e}", self.exe.display());
                            fails = true;
                        }
                        Err(_) => {}
                    }
                }
                thread::sleep(LOOK);
            }
        });
    }

    /// Begin the program, with nothing of this process's to write to.
    fn start(&self) -> std::io::Result<()> {
        let mut run = Command::new(&self.exe);
        run.args(&self.args);
        run.stdin(Stdio::null());
        run.stdout(Stdio::null()).stderr(Stdio::null());
        if let Some(dir) = self.exe.parent() {
            run.current_dir(dir);
        }
        run.spawn().map(drop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(h: u32, m: u32, s: u32) -> NaiveTime {
        NaiveTime::from_hms_opt(h, m, s).unwrap()
    }

    /// **The night's hours run through midnight**: from eight in the evening to
    /// just short of three minutes past twelve, and no other time.
    #[test]
    fn hours_run_through_midnight() {
        let night = Hours {
            from: at(20, 0, 0),
            until: at(0, 2, 40),
        };
        for (h, m, s) in [(20, 0, 0), (23, 59, 59), (0, 0, 0), (0, 2, 39)] {
            assert!(night.hold(at(h, m, s)), "{h}:{m}:{s}");
        }
        for (h, m, s) in [(0, 2, 40), (3, 0, 0), (14, 0, 0), (19, 59, 59)] {
            assert!(!night.hold(at(h, m, s)), "{h}:{m}:{s}");
        }
        let day = Hours {
            from: at(9, 0, 0),
            until: at(17, 0, 0),
        };
        assert!(day.hold(at(12, 0, 0)) && !day.hold(at(17, 0, 0)));
    }
}
