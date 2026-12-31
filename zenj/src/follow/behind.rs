//! What a follower's machine shows while the scenes are not up
//! (`docs/zenj.md` §8.1): another program, kept running underneath for as long
//! as the follower runs. On the party's television it is Battle Cities,
//! spectating; when the scenes are over it is the master's to say
//! ([`crate::party::shown`]).
//!
//! The scenes only ever cover it: nothing is said to the program, which is
//! there at once when they close. It is looked for by its name, not held as a
//! child: one that brings itself up to date ends and begins its successor, and
//! one an earlier follower began is still there for this one.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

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
