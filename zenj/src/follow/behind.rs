//! What a follower's machine shows while the scenes are not up
//! (`docs/zenj.md` §8.1): another program, kept running underneath for as long
//! as the follower runs. On the party's television it is Battle Cities,
//! spectating; when the scenes are over it is the master's to say
//! ([`crate::party::shown`]).
//!
//! The scenes only ever cover it, and it is there at once when they close. All
//! it is told is how loud its music is to be: silent while a set is on, whose
//! music is the house's, and up while none is. It is looked for by its name, not held as a
//! child: one that brings itself up to date ends and begins its successor, and
//! one an earlier follower began is still there for this one.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::rekordbox::process::running;

/// How often it is looked whether the program runs.
const LOOK: Duration = Duration::from_secs(5);

/// How often it is told how loud its music is: again and again, since one that
/// was begun anew does not remember.
const TOLD: Duration = Duration::from_secs(5);

/// How long it has to answer.
const ANSWER: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Deserialize)]
pub struct Behind {
    /// The program, run in its own folder.
    pub exe: PathBuf,
    #[serde(default)]
    pub args: Vec<String>,
    /// Where it hears how loud its music is to be (`bc.volume`), when it does.
    pub drive: Option<String>,
}

/// What it is told of its music while a set is on, or none.
fn music(set: bool) -> Value {
    let music = if set { 0.0 } else { 1.0 };
    json!({"jsonrpc": "2.0", "id": 1, "method": "bc.volume", "params": {"music": music}})
}

/// Tell the program that listens at `drive` how loud its music is, by whether
/// a set is `on`, for as long as this process runs. One that is not up yet is
/// told the next time.
pub async fn quieten(drive: String, on: Arc<AtomicBool>) {
    let client = Client::new();
    loop {
        let told = client.post(&drive).timeout(ANSWER);
        let told = told.json(&music(on.load(Ordering::SeqCst)));
        if let Err(e) = told.send().await {
            tracing::debug!("follow: what is behind the scenes is not told: {e}");
        }
        tokio::time::sleep(TOLD).await;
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

    /// **Its music is off while a set is on, and up while none is.**
    #[test]
    fn its_music_gives_way_to_a_set() {
        let of = |set| music(set)["params"]["music"].clone();
        assert_eq!((of(true), of(false)), (json!(0.0), json!(1.0)));
    }
}
