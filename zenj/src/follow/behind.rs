//! What a follower's machine shows while the scenes are not up
//! (`docs/zenj.md` §8.1): another program, kept running underneath for as long
//! as the follower runs. On the party's television it is Battle Cities,
//! spectating; when the scenes are over it is the master's to say
//! ([`crate::party::shown`]).
//!
//! The scenes only ever cover it, and it is there at once when they close. All
//! it is told is how loud its music is to be: silent while a deck plays, whose
//! music is the house's, and up once none has for a while. It is looked for by its name, not held as a
//! child: one that brings itself up to date ends and begins its successor, and
//! one an earlier follower began is still there for this one.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::deck::Snapshot;
use crate::rekordbox::process::running;

/// How often it is looked whether the program runs.
const LOOK: Duration = Duration::from_secs(5);

/// How often it is told how loud its music is: again and again, since one that
/// was begun anew does not remember.
const TOLD: Duration = Duration::from_secs(2);

/// How long no deck plays before its music comes up: longer than a song
/// begun again takes, or the decks are out of sight for.
const QUIET: Duration = Duration::from_secs(20);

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

/// What it is told of its music when a deck last played at `played`.
fn music(played: Option<Instant>, now: Instant) -> Value {
    let quiet = played.is_none_or(|p| now - p >= QUIET);
    let music = if quiet { 1.0 } else { 0.0 };
    json!({"jsonrpc": "2.0", "id": 1, "method": "bc.volume", "params": {"music": music}})
}

/// Tell the program that listens at `drive` how loud its music is, by whether
/// one of the `decks` plays, for as long as this process runs. One that is not up yet is
/// told the next time.
pub async fn quieten(drive: String, decks: Arc<ArcSwap<Snapshot>>) {
    let client = Client::new();
    let mut played = None;
    loop {
        let now = Instant::now();
        if decks.load().on_air().is_some() {
            played = Some(now);
        }
        let told = client.post(&drive).timeout(ANSWER);
        let told = told.json(&music(played, now));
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

    /// **Its music is off while a deck plays, and up once none has for
    /// twenty seconds.**
    #[test]
    fn its_music_gives_way_to_the_decks() {
        let now = Instant::now() + QUIET;
        let of = |played| music(played, now)["params"]["music"].clone();
        let ago = |s| Some(now - Duration::from_secs(s));
        assert_eq!((of(ago(0)), of(ago(19))), (json!(0.0), json!(0.0)));
        assert_eq!((of(ago(20)), of(None)), (json!(1.0), json!(1.0)));
    }
}
