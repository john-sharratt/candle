//! The deploy whose trial was refused because its set was not here, taken up
//! again once the set is whole, so it does not matter which of the two comes
//! first.
//!
//! It is written down under keep's state, one a service, and survives a
//! restart of keep. The next trial of the service refused for the same reason
//! takes its place, and any switch of the service ends it, so an older build
//! never goes in over a newer one. Only a set with its manifest is waited for:
//! one being laid by hand does not say when it is whole.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use cluster::upgrade::artifacts::{Probe, RunProbe};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::manifest::is_whole;
use crate::board::BOARD;
use crate::remote::trial_job;
use crate::{companions_for, Slot};

/// How often keep looks whether a set that is waited for is here.
const LOOK_EVERY: Duration = Duration::from_secs(5);

/// A deploy waiting for its set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Waiting {
    pub artifact: PathBuf,
    /// The commit its binary says it was built from.
    pub commit: String,
    pub deploy: Option<String>,
}

/// Where service `name`'s waiting deploy is written, under keep's state.
pub fn waiting_of(state: &Path, name: &str) -> PathBuf {
    state.join(format!("{name}.waiting.json"))
}

/// The deploy written at `at`, if one waits. One that cannot be read is none.
pub fn read(at: &Path) -> Option<Waiting> {
    serde_json::from_slice(&fs::read(at).ok()?).ok()
}

/// `waiting` is the service's waiting deploy, in place of any before it.
pub fn write(at: &Path, waiting: &Waiting) -> io::Result<()> {
    let next = at.with_extension("next");
    fs::write(&next, serde_json::to_vec(waiting)?)?;
    fs::rename(&next, at)
}

/// No deploy waits any more.
pub fn clear(at: &Path) {
    match fs::remove_file(at) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => eprintln!("keep: {} was not removed: {e}", at.display()),
    }
}

/// Look at every service of `slots` from now on, on a thread of its own.
pub fn watch(slots: Vec<Slot>) -> io::Result<()> {
    thread::Builder::new()
        .name("keep-waiting".into())
        .spawn(move || loop {
            thread::sleep(LOOK_EVERY);
            for slot in &slots {
                take_up(slot, &slots, &RunProbe);
            }
        })
        .map(|_| ())
}

/// Start the trial of the deploy waiting on `slot`, if its set is whole and
/// nothing else stands in the way; whether it was started.
pub fn take_up(slot: &Slot, slots: &[Slot], probe: &dyn Probe) -> bool {
    let (Some(cfg), Some(waiting)) = (&slot.companions, read(&slot.waiting)) else {
        return false;
    };
    if !is_whole(cfg, &waiting.commit)
        || BOARD.trials(&slot.name).running.is_some()
        || slot.declined().is_some()
    {
        return false;
    }
    // A binary being staged answers nothing yet, and is asked again.
    let Some(build) = probe.build_info(&waiting.artifact) else {
        return false;
    };
    if build.hash != waiting.commit {
        eprintln!(
            "keep: {}: a build of {} was staged over the one of {} that waited for its set",
            slot.name, build.hash, waiting.commit
        );
        clear(&slot.waiting);
        return false;
    }
    if companions_for(&waiting.artifact, slot, probe).is_err() {
        return false;
    }
    let ask = json!({
        "service": slot.name,
        "artifact": waiting.artifact,
        "deploy": waiting.deploy,
    });
    let (status, body) = trial_job(ask.to_string().as_bytes(), slots, probe);
    let started = status == 202;
    // What refuses it now is no matter of its set, a trial begun meanwhile or
    // the machine's reservation: it will not be accepted later either.
    if !started && status != 423 && slot.declined().is_none() {
        clear(&slot.waiting);
    }
    eprintln!(
        "keep: {}: the set of {} is here; its trial {}",
        slot.name,
        waiting.commit,
        if started {
            "starts".to_string()
        } else {
            format!("was refused: {body}")
        }
    );
    started
}
