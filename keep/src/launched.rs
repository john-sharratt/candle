//! A service keep owns the binary of but does not start: another process — its
//! launcher — starts it from the stable path, and starts it again whenever it
//! stops. `zenj` is one: it must run in the console session, which keep, in
//! session 0, cannot launch into, so `zenj-watch` starts it there
//! (`docs/zenj.md` §3.2).
//!
//! **keep still owns the file, the trial and the rollback.** A trial sets the
//! stable file aside and installs the trial's bytes on the stable path while
//! the old process still runs — a rename, which Windows allows of a running
//! image — then stops the old process. What the launcher starts next is the
//! trial. Its stderr is written to the file the launcher was told, which keep
//! reads for the proof line exactly as for a trial it started itself
//! (`trial::watch_log`). Not proven, it is stopped and the set-aside file put
//! back by renames ([`swap_back`]), for the launcher to start.
//!
//! **No launcher, no trial.** A trial nothing starts within [`LAUNCH_WAIT`] is
//! rolled back: the launcher is not running, and keep will not start the
//! service itself.

use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use crate::place::{
    discard_failed, discard_previous, install, keep_previous_as_last, set_aside, swap_back,
};
use crate::procs::Procs;
use crate::trial::{died, watch_log, Ended, Verdict};

/// How long a launcher has to start the service again after keep stops it.
/// `zenj-watch` waits ten seconds after a stop it did not expect.
pub const LAUNCH_WAIT: Duration = Duration::from_secs(60);

/// How long a stopped process has to go before keep gives up waiting on it.
const GONE_WAIT: Duration = Duration::from_secs(30);

/// How often the processes are looked at while keep waits on them.
const POLL: Duration = Duration::from_millis(100);

/// Stop `pid` and wait, up to [`GONE_WAIT`], for it to be gone.
pub fn stop(procs: &dyn Procs, pid: u32) {
    procs.kill(pid);
    let start = Instant::now();
    while procs.alive(pid) && start.elapsed() < GONE_WAIT {
        thread::sleep(POLL);
    }
}

/// The service's process once one other than `old` runs, waiting up to `wait`;
/// `None` when none does by then, or the wait is `cancelled`.
fn started_again(
    procs: &dyn Procs,
    old: Option<u32>,
    wait: Duration,
    cancelled: &dyn Fn() -> bool,
) -> Option<u32> {
    let deadline = Instant::now() + wait;
    loop {
        if let Some(pid) = procs.find().filter(|&p| Some(p) != old) {
            return Some(pid);
        }
        if Instant::now() >= deadline || cancelled() {
            return None;
        }
        thread::sleep(POLL);
    }
}

/// Stop whatever runs the service and put the set-aside file back, for the
/// launcher to start; the trial ended for `why`.
fn roll_back(procs: &dyn Procs, stable: &Path, why: String) -> Ended {
    // The files first: a launcher that starts the service in the moment after
    // the stop then starts the previous file, never the trial again.
    let why = match swap_back(stable) {
        Ok(()) => why,
        Err(e) => format!("{why}; and the previous stable file was not put back: {e}"),
    };
    if let Some(pid) = procs.find() {
        stop(procs, pid);
    }
    if let Err(e) = discard_failed(stable) {
        eprintln!("keep: the rolled-back trial's file was not removed: {e}");
    }
    Ended::RolledBack(why)
}

/// Try `trial` as the service whose stable file is `stable`, started by
/// `launcher`, its stderr written to `log`: proven within `limit` it is the
/// service; otherwise the set-aside file is put back for the launcher to start.
#[allow(clippy::too_many_arguments)]
pub fn switch_launched(
    trial: &Path,
    stable: &Path,
    log: &Path,
    launcher: &str,
    procs: &dyn Procs,
    limit: Duration,
    launch_wait: Duration,
    cancelled: &dyn Fn() -> bool,
) -> Ended {
    let old = procs.find();
    if let Err(e) = set_aside(stable) {
        return Ended::RolledBack(format!("the stable file was not set aside: {e}"));
    }
    if let Err(e) = install(trial, stable) {
        return roll_back(procs, stable, format!("the trial was not installed: {e}"));
    }
    if let Some(pid) = old {
        stop(procs, pid);
    }
    let Some(pid) = started_again(procs, old, launch_wait, cancelled) else {
        return roll_back(
            procs,
            stable,
            format!(
                "nothing started the trial within {} s: {launcher} is not running",
                launch_wait.as_secs()
            ),
        );
    };
    let why = match watch_log(
        &mut || (!procs.alive(pid)).then_some(None),
        log,
        limit,
        cancelled,
    ) {
        Verdict::Proven => {
            if let Err(e) = discard_previous(stable) {
                eprintln!("keep: the previous stable file was not removed: {e}");
            }
            return Ended::Proven;
        }
        Verdict::TimedOut => "no proof line within the limit".to_string(),
        Verdict::Died { code, ran } => died(code, ran),
        Verdict::Cancelled => "the trial was cancelled".to_string(),
    };
    roll_back(procs, stable, why)
}

/// Take `new` as the service with no trial: installed on the stable path while
/// the old process runs, the old process stopped for the launcher to start the
/// new one, and the replaced file kept as the last.
pub fn accept_launched(new: &Path, stable: &Path, procs: &dyn Procs) -> Result<(), String> {
    set_aside(stable).map_err(|e| format!("the stable file was not set aside: {e}"))?;
    if let Err(e) = install(new, stable) {
        swap_back(stable).map_err(|r| format!("{e}; and it was not put back: {r}"))?;
        return Err(format!("not installed: {e}"));
    }
    if let Some(pid) = procs.find() {
        stop(procs, pid);
    }
    keep_previous_as_last(stable).map_err(|e| format!("the replaced file was not kept: {e}"))
}

#[cfg(test)]
mod tests;
