//! What wakes the calibration ranking (`docs/calibration_ranking.md` §3): a
//! section's calibration sealed, or an ingest pass beginning or ending. The
//! ranking's one thread sleeps on it between runs, so a sealed section is
//! ranked behind its seal rather than at the end of its pass, and nothing
//! polls the substrate while there is nothing to rank.

use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Whether a ranking is owed since the ranking last looked.
static OWED: Mutex<bool> = Mutex::new(false);
static WAKE: Condvar = Condvar::new();

/// Ranking is owed: wake the ranking's thread if it sleeps.
pub(crate) fn owed() {
    *OWED.lock().unwrap_or_else(|e| e.into_inner()) = true;
    WAKE.notify_all();
}

/// Wait until a ranking is owed or `timeout` passes; `true`, and the debt
/// taken, when one is.
pub(crate) fn wait(timeout: Duration) -> bool {
    let until = Instant::now() + timeout;
    let mut owed = OWED.lock().unwrap_or_else(|e| e.into_inner());
    while !*owed {
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return false;
        }
        owed = WAKE
            .wait_timeout(owed, left)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    *owed = false;
    true
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    /// **A debt wakes the waiter and is taken once**; with none, the wait
    /// runs out; one owed from another thread wakes a waiter already asleep.
    #[test]
    fn a_debt_wakes_the_waiter_once() {
        wait(Duration::ZERO);
        owed();
        assert!(wait(Duration::from_secs(5)));
        assert!(!wait(Duration::from_millis(20)), "taken by the first wait");
        let waker = thread::spawn(|| {
            thread::sleep(Duration::from_millis(50));
            owed();
        });
        assert!(wait(Duration::from_secs(5)));
        waker.join().unwrap();
    }
}
