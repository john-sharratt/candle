//! A debt one background thread sleeps on: owed by whatever makes work for
//! it, taken by the thread when it wakes. The calibration ranking
//! ([`super::rank_wake`]) and the calibration runs (`experience`) each sleep on
//! one, so neither polls the substrate while there is nothing to do.

use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Whether work is owed since its thread last looked.
pub struct Wake {
    owed: Mutex<bool>,
    woken: Condvar,
}

impl Wake {
    /// A wake with nothing owed.
    pub const fn new() -> Self {
        Wake {
            owed: Mutex::new(false),
            woken: Condvar::new(),
        }
    }

    /// Work is owed: wake the thread if it sleeps.
    pub fn owe(&self) {
        *self.owed.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.woken.notify_all();
    }

    /// Wait until work is owed or `timeout` passes; `true`, and the debt
    /// taken, when it is.
    pub fn wait(&self, timeout: Duration) -> bool {
        let until = Instant::now() + timeout;
        let mut owed = self.owed.lock().unwrap_or_else(|e| e.into_inner());
        while !*owed {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            owed = self
                .woken
                .wait_timeout(owed, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        *owed = false;
        true
    }
}

impl Default for Wake {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::*;

    /// **A debt wakes the waiter and is taken once**; with none, the wait
    /// runs out; one owed from another thread wakes a waiter already asleep.
    #[test]
    fn a_debt_wakes_the_waiter_once() {
        let wake = Arc::new(Wake::new());
        assert!(!wake.wait(Duration::ZERO));
        wake.owe();
        assert!(wake.wait(Duration::from_secs(5)));
        assert!(
            !wake.wait(Duration::from_millis(20)),
            "taken by the first wait"
        );
        let waker = {
            let wake = Arc::clone(&wake);
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(50));
                wake.owe();
            })
        };
        assert!(wake.wait(Duration::from_secs(5)));
        waker.join().unwrap();
    }
}
