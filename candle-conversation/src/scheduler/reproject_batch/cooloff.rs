//! When the next reprojection batch may run: a share of the last batch's
//! time after it ended, so the turns that come due meanwhile gather into one.
//!
//! The share is `projection.cooloff_pct`. At 0 every step's reprojections run
//! as they come due; at 0.5 a batch that took 300 ms leaves the next to wait
//! 150 ms, and grows as the work does — a longer batch is one more worth
//! sharing. A turn a person is waiting on never waits it out (the caller's
//! decision, not this gate's).

use std::time::{Duration, Instant};

/// The last batch, as the gate reads it.
#[derive(Debug, Default, Clone, Copy)]
pub(in crate::scheduler) struct CoolOff {
    /// When the last batch ended; `None` before the first.
    last_end: Option<Instant>,
    /// What it took.
    last_took: Duration,
}

impl CoolOff {
    /// Whether a batch may run at `now`, `share` of the last one's time after
    /// it ended.
    pub(in crate::scheduler) fn due(&self, now: Instant, share: f64) -> bool {
        match self.last_end {
            None => true,
            Some(end) => now >= end + self.last_took.mul_f64(share.max(0.0)),
        }
    }

    /// A batch ran from `start` to `end`.
    pub(in crate::scheduler) fn ran(&mut self, start: Instant, end: Instant) {
        self.last_end = Some(end);
        self.last_took = end.saturating_duration_since(start);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Before any batch, one may run at once.**
    #[test]
    fn the_first_batch_runs_at_once() {
        assert!(CoolOff::default().due(Instant::now(), 0.5));
    }

    /// **After a batch, the next waits its share of the last one's time**:
    /// half of 300 ms is 150 ms after it ended.
    #[test]
    fn the_next_batch_waits_its_share() {
        let start = Instant::now();
        let end = start + Duration::from_millis(300);
        let mut gate = CoolOff::default();
        gate.ran(start, end);
        assert!(!gate.due(end + Duration::from_millis(149), 0.5));
        assert!(gate.due(end + Duration::from_millis(150), 0.5));
    }

    /// **At a share of 0 nothing waits.**
    #[test]
    fn a_share_of_zero_never_waits() {
        let start = Instant::now();
        let end = start + Duration::from_millis(300);
        let mut gate = CoolOff::default();
        gate.ran(start, end);
        assert!(gate.due(end, 0.0));
    }
}
