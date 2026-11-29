//! When the next projection batch may run: long enough after the last that
//! the turns coming due meanwhile gather into one.
//!
//! The wait is the longer of a floor, `projection.cooloff_min_ms`, and a share
//! of the last batch's time, `projection.cooloff_pct`. The share grows the
//! wait with the work — a longer batch is one more worth sharing — and the
//! floor is what lets a batch gather at all when the batches are short: a
//! share of a 150 ms batch is a wait too short for a second turn to come due
//! in. At both 0 every step's projections run as they come due. A turn a
//! person is waiting on never waits it out (the caller's decision, not this
//! gate's).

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
    /// Whether a batch may run at `now`: `floor`, or `share` of the last
    /// batch's time if longer, after it ended.
    pub(in crate::scheduler) fn due(&self, now: Instant, share: f64, floor: Duration) -> bool {
        match self.last_end {
            None => true,
            Some(end) => now >= end + floor.max(self.last_took.mul_f64(share.max(0.0))),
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

    const NONE: Duration = Duration::ZERO;

    /// **Before any batch, one may run at once.**
    #[test]
    fn the_first_batch_runs_at_once() {
        assert!(CoolOff::default().due(Instant::now(), 0.5, Duration::from_secs(1)));
    }

    /// **After a batch, the next waits its share of the last one's time**:
    /// half of 300 ms is 150 ms after it ended.
    #[test]
    fn the_next_batch_waits_its_share() {
        let start = Instant::now();
        let end = start + Duration::from_millis(300);
        let mut gate = CoolOff::default();
        gate.ran(start, end);
        assert!(!gate.due(end + Duration::from_millis(149), 0.5, NONE));
        assert!(gate.due(end + Duration::from_millis(150), 0.5, NONE));
    }

    /// **A short batch waits the floor**: half of a 40 ms batch is 20 ms, and
    /// a 100 ms floor holds the next for 100.
    #[test]
    fn a_short_batch_waits_the_floor() {
        let start = Instant::now();
        let end = start + Duration::from_millis(40);
        let mut gate = CoolOff::default();
        gate.ran(start, end);
        let floor = Duration::from_millis(100);
        assert!(!gate.due(end + Duration::from_millis(99), 0.5, floor));
        assert!(gate.due(end + Duration::from_millis(100), 0.5, floor));
    }

    /// **At a share and a floor of 0 nothing waits.**
    #[test]
    fn nothing_waits_at_zero() {
        let start = Instant::now();
        let end = start + Duration::from_millis(300);
        let mut gate = CoolOff::default();
        gate.ran(start, end);
        assert!(gate.due(end, 0.0, NONE));
    }
}
