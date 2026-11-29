//! When the next projection batch may run: long enough after the last that
//! the turns coming due meanwhile gather into one.
//!
//! A turn waits its band's cool-off (`projection.cooloff_<band>_ms`), or a
//! share of the last batch's time (`projection.cooloff_pct`) where that is
//! longer: the share grows the wait with the work — a longer batch is one more
//! worth sharing — and the band's floor is what lets a batch gather at all
//! when the batches are short. A band at 0 does not wait, whatever the share.
//! The queue runs once its most impatient turn's wait is up.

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
    /// A turn's wait after the last batch: its band's `floor`, or `share` of
    /// the batch's time if longer; none at a floor of 0.
    pub(in crate::scheduler) fn wait(&self, share: f64, floor: Duration) -> Duration {
        if floor.is_zero() {
            return Duration::ZERO;
        }
        floor.max(self.last_took.mul_f64(share.max(0.0)))
    }

    /// Whether `wait` has passed since the last batch ended, at `now`.
    pub(in crate::scheduler) fn due(&self, now: Instant, wait: Duration) -> bool {
        self.last_end.is_none_or(|end| now >= end + wait)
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

    fn after(took_ms: u64) -> (CoolOff, Instant) {
        let start = Instant::now();
        let end = start + Duration::from_millis(took_ms);
        let mut gate = CoolOff::default();
        gate.ran(start, end);
        (gate, end)
    }

    /// **Before any batch, one may run at once.**
    #[test]
    fn the_first_batch_runs_at_once() {
        assert!(CoolOff::default().due(Instant::now(), Duration::from_secs(1)));
    }

    /// **The wait is the floor, or the share of the last batch's time if
    /// longer**: half of 300 ms is 150, over a 100 ms floor; half of 40 ms is
    /// 20, under it.
    #[test]
    fn the_wait_is_the_floor_or_the_share() {
        let floor = Duration::from_millis(100);
        let (gate, _) = after(300);
        assert_eq!(gate.wait(0.5, floor), Duration::from_millis(150));
        let (gate, _) = after(40);
        assert_eq!(gate.wait(0.5, floor), floor);
    }

    /// **A floor of 0 does not wait**, whatever the share: an `Urgent` turn's
    /// band is not stretched by a long batch.
    #[test]
    fn a_zero_floor_does_not_wait() {
        let (gate, _) = after(300);
        assert_eq!(gate.wait(0.5, NONE), NONE);
    }

    /// **A batch is due once its wait has passed since the last ended.**
    #[test]
    fn a_batch_is_due_once_its_wait_has_passed() {
        let (gate, end) = after(300);
        let wait = Duration::from_millis(150);
        assert!(!gate.due(end + Duration::from_millis(149), wait));
        assert!(gate.due(end + wait, wait));
        assert!(gate.due(end, NONE), "no wait, due at once");
    }
}
