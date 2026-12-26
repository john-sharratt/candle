//! What a settled library may spend building graphs it does not keep.
//!
//! A segment recorded as a topology the library does not hold is instantiated
//! for one launch and dropped. That is how an ordinal learns what it carries
//! now (`hub::RECHECK_EVERY`), and it costs the wave thread some 18 ms on a
//! daemon's segments, against the fraction of a millisecond a kept graph saves.
//! Rechecks counted by runs come at a rate the traffic sets — ordinals × kinds
//! of wave × steps a second — so a conversation decoding on BlackWorld
//! (2026-12-26) spent 42 s of 340 s building graphs that ran once.
//!
//! So a miss is paid for out of an [`Allowance`] that refills with the clock:
//! while it is spent, a segment the library may not hold runs as issued, and
//! the misses together take [`SHARE`] of the wall whatever the traffic.
//!
//! Pure bookkeeping over instants and durations.

use std::time::{Duration, Instant};

/// The share of the wall clock misses may take: one part in this many.
pub(super) const SHARE: u32 = 200;

/// The most an idle library saves up: a handful of misses, so a burst after a
/// quiet hour is not paid for by the turn that ends it.
pub(super) const SAVED: Duration = Duration::from_millis(100);

/// Time owed to, or by, the misses.
#[derive(Debug)]
pub(super) struct Allowance {
    /// What may still be spent, as of `at`.
    left: Duration,
    /// What was spent past it.
    owed: Duration,
    at: Option<Instant>,
}

impl Default for Allowance {
    /// Full: a library's first misses are how it learns its ordinals.
    fn default() -> Self {
        Self {
            left: SAVED,
            owed: Duration::ZERO,
            at: None,
        }
    }
}

impl Allowance {
    /// Whether a miss may be spent on at `now`.
    pub(super) fn affords(&mut self, now: Instant) -> bool {
        self.refill(now);
        !self.left.is_zero()
    }

    /// A miss that ended at `now` took `took`.
    pub(super) fn spend(&mut self, now: Instant, took: Duration) {
        self.refill(now);
        self.owed += took.saturating_sub(self.left);
        self.left = self.left.saturating_sub(took);
    }

    fn refill(&mut self, now: Instant) {
        let earned = self
            .at
            .map_or(Duration::ZERO, |at| now.saturating_duration_since(at))
            / SHARE;
        self.at = Some(now);
        let paid = earned.min(self.owed);
        self.owed -= paid;
        self.left = (self.left + (earned - paid)).min(SAVED);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    /// **Misses past what is saved wait for the clock to pay for them**: five
    /// of 20 ms spend the 100, a sixth is 20 owed, and at one part in 200 the
    /// next is afforded once 4 s have passed.
    #[test]
    fn misses_are_paid_for_by_the_clock() {
        let t0 = Instant::now();
        let mut a = Allowance::default();
        for _ in 0..5 {
            assert!(a.affords(t0));
            a.spend(t0, 20 * MS);
        }
        assert!(!a.affords(t0));
        a.spend(t0, 20 * MS);
        assert!(!a.affords(t0 + 4_000 * MS), "the 20 owed are paid, no more");
        assert!(a.affords(t0 + 4_200 * MS));
    }

    /// **An idle hour saves no more than [`SAVED`].**
    #[test]
    fn an_idle_hour_saves_no_more_than_the_cap() {
        let t0 = Instant::now();
        let mut a = Allowance::default();
        assert!(a.affords(t0));
        let later = t0 + Duration::from_secs(3_600);
        a.spend(later, SAVED);
        assert!(!a.affords(later));
    }
}
