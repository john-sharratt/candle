//! How long a hot residence may go unused, in real time
//! (`docs/vram_governor_design.md` §8.1).
//!
//! One rule, read from the pressure on the card. Nothing asks for the ground:
//! K/V stays hot for [`IDLE_LIMIT`] after its last use. Something does: what has
//! been unused for [`IDLE_LIMIT_WANTED`] goes at once. Experts would pay for it:
//! [`IDLE_LIMIT_BEFORE_EXPERTS`] is all that is left of it.
//!
//! The clock counts milliseconds, not passes, waves or publishes. Each of those
//! runs at a rate of its own, so a limit counted in them means another length of
//! time on every load, and after every change of who calls the demote.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// How long a hot residence may go unused while nobody wants its ground.
///
/// Measured on BlackWorld (2027-01-01) with 31 minds on the card: of all lifts
/// onto the card, 76 % repeated one less than 180 s before, 48 % one less than
/// 80 s before. A mind comes back to its own turns and its prompt's sections
/// every one to three minutes.
pub const IDLE_LIMIT: Duration = Duration::from_secs(180);

/// How long it may go unused while its ground is wanted: free K/V ground is
/// under the setpoint, or the weight zone holds fewer experts than it could.
pub const IDLE_LIMIT_WANTED: Duration = Duration::from_secs(80);

/// How long it may go unused when the next rung would take ground from the
/// experts. Above zero, so a unit lifted in this very step, which no working set
/// has published yet, is not dropped under the projection that lifted it.
pub const IDLE_LIMIT_BEFORE_EXPERTS: Duration = Duration::from_secs(10);

/// The limit of the demote that runs in every gap.
pub const fn idle_limit(ground_is_wanted: bool) -> Duration {
    if ground_is_wanted {
        IDLE_LIMIT_WANTED
    } else {
        IDLE_LIMIT
    }
}

/// Milliseconds since the slab was made. Each slab has its own, and it never
/// runs backwards.
#[derive(Debug)]
pub struct IdleClock {
    born: Instant,
    /// Time added by [`Self::advance`].
    ahead: AtomicU64,
}

impl Default for IdleClock {
    fn default() -> Self {
        Self {
            born: Instant::now(),
            ahead: AtomicU64::new(0),
        }
    }
}

impl IdleClock {
    pub fn now_ms(&self) -> u64 {
        self.born.elapsed().as_millis() as u64 + self.ahead.load(Ordering::Relaxed)
    }

    /// Let `by` pass at once, for a test of what time does to a residence.
    #[cfg(test)]
    pub fn advance(&self, by: Duration) {
        self.ahead
            .fetch_add(by.as_millis() as u64, Ordering::Relaxed);
    }
}

/// Whether a residence last used at `last_used_ms` has been unused for `limit`
/// at `now_ms`.
///
/// A stamp ahead of `now_ms` — published by another thread after the scan read
/// the clock — is a use just now, never a huge age.
pub fn is_idle(last_used_ms: u64, now_ms: u64, limit: Duration) -> bool {
    u128::from(now_ms.saturating_sub(last_used_ms)) >= limit.as_millis()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_limit_reads_the_pressure() {
        assert_eq!(idle_limit(false), Duration::from_secs(180));
        assert_eq!(idle_limit(true), Duration::from_secs(80));
        assert!(IDLE_LIMIT_BEFORE_EXPERTS < IDLE_LIMIT_WANTED);
        assert!(IDLE_LIMIT_BEFORE_EXPERTS > Duration::ZERO);
    }

    #[test]
    fn a_residence_is_idle_from_its_limit_on() {
        let limit = Duration::from_millis(80);
        assert!(!is_idle(1_000, 1_079, limit));
        assert!(is_idle(1_000, 1_080, limit));
    }

    /// The publish and the scan run on different threads.
    #[test]
    fn a_stamp_ahead_of_the_scan_is_not_idle() {
        assert!(!is_idle(10, 4, Duration::from_millis(1)));
    }

    /// Reading the clock does not move it: how often the demote runs says
    /// nothing about how long a residence has been unused.
    #[test]
    fn only_time_moves_the_clock() {
        let clock = IdleClock::default();
        let before = clock.now_ms();
        for _ in 0..1_000 {
            clock.now_ms();
        }
        assert!(
            clock.now_ms() - before < 1_000,
            "a thousand reads are no second"
        );
        clock.advance(Duration::from_secs(180));
        assert!(clock.now_ms() - before >= 180_000);
    }
}
