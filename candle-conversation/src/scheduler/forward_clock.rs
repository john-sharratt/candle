//! When the scheduler last ran a forward, for a caller deciding whether the
//! card stands idle.
//!
//! Every forward the run loop counts — a prefill wave, a decode step, a
//! co-batched section advance — passes through the wave telemetry's
//! `record`/`record_section`, which stamp this clock. A reader asks how long
//! ago the last one was ([`since_last_forward`]); `None` means none has run
//! since the process started. One atomic store a forward, one load a read.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

/// The last forward, as milliseconds past `base` plus one; zero is none yet.
pub(crate) struct ForwardClock {
    base: Instant,
    last: AtomicU64,
}

impl ForwardClock {
    /// A clock that has seen no forward, counting from `base`.
    pub(crate) fn new(base: Instant) -> Self {
        Self {
            base,
            last: AtomicU64::new(0),
        }
    }

    /// A forward ran at `at`.
    pub(crate) fn note_at(&self, at: Instant) {
        let ms = at.saturating_duration_since(self.base).as_millis() as u64;
        self.last.store(ms + 1, Ordering::Relaxed);
    }

    /// How long before `now` the last forward ran; `None` before the first.
    pub(crate) fn since_at(&self, now: Instant) -> Option<Duration> {
        let stamp = self.last.load(Ordering::Relaxed);
        if stamp == 0 {
            return None;
        }
        let at = self.base + Duration::from_millis(stamp - 1);
        Some(now.saturating_duration_since(at))
    }
}

/// The scheduler's clock: one process, one scheduler.
static CLOCK: LazyLock<ForwardClock> = LazyLock::new(|| ForwardClock::new(Instant::now()));

/// A forward ran now.
pub(super) fn note_forward() {
    CLOCK.note_at(Instant::now());
}

/// How long ago the scheduler last ran a forward; `None` when it has run none
/// since the process started.
pub fn since_last_forward() -> Option<Duration> {
    CLOCK.since_at(Instant::now())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **No forward reads as none**, not as one at the clock's start.
    #[test]
    fn a_clock_with_no_forward_answers_none() {
        let base = Instant::now();
        let clock = ForwardClock::new(base);
        assert_eq!(clock.since_at(base + Duration::from_secs(600)), None);
    }

    /// **The last forward is the one read**, to the millisecond: one at the
    /// clock's start counts, and a later one replaces it.
    #[test]
    fn the_last_forward_is_measured_from() {
        let base = Instant::now();
        let clock = ForwardClock::new(base);
        clock.note_at(base);
        assert_eq!(
            clock.since_at(base + Duration::from_millis(2_500)),
            Some(Duration::from_millis(2_500))
        );
        clock.note_at(base + Duration::from_secs(90));
        assert_eq!(
            clock.since_at(base + Duration::from_secs(210)),
            Some(Duration::from_secs(120))
        );
    }

    /// **A read before the stamp is zero**, never a wrapped age: a forward
    /// stamped on another thread just after the reader took its `now`.
    #[test]
    fn a_read_before_the_stamp_is_zero() {
        let base = Instant::now();
        let clock = ForwardClock::new(base);
        clock.note_at(base + Duration::from_secs(10));
        assert_eq!(
            clock.since_at(base + Duration::from_secs(9)),
            Some(Duration::ZERO)
        );
    }
}
