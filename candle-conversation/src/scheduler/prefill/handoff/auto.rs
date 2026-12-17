//! Automatic periods (`docs/prefill_decode_handoff.md` §6.3): when background
//! work cycles between prefill and decode, and how long each half holds.
//!
//! - **Start** once background prompts and background decodes have both been
//!   in hand for `handoff.engage_ms` while blending: the two halves contend for
//!   the same waves, a prompt's prefill riding every decode step. Under
//!   calibration on BlackWorld (2026-11-29) that held with the decode floor
//!   holding throughout — the contention, not the ground, is what the cycle
//!   removes.
//! - **Prefill** at most `handoff.auto_prefill_ms`, or one prefill cohort's
//!   sweep as this card measures it where that is longer
//!   ([`prefill_period`]) — the longest a background decode is held for
//!   prompts. The period ends sooner once nothing is left to prefill, so the
//!   queue's drain time sizes it.
//! - **Decode** long enough that the prefill period is `handoff.prefill_share`
//!   of the cycle: every background decode waits out the prefill period, and
//!   that wait — not the flips, whose count grows with the cycle — is the
//!   cycle's fixed cost. A cycle sized from the flips shrinks itself: a shorter
//!   cycle checkpoints fewer turns, reads as cheaper, and is cut shorter again
//!   (BlackWorld, 2026-11-29: 19.7 s to 2.6 s in nine cycles).
//! - **Stop** at a decode period's end that leaves nothing checkpointed and
//!   nothing waiting to prefill: the halves no longer contend.

use std::time::{Duration, Instant};

/// The automatic periods' state.
#[derive(Debug)]
pub(in crate::scheduler) struct AutoPeriods {
    /// Whether background work is cycling.
    pub(super) engaged: bool,
    /// Since when background prefill and decode have contended while
    /// blending.
    contended_since: Option<Instant>,
    /// The decode period chosen when the last prefill period ended, ms.
    pub(super) decode_ms: u64,
}

impl AutoPeriods {
    pub(in crate::scheduler) fn new() -> Self {
        Self {
            engaged: false,
            contended_since: None,
            decode_ms: 0,
        }
    }

    /// Whether, blending, the halves have now contended for `engage` —
    /// `contending` read at `now`. A moment without contention starts the
    /// count over.
    pub(super) fn engages(&mut self, contending: bool, now: Instant, engage: Duration) -> bool {
        if !contending {
            self.contended_since = None;
            return false;
        }
        let since = *self.contended_since.get_or_insert(now);
        now.saturating_duration_since(since) >= engage
    }

    /// Start cycling.
    pub(super) fn engage(&mut self) {
        self.engaged = true;
        self.contended_since = None;
    }

    /// Stop cycling.
    pub(super) fn disengage(&mut self) {
        self.engaged = false;
    }
}

/// The longest an automatic prefill period holds: `base_ms`
/// (`handoff.auto_prefill_ms`), or one prefill cohort's sweep as this card has
/// measured it (`sweep_ms`) where that is longer, and never past `max_ms`.
///
/// **A period shorter than a sweep cannot finish what it starts.** A cohort
/// admitted in one prefill period then crept through the decode period after
/// it a row at a time beside every background decode, and through the next,
/// until its turns were declared stalled: on WhiteWorld (2026-12-17) a sweep
/// took 6.6 s, the period held 2 s of every 11, and 32 admitted prompts stood
/// 47 s beside 59 decodes. On BlackWorld a sweep takes 0.69 s and the period is
/// `base_ms` as before.
pub(super) fn prefill_period(base_ms: u64, sweep_ms: Option<u64>, max_ms: u64) -> u64 {
    base_ms.max(sweep_ms.unwrap_or(0)).min(max_ms)
}

/// The decode period after a prefill period that held `prefill_ms`: long
/// enough that the prefill period is `share` of the cycle, and never shorter
/// than the prefill period nor longer than `max_ms`.
pub(super) fn decode_period(prefill_ms: u64, share: f64, max_ms: u64) -> u64 {
    let share = share.clamp(f64::EPSILON, 1.0);
    let decode = (prefill_ms as f64 * (1.0 - share) / share) as u64;
    decode.clamp(prefill_ms.min(max_ms), max_ms)
}

/// Whether background prefill and decode contend: prompts to prefill beside
/// turns decoding.
pub(super) fn contends(prefill_work: bool, decodes: usize) -> bool {
    prefill_work && decodes > 0
}

/// Whether a decode period's end stops the cycling: nothing is left
/// checkpointed and nothing waits to prefill.
pub(super) fn disengages(parked: usize, prefill_work: bool) -> bool {
    parked == 0 && !prefill_work
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Calibration's 2 s prefill period chooses 13 s of decode**: a 0.1333
    /// share of a 15 s cycle — the grid's 2 s / 15 s, the 2 s / 13 s it was
    /// settled at.
    #[test]
    fn calibration_chooses_thirteen_seconds_of_decode() {
        assert_eq!(decode_period(2_000, 0.1333, 60_000), 13_003);
    }

    /// **The decode period follows the prefill period**: one that drained in
    /// 1 s gets half the decode; a share of a half gets as much decode as
    /// prefill; the cap holds.
    #[test]
    fn the_decode_period_follows_the_prefill_period() {
        assert_eq!(decode_period(1_000, 0.1333, 60_000), 6_501);
        assert_eq!(decode_period(2_000, 0.5, 60_000), 2_000);
        assert_eq!(
            decode_period(2_000, 0.9, 60_000),
            2_000,
            "the prefill floor"
        );
        assert_eq!(decode_period(20_000, 0.1333, 60_000), 60_000, "the cap");
    }

    /// **The prefill period is the longer of its base and the sweep**, within
    /// the cap: BlackWorld's 0.69 s sweep keeps the 2 s base, WhiteWorld's
    /// 6.6 s sweep gets its whole sweep, an unmeasured sweep keeps the base,
    /// and no sweep holds past the cap.
    #[test]
    fn the_prefill_period_covers_the_sweep() {
        assert_eq!(prefill_period(2_000, Some(690), 60_000), 2_000);
        assert_eq!(prefill_period(2_000, Some(6_626), 60_000), 6_626);
        assert_eq!(prefill_period(2_000, None, 60_000), 2_000);
        assert_eq!(prefill_period(2_000, Some(90_000), 60_000), 60_000);
    }

    /// **The halves must contend for the whole engage time**, and a moment
    /// without contention starts the count over.
    #[test]
    fn the_halves_must_contend_for_the_engage_time() {
        let mut a = AutoPeriods::new();
        let t0 = Instant::now();
        let engage = Duration::from_millis(2_000);
        assert!(!a.engages(true, t0, engage));
        assert!(!a.engages(true, t0 + Duration::from_millis(1_999), engage));
        assert!(a.engages(true, t0 + Duration::from_millis(2_000), engage));
        assert!(!a.engages(false, t0 + Duration::from_millis(2_100), engage));
        assert!(
            !a.engages(true, t0 + Duration::from_millis(2_200), engage),
            "count over"
        );
    }

    /// **The halves contend only with prompts beside decodes**: prompts alone
    /// — an ingest — or decodes alone blend.
    #[test]
    fn the_halves_contend_only_with_prompts_beside_decodes() {
        assert!(contends(true, 3));
        assert!(!contends(true, 0));
        assert!(!contends(false, 3));
    }

    /// **Cycling stops once the halves no longer contend**: nothing
    /// checkpointed and nothing to prefill.
    #[test]
    fn cycling_stops_once_the_halves_no_longer_contend() {
        assert!(disengages(0, false));
        assert!(!disengages(1, false));
        assert!(!disengages(0, true));
    }
}
