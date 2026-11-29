//! Automatic periods (`docs/prefill_decode_handoff.md` §6.3): when background
//! work cycles between prefill and decode, and how long each half holds.
//!
//! - **Start** once background prompts and background decodes have both been
//!   in hand for `handoff.engage_ms` while blending: the two halves contend for
//!   the same waves, a prompt's prefill riding every decode step. Under
//!   calibration on BlackWorld (2026-11-29) that held with the decode floor
//!   holding throughout — the contention, not the ground, is what the cycle
//!   removes.
//! - **Prefill** at most `handoff.auto_prefill_ms` — the longest a background
//!   decode is held for prompts. The period ends sooner once nothing is left
//!   to prefill, so the queue's drain time sizes it.
//! - **Decode** for what the cycle's flips cost over `handoff.flip_share`, less
//!   the prefill period: every turn the prefill period checkpointed is
//!   checkpointed and resumed once a cycle, so a cycle long enough for those
//!   round trips to be a small share of it keeps the flips cheap, and more
//!   turns in flight make it longer.
//! - **Stop** at a decode period's end that leaves nothing checkpointed and
//!   nothing waiting to prefill: the halves no longer contend.

use std::time::{Duration, Instant};

/// A turn's checkpoint-and-resume round trip before any is measured, ms —
/// BlackWorld's ~22 ms checkpoint and ~7 ms resume (2026-11-29).
const SEED_ROUND_TRIP_MS: f64 = 29.0;

/// The weight a new round trip carries in the running mean.
const ROUND_TRIP_WEIGHT: f64 = 0.2;

/// The automatic periods' state.
#[derive(Debug)]
pub(in crate::scheduler) struct AutoPeriods {
    /// Whether background work is cycling.
    pub(super) engaged: bool,
    /// Since when background prefill and decode have contended while
    /// blending.
    contended_since: Option<Instant>,
    /// A turn's checkpoint-and-resume round trip, ms, as a running mean.
    round_trip_ms: f64,
    /// Turns checkpointed in the prefill period now running.
    pub(super) checkpointed: usize,
    /// The decode period chosen when the last prefill period ended, ms.
    pub(super) decode_ms: u64,
}

impl AutoPeriods {
    pub(in crate::scheduler) fn new() -> Self {
        Self {
            engaged: false,
            contended_since: None,
            round_trip_ms: SEED_ROUND_TRIP_MS,
            checkpointed: 0,
            decode_ms: 0,
        }
    }

    /// A checkpoint or a resume took `took`: half a round trip.
    pub(super) fn cost(&mut self, took: Duration) {
        let round_trip = 2.0 * took.as_secs_f64() * 1000.0;
        self.round_trip_ms += ROUND_TRIP_WEIGHT * (round_trip - self.round_trip_ms);
    }

    /// The round trip as it stands, ms.
    pub(super) fn round_trip_ms(&self) -> f64 {
        self.round_trip_ms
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
        self.checkpointed = 0;
    }

    /// Stop cycling.
    pub(super) fn disengage(&mut self) {
        self.engaged = false;
        self.checkpointed = 0;
    }
}

/// The decode period after a prefill period that checkpointed `turns` and
/// held `prefill_ms`: the cycle's flips — `turns` round trips of
/// `round_trip_ms` — over `share`, less the prefill period, and never shorter
/// than the prefill period nor longer than `max_ms`.
pub(super) fn decode_period(
    turns: usize,
    round_trip_ms: f64,
    share: f64,
    prefill_ms: u64,
    max_ms: u64,
) -> u64 {
    let cycle = turns as f64 * round_trip_ms / share.max(f64::EPSILON);
    let decode = (cycle - prefill_ms as f64).max(0.0) as u64;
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

    /// **Calibration's load chooses ~15 s of decode**: 24 turns at a 29 ms
    /// round trip over a 0.04 share is a 17.4 s cycle, less its 2 s of
    /// prefill.
    #[test]
    fn calibration_chooses_fifteen_seconds_of_decode() {
        assert_eq!(decode_period(24, 29.0, 0.04, 2_000, 60_000), 15_400);
    }

    /// **More turns make a longer cycle, a dearer flip too**, and the decode
    /// period stays inside the prefill period and the cap.
    #[test]
    fn the_decode_period_follows_the_flips_cost() {
        assert_eq!(decode_period(48, 29.0, 0.04, 2_000, 60_000), 32_800);
        assert_eq!(decode_period(24, 58.0, 0.04, 2_000, 60_000), 32_800);
        assert_eq!(
            decode_period(1, 29.0, 0.04, 2_000, 60_000),
            2_000,
            "the prefill floor"
        );
        assert_eq!(decode_period(0, 29.0, 0.04, 2_000, 60_000), 2_000);
        assert_eq!(
            decode_period(500, 29.0, 0.04, 2_000, 60_000),
            60_000,
            "the cap"
        );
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

    /// **The round trip follows what checkpoints and resumes cost**: a
    /// half-trip of 50 ms moves the 29 ms seed a fifth of the way to 100.
    #[test]
    fn the_round_trip_follows_the_cost() {
        let mut a = AutoPeriods::new();
        a.cost(Duration::from_millis(50));
        assert!((a.round_trip_ms() - (29.0 + 0.2 * 71.0)).abs() < 1e-9);
    }
}
