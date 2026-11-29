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

/// A checkpoint's and a resume's cost before any is measured, ms —
/// BlackWorld's ~22 ms and ~7 ms (2026-11-29).
const SEED_CHECKPOINT_MS: f64 = 22.0;
const SEED_RESUME_MS: f64 = 7.0;

/// The weight a new reading carries in a running mean.
const WEIGHT: f64 = 0.2;

/// The automatic periods' state.
#[derive(Debug)]
pub(in crate::scheduler) struct AutoPeriods {
    /// Whether background work is cycling.
    pub(super) engaged: bool,
    /// Since when background prefill and decode have contended while
    /// blending.
    contended_since: Option<Instant>,
    /// A checkpoint's cost, ms, as a running mean.
    checkpoint_ms: f64,
    /// A resume's cost, ms, as a running mean. Kept apart from the
    /// checkpoint's: a run of cycles that only resumed would otherwise read a
    /// round trip of a resume's few milliseconds.
    resume_ms: f64,
    /// Turns checkpointed in the prefill period now running.
    pub(super) checkpointed: usize,
    /// Turns a prefill period checkpoints, as a running mean over the cycles:
    /// one period's count swings with where the prompts' ends fell in it.
    cycle_turns: Option<f64>,
    /// The decode period chosen when the last prefill period ended, ms.
    pub(super) decode_ms: u64,
}

impl AutoPeriods {
    pub(in crate::scheduler) fn new() -> Self {
        Self {
            engaged: false,
            contended_since: None,
            checkpoint_ms: SEED_CHECKPOINT_MS,
            resume_ms: SEED_RESUME_MS,
            checkpointed: 0,
            cycle_turns: None,
            decode_ms: 0,
        }
    }

    /// A checkpoint took `took`.
    pub(super) fn checkpoint_cost(&mut self, took: Duration) {
        self.checkpoint_ms += WEIGHT * (ms(took) - self.checkpoint_ms);
    }

    /// A resume took `took`.
    pub(super) fn resume_cost(&mut self, took: Duration) {
        self.resume_ms += WEIGHT * (ms(took) - self.resume_ms);
    }

    /// A turn's round trip, a checkpoint and a resume, as it stands, ms.
    pub(super) fn round_trip_ms(&self) -> f64 {
        self.checkpoint_ms + self.resume_ms
    }

    /// A prefill period ended: fold its checkpoints into the per-cycle mean
    /// and start the next count. The mean as it now stands.
    pub(super) fn close_prefill(&mut self) -> f64 {
        let turns = self.checkpointed as f64;
        self.checkpointed = 0;
        let mean = match self.cycle_turns {
            Some(mean) => mean + WEIGHT * (turns - mean),
            None => turns,
        };
        self.cycle_turns = Some(mean);
        mean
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

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// The decode period after a prefill period that held `prefill_ms`, a cycle
/// checkpointing `turns`: the cycle's flips — `turns` round trips of
/// `round_trip_ms` — over `share`, less the prefill period, and never shorter
/// than the prefill period nor longer than `max_ms`.
pub(super) fn decode_period(
    turns: f64,
    round_trip_ms: f64,
    share: f64,
    prefill_ms: u64,
    max_ms: u64,
) -> u64 {
    let cycle = turns * round_trip_ms / share.max(f64::EPSILON);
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

    /// **Calibration's load chooses ~15 s of decode**: ~8 turns a cycle at a
    /// 33 ms round trip over a 0.015 share is a 17.6 s cycle, less its 2 s of
    /// prefill — BlackWorld, 2026-11-29.
    #[test]
    fn calibration_chooses_fifteen_seconds_of_decode() {
        assert_eq!(decode_period(8.0, 33.0, 0.015, 2_000, 60_000), 15_600);
    }

    /// **More turns make a longer cycle, a dearer flip too**, and the decode
    /// period stays inside the prefill period and the cap.
    #[test]
    fn the_decode_period_follows_the_flips_cost() {
        assert_eq!(decode_period(16.0, 33.0, 0.015, 2_000, 60_000), 33_200);
        assert_eq!(decode_period(8.0, 66.0, 0.015, 2_000, 60_000), 33_200);
        assert_eq!(
            decode_period(0.5, 33.0, 0.015, 2_000, 60_000),
            2_000,
            "the prefill floor"
        );
        assert_eq!(decode_period(0.0, 33.0, 0.015, 2_000, 60_000), 2_000);
        assert_eq!(
            decode_period(100.0, 33.0, 0.015, 2_000, 60_000),
            60_000,
            "the cap"
        );
    }

    /// **The turns a cycle checkpoints are a running mean**: 11, then a
    /// period that checkpointed none, then 18 read 11, 8.8 and 10.64 — not
    /// the swing from 11 to 0 to 18 one period's count makes.
    #[test]
    fn the_turns_a_cycle_checkpoints_are_a_running_mean() {
        let mut a = AutoPeriods::new();
        let mut close = |n: usize| {
            a.checkpointed = n;
            a.close_prefill()
        };
        assert_eq!(close(11), 11.0);
        assert!((close(0) - 8.8).abs() < 1e-9);
        assert!((close(18) - 10.64).abs() < 1e-9);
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

    /// **The round trip is a checkpoint's mean plus a resume's**, each kept
    /// apart: a 50 ms checkpoint moves the 22 ms seed a fifth of the way, and
    /// a run of cheap resumes lowers only the resume's.
    #[test]
    fn the_round_trip_is_a_checkpoint_plus_a_resume() {
        let mut a = AutoPeriods::new();
        a.checkpoint_cost(Duration::from_millis(50));
        assert!((a.round_trip_ms() - (27.6 + 7.0)).abs() < 1e-9);
        for _ in 0..50 {
            a.resume_cost(Duration::from_millis(3));
        }
        assert!(
            (a.round_trip_ms() - 30.6).abs() < 0.01,
            "{}",
            a.round_trip_ms()
        );
    }
}
