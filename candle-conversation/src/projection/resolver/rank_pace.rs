//! How fast the calibration ranking spends the wave thread
//! (`docs/calibration_ranking.md` §4.1).
//!
//! Every gallery launch runs on the scheduler's wave thread, which issues no
//! forward until it is done, and the ranking's are compute-bound: a question
//! costs its tokens times the gallery's, ~35 ms over the 25.7M content tokens
//! of BlackWorld's knowledge base. Two limits keep that off the live turns:
//!
//! - **a launch fits a budget** — sized from the last launch's own time a
//!   question, the kernel at its device time, so neither the work queued
//!   ahead of it nor the wait in the background queue shrinks the next;
//! - **a duty cycle** — after a launch that held the wave thread `t`, the
//!   ranking rests `t × (1 − duty) / duty` before sending the next, so it
//!   never takes more than `duty` of the thread, whatever the loop's cadence.

use std::time::Duration;

use crate::provenance::gallery_arena::scan_split::ArenaScanSplit;

/// The two limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankPace {
    /// The longest one launch may hold the wave thread, in milliseconds.
    pub budget_ms: f64,
    /// The share of the wave thread the ranking may take, in `(0, 1]`.
    pub duty: f64,
    /// Questions the first launch scores, before any rate is known.
    pub first: usize,
    /// The widest launch, whatever the rate.
    pub widest: usize,
}

impl RankPace {
    /// The ranking's pace beside live work: a tenth of the wave thread, in
    /// launches of at most 80 ms and 2 to 8 questions.
    ///
    /// Measured (`bench_question_ranking_launch`, BlackWorld, 2026-12-04, 21,000
    /// sections in one competition): a question's cost falls with width only
    /// until its last query tile is shared — 48-token questions 3.74 ms alone,
    /// 2.11 ms eight to a launch, the same at 64 — and is flat beyond, where a
    /// wider launch only stands longer between two forwards (731 ms at 64
    /// questions of 256 tokens). Over the 25.7M-token knowledge base a
    /// question is ~35–45 ms, so the budget holds two: the tiles packed, the
    /// stall one decode step's order.
    pub const BACKGROUND: RankPace = RankPace {
        budget_ms: 80.0,
        duty: 0.10,
        first: 2,
        widest: 8,
    };

    /// Questions the next launch scores, after `n` questions whose launch
    /// cost `split`: as many as fit the budget at the rate its own time
    /// gives, at least one and at most [`Self::widest`].
    pub fn width_after(&self, n: usize, split: &ArenaScanSplit) -> usize {
        let own_ms = split.own_us() as f64 / 1e3;
        if own_ms <= 0.0 {
            return self.widest;
        }
        let per_question = own_ms / n.max(1) as f64;
        ((self.budget_ms / per_question) as usize).clamp(1, self.widest)
    }

    /// How long to rest after a launch that cost `split`, so the ranking's
    /// share of the wave thread stays at [`Self::duty`].
    pub fn rest_after(&self, split: &ArenaScanSplit) -> Duration {
        let duty = self.duty.clamp(f64::EPSILON, 1.0);
        let held = split.wave_us() as f64;
        Duration::from_micros((held * (1.0 - duty) / duty) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(kernel_us: u64, kernel_gpu_us: u64, tally_us: u64) -> ArenaScanSplit {
        ArenaScanSplit {
            kernel_us,
            kernel_gpu_us,
            tally_us,
            ..ArenaScanSplit::default()
        }
    }

    /// **A launch is sized from its own time, not the wall's.** Two questions
    /// whose kernel ran 40 ms on the device but finished 400 ms after its
    /// enqueue — a forward queued ahead — are 20 ms a question: four fit.
    #[test]
    fn a_launch_is_sized_from_its_own_time() {
        let pace = RankPace::BACKGROUND;
        assert_eq!(pace.width_after(2, &split(400_000, 40_000, 0)), 4);
        // The host's tally counts against the budget too: 30 ms a question.
        assert_eq!(pace.width_after(2, &split(40_000, 40_000, 20_000)), 2);
        // Slower than the budget a question: still one.
        assert_eq!(pace.width_after(1, &split(400_000, 400_000, 0)), 1);
        // Fast: capped.
        assert_eq!(pace.width_after(8, &split(800, 800, 0)), 8);
        // Nothing measured: capped, not divided by zero.
        assert_eq!(pace.width_after(3, &ArenaScanSplit::default()), 8);
    }

    /// **The rest keeps the ranking at its duty**, counting everything the
    /// wave thread was held, the work queued ahead of the kernel included.
    #[test]
    fn the_rest_keeps_the_ranking_at_its_duty() {
        let pace = RankPace::BACKGROUND;
        assert_eq!(
            pace.rest_after(&split(100_000, 60_000, 50_000)),
            Duration::from_micros(1_350_000)
        );
        let all = RankPace {
            duty: 1.0,
            ..RankPace::BACKGROUND
        };
        assert_eq!(all.rest_after(&split(100_000, 60_000, 0)), Duration::ZERO);
        let half = RankPace {
            duty: 0.5,
            ..RankPace::BACKGROUND
        };
        assert_eq!(
            half.rest_after(&split(10_000, 10_000, 0)),
            Duration::from_micros(10_000)
        );
    }
}
