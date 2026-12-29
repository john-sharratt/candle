//! The projection's tunables: how reprojections gather into batches
//! (`docs/reprojection_batching.md`).

use std::time::Duration;

use super::Tunable;
use crate::projection::DecodePriority;

/// The share of the last reprojection batch's time a turn waits after it
/// ended, where that is longer than its band's cool-off — a longer batch is one
/// more worth sharing. A band whose cool-off is 0 does not wait at all.
pub static COOLOFF_PCT: Tunable = Tunable::new(
    "projection.cooloff_pct",
    "share of the last reprojection batch's time a waiting turn's band cool-off is stretched to",
    0.5,
    0.0,
    20.0,
);

/// How long a `Low` turn's reprojection waits after the last batch for others
/// to share its batch, ms. On BlackWorld under calibration (2026-11-29) 1000 ms
/// carried ~2.4 reprojections a batch at the best decode rate of the sweep;
/// 2000 ms carried ~3.2 but held decode back.
pub static COOLOFF_LOW_MS: Tunable = Tunable::new(
    "projection.cooloff_low_ms",
    "ms a Low turn's reprojection waits after the last batch, gathering turns into one batch",
    1000.0,
    0.0,
    10_000.0,
);

/// The same for a `Normal` turn, ms — half `Low`'s.
pub static COOLOFF_NORMAL_MS: Tunable = Tunable::new(
    "projection.cooloff_normal_ms",
    "ms a Normal turn's reprojection waits after the last batch, gathering turns into one batch",
    500.0,
    0.0,
    10_000.0,
);

/// The same for a `High` turn, ms — work somebody waits on, so a shorter wait.
pub static COOLOFF_HIGH_MS: Tunable = Tunable::new(
    "projection.cooloff_high_ms",
    "ms a High turn's reprojection waits after the last batch, gathering turns into one batch",
    250.0,
    0.0,
    10_000.0,
);

/// The same for an `Urgent` turn, ms — a person waits on it now, so at 0 it
/// does not wait.
pub static COOLOFF_URGENT_MS: Tunable = Tunable::new(
    "projection.cooloff_urgent_ms",
    "ms an Urgent turn's reprojection waits after the last batch, gathering turns into one batch",
    0.0,
    0.0,
    10_000.0,
);

/// How long after a slot was laid out a decoding turn waits before what its
/// steps bring is laid out again, ms. A layout costs one read of the new
/// sections' heads and one rebuild however many it brings, so what arrives
/// close together shares them; a reprojection waits for none of it.
pub static LAYOUT_REST_MS: Tunable = Tunable::new(
    "projection.layout_rest_ms",
    "ms a decoding turn's slot stands before the sections its steps bring are laid out",
    500.0,
    0.0,
    10_000.0,
);

/// The tokens a decoding turn writes between one reprojection or re-layout of
/// it and the next. Counted in tokens, a turn's memory follows what it writes
/// at one pace however many write beside it: by time alone, a turn beside
/// thirty-one others, writing seven tokens a second, had its range laid out
/// twice as often for each token as one writing by itself (BlackWorld,
/// 2026-12-29).
///
/// 128 costs nothing in what is answered: over a hundred questions twice each,
/// 32 at a time, 41.2% of what they ask for was named with it and without it,
/// in 120 s a question at the median and 148; at 256, 2.5 ± 4.8 points less.
pub static PACE_TOKENS: Tunable = Tunable::new(
    "projection.pace_tokens",
    "tokens a decoding turn writes between one reprojection or re-layout and the next",
    128.0,
    0.0,
    4_096.0,
);

/// The share of its room each kind of memory has at the light level
/// (`ProjectionLevel::Light`). Chosen once at the opening, half the room answers
/// as the whole of it does (40.3% against 40.2%, 73 s a question against 127);
/// a quarter answers 7.1 ± 3.9 points worse than production (BlackWorld,
/// 2026-12-29).
pub static LIGHT_SHARE: Tunable = Tunable::new(
    "projection.light_share",
    "share of its room each kind of memory takes on a turn at the light level",
    0.5,
    0.05,
    1.0,
);

/// How much longer a decoding turn's reprojection and re-layout wait for each
/// other turn that decodes beside it, ms. Every turn's stop the wave they all
/// decode on, and what comes due together is read in one: eight chats at once
/// wrote 17 tok/s each with no wait, 23 with 1,500 ms, 23 with 3,000
/// (BlackWorld, 2026-12-28). A turn beside seven others writes a quarter as
/// fast as one alone, so the wait is no more of its tokens than one alone goes
/// between two reprojections.
pub static CROWD_MS: Tunable = Tunable::new(
    "projection.crowd_ms",
    "ms a turn's reprojection and re-layout wait for each other turn decoding beside it",
    200.0,
    0.0,
    10_000.0,
);

/// The most [`crowd_wait`] comes to.
const CROWD_MOST: Duration = Duration::from_secs(3);

/// What a turn waits for the `others` that decode beside it ([`CROWD_MS`]).
pub fn crowd_wait(others: usize) -> Duration {
    Duration::from_secs_f64(CROWD_MS.get().max(0.0) / 1000.0 * others as f64).min(CROWD_MOST)
}

/// [`LAYOUT_REST_MS`], as a duration.
pub fn layout_rest() -> Duration {
    Duration::from_secs_f64(LAYOUT_REST_MS.get().max(0.0) / 1000.0)
}

/// Whether a turn that has written `written` tokens, `at` of them when it was
/// last reprojected or laid out again, is due another ([`PACE_TOKENS`]): its
/// first at once.
pub fn paced(at: Option<usize>, written: usize) -> bool {
    at.is_none_or(|at| written.saturating_sub(at) >= PACE_TOKENS.get() as usize)
}

/// What a kind has of its `room` at the light level ([`LIGHT_SHARE`]).
pub fn light_room(room: usize) -> usize {
    (room as f64 * LIGHT_SHARE.get()) as usize
}

/// The cool-off of `band`, as a duration.
pub fn cooloff_of(band: DecodePriority) -> Duration {
    let t = match band {
        DecodePriority::Low => &COOLOFF_LOW_MS,
        DecodePriority::Normal => &COOLOFF_NORMAL_MS,
        DecodePriority::High => &COOLOFF_HIGH_MS,
        DecodePriority::Urgent => &COOLOFF_URGENT_MS,
    };
    Duration::from_secs_f64(t.get().max(0.0) / 1000.0)
}

/// Every projection tunable, for the tuning API's listing.
pub static PROJECTION: [&Tunable; 9] = [
    &COOLOFF_PCT,
    &COOLOFF_LOW_MS,
    &COOLOFF_NORMAL_MS,
    &COOLOFF_HIGH_MS,
    &COOLOFF_URGENT_MS,
    &LAYOUT_REST_MS,
    &PACE_TOKENS,
    &LIGHT_SHARE,
    &CROWD_MS,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// **A turn waits for each other beside it, up to a bound**: none alone,
    /// 1.4 s beside seven, 3 s beside any number.
    #[test]
    fn a_turn_waits_for_each_other_beside_it() {
        assert_eq!(crowd_wait(0), Duration::ZERO);
        assert_eq!(crowd_wait(7), Duration::from_millis(1400));
        assert_eq!(crowd_wait(64), Duration::from_secs(3));
    }

    /// **A turn's next layout is due by what it has written**: its first at
    /// once, the next 128 tokens on.
    #[test]
    fn a_turns_next_layout_is_due_by_what_it_has_written() {
        assert!(paced(None, 0));
        assert_eq!(
            [100, 227, 228].map(|written| paced(Some(100), written)),
            [false, false, true]
        );
    }

    /// A kind has half its room at the light level.
    #[test]
    fn a_kind_has_a_share_of_its_room_at_the_light_level() {
        assert_eq!([0, 3, 8_000].map(light_room), [0, 1, 4_000]);
    }

    /// **Each band reads its own cool-off**: 1000, 500, 250 and 0 ms.
    #[test]
    fn each_band_reads_its_own_cooloff() {
        assert_eq!(cooloff_of(DecodePriority::Low), Duration::from_millis(1000));
        assert_eq!(
            cooloff_of(DecodePriority::Normal),
            Duration::from_millis(500)
        );
        assert_eq!(cooloff_of(DecodePriority::High), Duration::from_millis(250));
        assert_eq!(cooloff_of(DecodePriority::Urgent), Duration::ZERO);
    }
}
