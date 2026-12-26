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

/// [`LAYOUT_REST_MS`], as a duration.
pub fn layout_rest() -> Duration {
    Duration::from_secs_f64(LAYOUT_REST_MS.get().max(0.0) / 1000.0)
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
pub static PROJECTION: [&Tunable; 6] = [
    &COOLOFF_PCT,
    &COOLOFF_LOW_MS,
    &COOLOFF_NORMAL_MS,
    &COOLOFF_HIGH_MS,
    &COOLOFF_URGENT_MS,
    &LAYOUT_REST_MS,
];

#[cfg(test)]
mod tests {
    use super::*;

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
