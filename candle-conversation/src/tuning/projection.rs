//! The projection's tunables: how reprojections gather into batches
//! (`docs/reprojection_batching.md`).

use std::time::Duration;

use super::Tunable;

/// The share of the last reprojection batch's time the next one waits after
/// it ended, so the turns that come due meanwhile run in one batch. At 0 each
/// step's reprojections run as they come due.
pub static COOLOFF_PCT: Tunable = Tunable::new(
    "projection.cooloff_pct",
    "share of the last reprojection batch's time the next waits, gathering turns into one batch",
    0.5,
    0.0,
    20.0,
);

/// The least a projection batch waits after the last, ms — what lets a batch
/// gather when the batches are short, and a share of their time is shorter
/// than the gap between two turns coming due. Turns come due a decode step at
/// a time, one or two a step, and a step runs ~250 ms on BlackWorld under
/// calibration (2026-11-29), so a window that gathers spans steps: 500 ms is
/// two.
pub static COOLOFF_MIN_MS: Tunable = Tunable::new(
    "projection.cooloff_min_ms",
    "least ms a projection batch waits after the last, gathering turns into one batch",
    500.0,
    0.0,
    10_000.0,
);

/// The most a turn's first reprojection, or an opening stopped at a boundary,
/// waits for a batch, ms. Its reasoning decodes on the opening projection
/// until the first lands, and a held opening makes no progress while it
/// waits, so they wait less than the rest — at 0, not at all.
pub static COOLOFF_FIRST_MS: Tunable = Tunable::new(
    "projection.cooloff_first_ms",
    "most ms a turn's first reprojection or a held opening waits for a batch",
    0.0,
    0.0,
    10_000.0,
);

/// The cool-off's floor as a duration.
pub fn cooloff_floor() -> Duration {
    ms(&COOLOFF_MIN_MS)
}

/// The most a first reprojection or held opening waits, as a duration.
pub fn cooloff_first() -> Duration {
    ms(&COOLOFF_FIRST_MS)
}

fn ms(t: &Tunable) -> Duration {
    Duration::from_secs_f64(t.get().max(0.0) / 1000.0)
}

/// Every projection tunable, for the tuning API's listing.
pub static PROJECTION: [&Tunable; 3] = [&COOLOFF_PCT, &COOLOFF_MIN_MS, &COOLOFF_FIRST_MS];
