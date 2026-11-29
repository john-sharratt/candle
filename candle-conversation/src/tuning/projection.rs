//! The projection's tunables: how reprojections gather into batches
//! (`docs/reprojection_batching.md`).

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

/// Every projection tunable, for the tuning API's listing.
pub static PROJECTION: [&Tunable; 1] = [&COOLOFF_PCT];
