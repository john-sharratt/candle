//! What wakes the calibration runs (`docs/calibration_experience.md` §2): a
//! section ranked, since a section's runs wait for its rank. The runs' one
//! task sleeps on it between passes, so a ranked section runs behind its rank
//! and nothing polls the substrate while nothing is owed.

use std::time::Duration;

use super::super::wake::Wake;

/// Whether runs may be owed since the runs last looked.
static RUNS: Wake = Wake::new();

/// Runs may be owed: wake the runs' task if it sleeps.
pub(crate) fn owed() {
    RUNS.owe();
}

/// Wait until runs may be owed or `timeout` passes; `true`, and the debt
/// taken, when they may.
pub(crate) fn wait(timeout: Duration) -> bool {
    RUNS.wait(timeout)
}
