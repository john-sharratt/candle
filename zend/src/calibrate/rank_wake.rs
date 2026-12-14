//! What wakes the calibration ranking (`docs/calibration_ranking.md` §3): a
//! section's calibration sealed, or an ingest pass beginning or ending. The
//! ranking's one thread sleeps on it between runs, so a sealed section is
//! ranked behind its seal rather than at the end of its pass, and nothing
//! polls the substrate while there is nothing to rank.

use std::time::Duration;

use super::wake::Wake;

/// Whether a ranking is owed since the ranking last looked.
static RANKING: Wake = Wake::new();

/// Ranking is owed: wake the ranking's thread if it sleeps.
pub(crate) fn owed() {
    RANKING.owe();
}

/// Wait until a ranking is owed or `timeout` passes; `true`, and the debt
/// taken, when one is.
pub(crate) fn wait(timeout: Duration) -> bool {
    RANKING.wait(timeout)
}
