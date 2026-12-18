//! When the calibration runs go (`docs/calibration_experience.md` §3): in a
//! phase of their own, behind the ingest. A run carries the whole knowledge
//! base in its view, so a wave of them decoding beside the calibration
//! sweep takes the member's forwards from the sweep: on BlackWorld
//! (2026-12-17) ~41 runs held ~134k-token views, a decode forward attended
//! ~5.5M tokens, and a file's calibration draft took 13–20 minutes against
//! 1–3 without them. So the runs wait until the member's memory is settled
//! ([`crate::settled`]): its first pass done, nothing left to read or
//! calibrate, no calibration owed. A run already begun waits with them and
//! goes on with its next round when the phase opens.
//!
//! **The phase is closed** ([`PHASE_OPEN`]): no run goes, and every other
//! phase goes without them. Settled behind a full calibration on BlackWorld
//! (2026-12-19), the runs owed ~37,000 — two a grounded section — at ~140 an
//! hour with twenty in flight, about eleven days with the card full, and a
//! person's turn beside them waited 13 s for its first token and decoded at
//! 5–10 tokens a second, every decode forward attending ~2.4M tokens of the
//! runs' views. The phase opens again once a run costs a fraction of that.

use crate::calibrate::owed as calibration_owed;
use crate::ingest_backlog::{self, BacklogSnapshot};
use crate::ingest_worker::first_pass_done;
use crate::settled::{settled, Drains};

/// Whether the runs' phase is open at all.
pub const PHASE_OPEN: bool = false;

/// Whether the runs may take a wave: the phase is `open` and the ingest has
/// drained — `first_pass` done, no `backlog`, nothing `owed`.
pub fn runs_may_go(
    open: bool,
    first_pass: bool,
    backlog: Option<&BacklogSnapshot>,
    owed: usize,
) -> bool {
    open && settled(&Drains {
        loading: false,
        first_pass_done: first_pass,
        backlog,
        calibration_owed: owed,
    })
    .settled
}

/// [`runs_may_go`], read from this member's counters.
pub fn runs_may_go_now() -> bool {
    runs_may_go(
        PHASE_OPEN,
        first_pass_done(),
        ingest_backlog::snapshot().as_ref(),
        calibration_owed::global().total(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backlog(calibrating: u64) -> BacklogSnapshot {
        BacklogSnapshot {
            processed: 2127,
            total: 10821,
            last_item: None,
            calibrating,
        }
    }

    /// **The runs go only once the ingest has drained**, and never while the
    /// phase is closed.
    #[test]
    fn the_runs_go_once_the_ingest_has_drained() {
        assert!(runs_may_go(true, true, None, 0));
        assert!(!runs_may_go(false, true, None, 0), "the phase closed");
        assert!(!runs_may_go_now() || PHASE_OPEN);
    }

    /// **Any part of the ingest still draining holds them**: a first pass
    /// not finished, files left to read or calibrate, calibrations owed.
    #[test]
    fn the_runs_wait_while_any_of_the_ingest_drains() {
        assert!(!runs_may_go(true, false, None, 0), "the first pass");
        assert!(
            !runs_may_go(true, true, Some(&backlog(8694)), 0),
            "files calibrating"
        );
        assert!(
            !runs_may_go(true, true, Some(&backlog(0)), 0),
            "files reading"
        );
        assert!(!runs_may_go(true, true, None, 14591), "calibrations owed");
    }
}
