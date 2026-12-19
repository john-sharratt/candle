//! When the reading adapter's pass goes (`docs/kv_reading_adapter.md` §8.1):
//! once the question calibration has drained. Its pairs are prefills of the
//! knowledge base under a reader text — sealed and fresh — and every one of
//! them reads what the calibration has sealed, so a pass run beside the
//! calibration would fit against sections still being placed.

use crate::calibrate::owed as calibration_owed;
use crate::ingest_backlog::{self, BacklogSnapshot};
use crate::ingest_worker::first_pass_done;
use crate::settled::{settled, Drains};

/// Whether the pass may go: the first pass done, no backlog, nothing owed.
pub fn pass_may_go(first_pass: bool, backlog: Option<&BacklogSnapshot>, owed: usize) -> bool {
    settled(&Drains {
        loading: false,
        first_pass_done: first_pass,
        backlog,
        calibration_owed: owed,
    })
    .settled
}

/// [`pass_may_go`], read from this member's counters.
pub fn pass_may_go_now() -> bool {
    pass_may_go(
        first_pass_done(),
        ingest_backlog::snapshot().as_ref(),
        calibration_owed::global().total(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The pass goes once the calibration has drained**, and waits while
    /// any of it drains.
    #[test]
    fn the_pass_goes_once_the_calibration_has_drained() {
        assert!(pass_may_go(true, None, 0));
        assert!(!pass_may_go(false, None, 0), "the first pass");
        assert!(!pass_may_go(true, None, 12), "calibrations owed");
        let reading = BacklogSnapshot {
            processed: 3,
            total: 9,
            last_item: None,
            calibrating: 0,
        };
        assert!(!pass_may_go(true, Some(&reading), 0), "files reading");
    }
}
