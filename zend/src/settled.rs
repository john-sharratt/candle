//! Whether the memory is settled: everything sealed and calibrated — the state
//! a measurement of retrieval needs the member in before it asks anything
//! (`zend/examples/dependency_battery`).
//!
//! Two things drain after a deploy or a moved branch, and each is counted
//! where it runs:
//!
//! - the ingest backlog — files sealed and calibrated by the sweep
//!   running ([`crate::ingest_backlog`]);
//! - calibrations owed — units a calibration pass set out to calibrate, a
//!   failed one included, that no pass has committed since
//!   ([`crate::calibrate::owed`]); a unit no pass can calibrate yet is
//!   reported apart and not waited on.
//!
//! **Empty is not done until something has counted.** At boot every count is
//! empty because nothing has run: the daemon is loading, and the first ingest
//! pass — which registers the backlog — has not begun. So the verdict also
//! waits for the load to end and for that first pass to finish
//! ([`crate::ingest_worker::first_pass_done`]).
//!
//! The verdict is `settled` only when all of it is done, and names what it
//! waits on otherwise. It reads counters and flags and nothing else, so
//! `/v1/status` answers it at once.

use serde::Serialize;

use crate::ingest_backlog::BacklogSnapshot;

/// The verdict, and what it waits on when it is not settled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Settled {
    pub settled: bool,
    pub waiting_on: Vec<String>,
}

/// What the verdict is made of.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Drains<'a> {
    /// The daemon is still loading.
    pub loading: bool,
    /// The process's first ingest pass has finished.
    pub first_pass_done: bool,
    pub backlog: Option<&'a BacklogSnapshot>,
    pub calibration_owed: usize,
}

/// The verdict from what drains.
pub fn settled(d: &Drains<'_>) -> Settled {
    let mut waiting_on = Vec::new();
    if d.loading {
        waiting_on.push("loading".to_string());
    }
    if !d.first_pass_done {
        waiting_on.push("the first ingest pass".to_string());
    }
    if let Some(b) = d.backlog {
        waiting_on.push(format!(
            "ingest: {} of {} done ({} calibrating)",
            b.processed, b.total, b.calibrating
        ));
    }
    if d.calibration_owed > 0 {
        waiting_on.push(format!("calibration: {} owed", d.calibration_owed));
    }
    Settled {
        settled: waiting_on.is_empty(),
        waiting_on,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A member past its load and its first pass, with nothing draining.
    fn done<'a>() -> Drains<'a> {
        Drains {
            first_pass_done: true,
            ..Drains::default()
        }
    }

    /// **Settled only when every drain is empty**, and every one still
    /// draining is named.
    #[test]
    fn settled_only_when_everything_has_drained() {
        assert_eq!(
            settled(&done()),
            Settled {
                settled: true,
                waiting_on: vec![],
            }
        );
        let b = BacklogSnapshot {
            processed: 3,
            total: 10,
            last_item: None,
            calibrating: 4,
        };
        assert_eq!(
            settled(&Drains {
                backlog: Some(&b),
                calibration_owed: 2,
                ..done()
            }),
            Settled {
                settled: false,
                waiting_on: vec![
                    "ingest: 3 of 10 done (4 calibrating)".to_string(),
                    "calibration: 2 owed".to_string(),
                ],
            }
        );
        assert!(
            !settled(&Drains {
                calibration_owed: 1,
                ..done()
            })
            .settled,
            "a failed calibration alone"
        );
    }

    /// **Empty counts at boot are not settled**: a member still loading, or
    /// whose first pass has not finished, has counted nothing yet.
    #[test]
    fn nothing_counted_yet_is_not_settled() {
        assert_eq!(
            settled(&Drains::default()).waiting_on,
            vec!["the first ingest pass".to_string()]
        );
        assert_eq!(
            settled(&Drains {
                loading: true,
                ..Drains::default()
            })
            .waiting_on,
            vec!["loading".to_string(), "the first ingest pass".to_string()]
        );
    }
}
