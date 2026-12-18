//! How far the calibration runs have got, for the status and its progress bar
//! (`docs/calibration_experience.md` §3).
//!
//! **Counted apart from the ingest's backlog.** The runs go only once the
//! ingest has drained ([`super::phase`]), and a drained ingest is one whose
//! backlog is empty — so runs counted there would hold their own phase shut.
//! Each wave lists every run owed; that count is what is left, and every run
//! marked finished since this process began is what is done. A member whose
//! runs owe nothing, or which has listed none, reports no progress, and the
//! bar is not shown.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

/// The runs' progress, as the status reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RunProgress {
    /// Runs finished since this process began.
    pub done: u64,
    /// Runs owed when the last wave was listed, less those finished since.
    pub owed: u64,
}

/// The runs' counts.
#[derive(Debug, Default)]
pub struct Progress {
    done: AtomicU64,
    owed: AtomicU64,
}

impl Progress {
    pub const fn new() -> Self {
        Self {
            done: AtomicU64::new(0),
            owed: AtomicU64::new(0),
        }
    }

    /// A wave was listed with `owed` runs owed.
    pub fn listed(&self, owed: u64) {
        self.owed.store(owed, Ordering::Relaxed);
    }

    /// A run was marked finished.
    pub fn finished(&self) {
        self.done.fetch_add(1, Ordering::Relaxed);
        let _ = self
            .owed
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    }

    /// The progress, `None` while nothing is owed.
    pub fn snapshot(&self) -> Option<RunProgress> {
        let owed = self.owed.load(Ordering::Relaxed);
        (owed > 0).then(|| RunProgress {
            done: self.done.load(Ordering::Relaxed),
            owed,
        })
    }
}

static GLOBAL: Progress = Progress::new();

/// This process's runs.
pub fn global() -> &'static Progress {
    &GLOBAL
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A wave's listing is what is left, and each run finished moves one
    /// from left to done**; nothing owed is no progress.
    #[test]
    fn a_finished_run_moves_from_owed_to_done() {
        let p = Progress::new();
        assert_eq!(p.snapshot(), None);
        p.listed(3);
        p.finished();
        assert_eq!(p.snapshot(), Some(RunProgress { done: 1, owed: 2 }));
        p.listed(5);
        assert_eq!(p.snapshot(), Some(RunProgress { done: 1, owed: 5 }));
        for _ in 0..5 {
            p.finished();
        }
        assert_eq!(p.snapshot(), None, "all owed are done");
        p.finished();
        p.listed(1);
        assert_eq!(p.snapshot(), Some(RunProgress { done: 7, owed: 1 }));
    }
}
