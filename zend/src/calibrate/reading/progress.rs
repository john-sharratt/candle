//! How far the reading calibration's pass has got, for the status and its
//! progress bar (`docs/kv_placed_unmask.md` §12): the draws made of those the
//! pass sets out to make. A member fitting nothing reports none, and the bar
//! is not shown.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

/// The pass's progress, as the status reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PassProgress {
    /// Draws made and summed.
    pub done: u64,
    /// Draws the pass makes in all.
    pub total: u64,
}

/// The pass's counts.
#[derive(Debug, Default)]
pub struct Progress {
    done: AtomicU64,
    total: AtomicU64,
}

impl Progress {
    pub const fn new() -> Self {
        Self {
            done: AtomicU64::new(0),
            total: AtomicU64::new(0),
        }
    }

    /// A pass began, to make `total` draws.
    pub fn began(&self, total: u64) {
        self.done.store(0, Ordering::Relaxed);
        self.total.store(total, Ordering::Relaxed);
    }

    /// A draw was made, summed or failed: either way it is spent.
    pub fn drew(&self) {
        self.done.fetch_add(1, Ordering::Relaxed);
    }

    /// The pass ended, stored or not.
    pub fn ended(&self) {
        self.total.store(0, Ordering::Relaxed);
        self.done.store(0, Ordering::Relaxed);
    }

    /// The progress, `None` while no pass runs.
    pub fn snapshot(&self) -> Option<PassProgress> {
        let total = self.total.load(Ordering::Relaxed);
        (total > 0).then(|| PassProgress {
            done: self.done.load(Ordering::Relaxed).min(total),
            total,
        })
    }
}

static GLOBAL: Progress = Progress::new();

/// This process's pass.
pub fn global() -> &'static Progress {
    &GLOBAL
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A pass shows its draws made of its total**, and none before it
    /// begins or after it ends.
    #[test]
    fn a_pass_shows_its_draws_made() {
        let p = Progress::new();
        assert_eq!(p.snapshot(), None);
        p.began(48);
        p.drew();
        p.drew();
        assert_eq!(p.snapshot(), Some(PassProgress { done: 2, total: 48 }));
        p.ended();
        assert_eq!(p.snapshot(), None);
    }
}
