//! How far the reading adapter's pass has got, for the status and its
//! progress bar (`docs/kv_reading_adapter.md` §8.1): the pairs drawn of those
//! the pass sets out to draw. A member fitting nothing reports none, and the
//! bar is not shown.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

/// The pass's progress, as the status reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PassProgress {
    /// Pairs drawn and summed.
    pub done: u64,
    /// Pairs the pass draws in all.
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

    /// A pass began, to draw `total` pairs.
    pub fn began(&self, total: u64) {
        self.done.store(0, Ordering::Relaxed);
        self.total.store(total, Ordering::Relaxed);
    }

    /// A pair was drawn, summed or failed: either way it is spent.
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

    /// **A pass shows its pairs drawn of its total**, and none before it
    /// begins or after it ends.
    #[test]
    fn a_pass_shows_its_pairs_drawn() {
        let p = Progress::new();
        assert_eq!(p.snapshot(), None);
        p.began(200);
        p.drew();
        p.drew();
        assert_eq!(
            p.snapshot(),
            Some(PassProgress {
                done: 2,
                total: 200
            })
        );
        p.ended();
        assert_eq!(p.snapshot(), None);
    }
}
