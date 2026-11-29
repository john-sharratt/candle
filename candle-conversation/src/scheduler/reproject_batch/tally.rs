//! How batched a telemetry window's reprojections were: the batches, the
//! reprojections they carried and the largest, and the launches the scans
//! asked for against those the arena ran. Written into the window's
//! `projection` phase row (`n` batches, `tok` reprojections, `seq` the
//! largest) and its `scan` row (`tok` launches asked, `n` run).

use super::Served;

/// See the module documentation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(in crate::scheduler) struct BatchTally {
    pub(in crate::scheduler) batches: u64,
    pub(in crate::scheduler) reprojections: u64,
    pub(in crate::scheduler) largest: u64,
    pub(in crate::scheduler) launches_asked: u64,
    pub(in crate::scheduler) launches_run: u64,
}

impl BatchTally {
    /// A batch of `reprojections`, its launches served as `served`.
    pub(in crate::scheduler) fn note(&mut self, reprojections: usize, served: Served) {
        self.batches += 1;
        self.reprojections += reprojections as u64;
        self.largest = self.largest.max(reprojections as u64);
        self.launches_asked += served.asked as u64;
        self.launches_run += served.run as u64;
    }

    /// The window's tally, leaving an empty one for the next.
    pub(in crate::scheduler) fn take(&mut self) -> Self {
        std::mem::take(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A window counts its batches, what they carried and the largest, and
    /// the launches asked against those run.**
    #[test]
    fn a_window_counts_its_batches() {
        let mut t = BatchTally::default();
        t.note(3, Served { asked: 12, run: 5 });
        t.note(7, Served { asked: 30, run: 9 });
        assert_eq!(
            t.take(),
            BatchTally {
                batches: 2,
                reprojections: 10,
                largest: 7,
                launches_asked: 42,
                launches_run: 14,
            }
        );
        assert_eq!(t, BatchTally::default(), "taken, the window starts empty");
    }
}
