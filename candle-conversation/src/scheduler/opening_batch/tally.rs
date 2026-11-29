//! How batched a telemetry window's opening projections were: the batches, the
//! openings they projected and the largest. Written into the window's
//! `opening` phase row (`n` batches, `tok` openings, `seq` the largest); their
//! time is the projection band's.

/// See the module documentation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(in crate::scheduler) struct OpeningTally {
    pub(in crate::scheduler) batches: u64,
    pub(in crate::scheduler) openings: u64,
    pub(in crate::scheduler) largest: u64,
}

impl OpeningTally {
    /// A batch of `openings` projected.
    pub(in crate::scheduler) fn note_openings(&mut self, openings: usize) {
        self.batches += 1;
        self.openings += openings as u64;
        self.largest = self.largest.max(openings as u64);
    }

    /// The window's tally, leaving an empty one for the next.
    pub(in crate::scheduler) fn take(&mut self) -> Self {
        std::mem::take(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A window counts its opening batches, what they projected and the
    /// largest.**
    #[test]
    fn a_window_counts_its_opening_batches() {
        let mut t = OpeningTally::default();
        t.note_openings(4);
        t.note_openings(9);
        assert_eq!(
            t.take(),
            OpeningTally {
                batches: 2,
                openings: 13,
                largest: 9,
            }
        );
        assert_eq!(t, OpeningTally::default());
    }
}
