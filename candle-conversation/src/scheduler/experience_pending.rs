//! A slot's pending experience records (`docs/calibration_experience.md`
//! §2.1): taken at the turn's three-phase points — on the scheduler thread for
//! the first reading, on the reasoning-widen thread for a window — marked used
//! as decode steps read their sections, a tool's read places them or a
//! reprojection finds them placed, and taken whole at the turn's seal.
//!
//! **A record belongs to the turn it was taken in.** A window's phases run on
//! their own thread, and the turn can end while they do: each take ends a turn
//! ([`Turn`]), and a record whose turn has ended is dropped, not handed to the
//! next turn, whose tokens its span does not name.

use std::sync::{Arc, Mutex, PoisonError};

use crate::files::SectionKey;
use crate::projection::ExperienceRecord;

/// A turn of the slot's, as a window taken in it names it: how many takes had
/// ended turns before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Turn(u64);

#[derive(Debug, Default)]
struct Pending {
    turn: u64,
    records: Vec<ExperienceRecord>,
}

/// The records a slot's turn has taken so far, shared with the threads that
/// take them.
#[derive(Clone, Debug, Default)]
pub(crate) struct PendingExperience(Arc<Mutex<Pending>>);

impl PendingExperience {
    fn lock(&self) -> std::sync::MutexGuard<'_, Pending> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The turn records taken now belong to.
    pub(crate) fn turn(&self) -> Turn {
        Turn(self.lock().turn)
    }

    /// Add a record taken now, in the current turn.
    pub(crate) fn push(&self, record: ExperienceRecord) {
        self.lock().records.push(record);
    }

    /// Add a record taken in `turn`; dropped when that turn has ended.
    pub(crate) fn push_in(&self, turn: Turn, record: ExperienceRecord) {
        let mut pending = self.lock();
        if pending.turn == turn.0 {
            pending.records.push(record);
        }
    }

    /// Mark every one of `sections` used in each pending record that ranked it.
    pub(crate) fn mark_used(&self, sections: impl IntoIterator<Item = SectionKey>) {
        let mut pending = self.lock();
        if pending.records.is_empty() {
            return;
        }
        for s in sections {
            for r in pending.records.iter_mut() {
                r.mark_used(s);
            }
        }
    }

    /// Every pending record, in the order taken, leaving none, and the turn
    /// ended.
    pub(crate) fn take(&self) -> Vec<ExperienceRecord> {
        let mut pending = self.lock();
        pending.turn += 1;
        std::mem::take(&mut pending.records)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{SpanPart, WindowSpan};

    fn record(section: u64) -> ExperienceRecord {
        let window = WindowSpan {
            part: SpanPart::Decoded,
            start: 0,
            end: 64,
        };
        ExperienceRecord::pending(window, &[(SectionKey(section), 0.5)], &[])
    }

    /// **Records taken on two threads are marked and taken together**, in
    /// the order taken; a take leaves none.
    #[test]
    fn records_are_marked_and_taken_whole() {
        let pending = PendingExperience::default();
        pending.push(record(1));
        let shared = pending.clone();
        let turn = pending.turn();
        std::thread::spawn(move || shared.push_in(turn, record(2)))
            .join()
            .unwrap();
        pending.mark_used([SectionKey(2)]);
        let taken = pending.take();
        assert_eq!(taken.len(), 2);
        assert_eq!(
            taken.iter().map(|r| r.used().count()).collect::<Vec<_>>(),
            [0, 1]
        );
        assert!(pending.take().is_empty());
    }

    /// **A window's record whose turn ended while it ran is dropped**, not
    /// handed to the next turn.
    #[test]
    fn a_late_window_is_not_the_next_turns() {
        let pending = PendingExperience::default();
        let turn = pending.turn();
        assert!(pending.take().is_empty());
        pending.push_in(turn, record(1));
        assert!(pending.take().is_empty());
        let now = pending.turn();
        pending.push_in(now, record(2));
        assert_eq!(pending.take().len(), 1);
    }
}
