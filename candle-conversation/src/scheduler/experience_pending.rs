//! A slot's pending experience records (`docs/calibration_experience.md`
//! §2.1): taken at the turn's three-phase points — on the scheduler thread for
//! the first reading, on the reasoning-widen thread for a window — marked used
//! as decode steps read their sections or a tool's read places them, and taken
//! whole at the turn's seal.

use std::sync::{Arc, Mutex, PoisonError};

use crate::files::SectionKey;
use crate::projection::ExperienceRecord;

/// The records a slot's turn has taken so far, shared with the threads that
/// take them.
#[derive(Clone, Debug, Default)]
pub(crate) struct PendingExperience(Arc<Mutex<Vec<ExperienceRecord>>>);

impl PendingExperience {
    /// Add a record taken now.
    pub(crate) fn push(&self, record: ExperienceRecord) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(record);
    }

    /// Mark every one of `sections` used in each pending record that ranked it.
    pub(crate) fn mark_used(&self, sections: impl IntoIterator<Item = SectionKey>) {
        let mut records = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if records.is_empty() {
            return;
        }
        for s in sections {
            for r in records.iter_mut() {
                r.mark_used(s);
            }
        }
    }

    /// Every pending record, in the order taken, leaving none.
    pub(crate) fn take(&self) -> Vec<ExperienceRecord> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{SpanPart, WindowSpan};

    /// **Records taken on two threads are marked and taken together**, in
    /// the order taken; a take leaves none.
    #[test]
    fn records_are_marked_and_taken_whole() {
        let pending = PendingExperience::default();
        let window = WindowSpan {
            part: SpanPart::Decoded,
            start: 0,
            end: 64,
        };
        pending.push(ExperienceRecord::pending(
            window,
            &[(SectionKey(1), 0.5)],
            &[],
        ));
        let shared = pending.clone();
        std::thread::spawn(move || {
            shared.push(ExperienceRecord::pending(
                window,
                &[(SectionKey(2), 0.4)],
                &[],
            ))
        })
        .join()
        .unwrap();
        pending.mark_used([SectionKey(2)]);
        let taken = pending.take();
        assert_eq!(taken.len(), 2);
        assert!(!taken[0].any_used() && taken[1].any_used());
        assert!(pending.take().is_empty());
    }
}
