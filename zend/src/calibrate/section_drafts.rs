//! The draft places a file's sections take, one section's draft at a time.
//!
//! A draft forks from its file's whole reading, so drafts are held to
//! `calibrate.draft_width`. The section's thinking, exemplars and seal carry
//! only the system prompt and a question, so they hold no draft place
//! (`permits`, `tuning`): each section takes a place for its draft and hands
//! it back as the draft returns. Held across a whole file — every section's
//! draft, thinking and seal — a place stood idle through the thinking, two
//! to three times the draft's own time, and of the 24 places some 8–10
//! drafted while files queued minutes for the rest (BlackWorld, 2026-12-17).
//!
//! The first section drafts in the place its worker waited for before taking
//! the file's lease, so a member leases no more files than it can start; each
//! later section waits for a place afresh.

use std::time::Instant;

use super::permits::{Permit, Permits};
use super::stage::{self, Stage};

/// The draft places of one file's sections, taken in turn.
pub struct SectionDrafts<'a> {
    gate: &'a Permits,
    /// The place the file's worker waited for, and how long, for its first
    /// section.
    first: Option<(Permit<'a>, u64)>,
}

impl<'a> SectionDrafts<'a> {
    /// The places from `gate`, the first section's being `first`, waited for
    /// for its milliseconds.
    pub fn new(gate: &'a Permits, first: (Permit<'a>, u64)) -> Self {
        SectionDrafts {
            gate,
            first: Some(first),
        }
    }

    /// The place for the next section's draft, named `subject` while it is
    /// waited for, and how long it was waited for in milliseconds. The
    /// caller hands it back by dropping it once the draft returns.
    pub fn next(&mut self, subject: &str) -> (Permit<'a>, u64) {
        if let Some(first) = self.first.take() {
            return first;
        }
        stage::at(Stage::Permit, subject);
        let t = Instant::now();
        let place = self.gate.acquire();
        (place, t.elapsed().as_millis() as u64)
    }
}

#[cfg(test)]
mod tests {
    use candle_conversation::tuning::Tunable;

    use super::*;

    /// A width of its own, so no test moves another's.
    fn width(n: usize) -> &'static Tunable {
        Box::leak(Box::new(Tunable::new(
            "test.section_drafts",
            "",
            n as f64,
            0.0,
            1024.0,
        )))
    }

    /// **The first section drafts in the place its worker waited for**, with
    /// that wait, and takes no second place.
    #[test]
    fn the_first_section_drafts_in_the_workers_place() {
        let gate = Permits::new(width(2));
        let mut drafts = SectionDrafts::new(&gate, (gate.acquire(), 575_000));
        let (place, waited) = drafts.next("a.rs");
        assert_eq!((waited, gate.held()), (575_000, 1));
        drop(place);
        assert_eq!(gate.held(), 0);
    }

    /// **A section's thinking holds no draft place**: the place goes back as
    /// the draft returns, so another file's draft takes it while this one
    /// thinks, and the next section waits for a place afresh.
    #[test]
    fn a_sections_thinking_holds_no_draft_place() {
        let gate = Permits::new(width(1));
        let mut drafts = SectionDrafts::new(&gate, (gate.acquire(), 0));
        let place = drafts.next("a.rs");
        assert_eq!(gate.available(), 0, "drafting: the place is held");
        drop(place);
        assert_eq!(gate.available(), 1, "thinking: the place is free");
        let other_file = gate.acquire();
        std::thread::scope(|s| {
            let second = s.spawn(|| {
                let (place, _) = drafts.next("a.rs");
                let held = gate.held();
                drop(place);
                held
            });
            drop(other_file);
            assert_eq!(second.join().unwrap(), 1, "the next section waited for it");
        });
        assert_eq!(gate.held(), 0);
    }
}
