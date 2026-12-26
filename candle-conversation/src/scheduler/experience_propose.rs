//! Experience's proposals at a reprojection (`docs/calibration_experience.md`
//! §4): the sections the slot reads hardest look the experience table up, and
//! what reasoning standing there went on to use joins the files set below
//! what the three phases chose. A host lookup, no launch, so it runs at every
//! reprojection; residency and step admission decide what is placed.

use std::time::Instant;

use super::*;
use crate::files::experience_table::{weighted_reading, PROPOSED};
use crate::files::FilesPin;
use crate::provenance::three_phase::chosen::{readable, ChosenSection};

impl Scheduler {
    /// Propose what experience says `policy`'s target's reasoning uses next,
    /// from where it stands now. Nothing for a pinned knowledge base, a set
    /// that reads nothing yet, or an empty table.
    pub(super) fn propose_by_experience(&mut self, view: SequenceId, policy: &ReprojectionPolicy) {
        let table = policy.substrate.experience_table();
        if table.records() == 0 {
            return;
        }
        let t = Instant::now();
        let target = policy.target.timeline;
        let read = policy.substrate.read();
        let Some(set) = read.files_set_of(target) else {
            return;
        };
        if set.pin != FilesPin::Free {
            return;
        }
        let reading = weighted_reading(set);
        if reading.is_empty() {
            return;
        }
        let reader = read.files_reader(target);
        let proposed: Vec<ChosenSection> = table
            .propose(
                &reading,
                |s| set.members.contains_key(&s) || set.evicted.contains(&s),
                &|source| reader.as_deref().is_some_and(|r| r.draws_on(source)),
                PROPOSED,
            )
            .into_iter()
            .filter(|(_, t, _)| {
                !set.withheld.contains(&t.file) && readable(reader.as_deref(), &t.path)
            })
            .map(|(s, t, _)| (s, t.file, t.kind))
            .collect();
        drop(read);
        if proposed.is_empty() {
            return;
        }
        let joined = policy
            .substrate
            .update(|s| s.files_propose(target, &proposed));
        tracing::info!(
            target: "candle_conversation::provenance",
            way = "table",
            view = view.0,
            reading = reading.len(),
            records = table.records(),
            proposed = proposed.len(),
            joined = joined.len(),
            us = t.elapsed().as_micros() as u64,
            "experience proposed sections",
        );
    }
}
