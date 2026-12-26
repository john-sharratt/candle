//! Experience's proposals at a reasoning window, by signature
//! (`docs/calibration_experience.md` §4): the window scanned against the
//! stored reasoning windows ([`super::cases`]) with the production scan, on
//! the reasoning-widen thread beside the window's three phases, and the hits
//! the matched reasoning used joined to the files set below what the phases
//! chose.

use super::cases::vote;
use super::table::PROPOSED;
use crate::files::FilesPin;
use crate::projection::belief_files::scan_file_scans;
use crate::projection::{Conversation, Schema, TimelineId};
use crate::provenance::gallery_arena::{BeliefArena, Holder};
use crate::provenance::three_phase::chosen::{readable, working_set_kinds, ChosenSection};
use crate::provenance::ProbeRows;

/// What a window's signature proposed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BySignature {
    /// Stored reasoning windows it was scanned against.
    pub cases: usize,
    /// Sections the matches proposed that `target`'s reader may see and its
    /// set did not hold.
    pub proposed: usize,
    /// Of those, the sections that joined.
    pub joined: usize,
}

impl Conversation {
    /// Scan `window` — a reasoning window of `target`'s turn — against the
    /// stored reasoning windows, and join to `target`'s files set what the
    /// reasoning it resembles used. Nothing for a pinned knowledge base, no
    /// stored windows, or a scan that scored none.
    pub fn propose_by_signature(
        &self,
        schema: &Schema,
        target: TimelineId,
        window: &[ProbeRows],
        arena: &dyn BeliefArena,
    ) -> BySignature {
        let table = self.experience_table();
        let reader = self.read().files_reader(target);
        // A conversation with no reader draws on nobody's.
        let draws_on = |source: TimelineId| reader.as_deref().is_some_and(|r| r.draws_on(source));
        let drawn = table.cases().drawn(&draws_on);
        let cases = drawn.as_ref().unwrap_or(table.cases());
        let mut out = BySignature {
            cases: cases.len(),
            ..BySignature::default()
        };
        let kinds = working_set_kinds(schema);
        let (Some(kind), false) = (kinds.first(), cases.is_empty() || window.is_empty()) else {
            return out;
        };
        let scored = scan_file_scans(
            &cases.scans,
            kind,
            &[window],
            Some(arena),
            Holder::Shared,
            &cases.plans,
        );
        let Some(per_case) = scored.first() else {
            return out;
        };
        let raw: Vec<f32> = per_case
            .iter()
            .map(|(f, _)| f.first().copied().unwrap_or(0.0))
            .collect();
        let voted = vote(&raw, &cases.used, |s| table.pointers(s, &draws_on));
        let proposed: Vec<ChosenSection> = {
            let read = self.read();
            let Some(set) = read.files_set_of(target) else {
                return out;
            };
            if set.pin != FilesPin::Free {
                return out;
            }
            voted
                .into_iter()
                .filter(|(s, _)| !set.members.contains_key(s) && !set.evicted.contains(s))
                .filter_map(|(s, _)| {
                    let t = table.target(s)?;
                    (!set.withheld.contains(&t.file) && readable(reader.as_deref(), &t.path))
                        .then_some((s, t.file, t.kind))
                })
                .take(PROPOSED)
                .collect()
        };
        out.proposed = proposed.len();
        if !proposed.is_empty() {
            out.joined = self.update(|s| s.files_propose(target, &proposed)).len();
        }
        out
    }
}
