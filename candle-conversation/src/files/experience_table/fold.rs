//! Folding the records into the experience table: each turn's records, read
//! off its persisted projection events, folded in once, and the table
//! published whole as the next snapshot (`docs/calibration_experience.md` §3,
//! §4). A reprojection reads the snapshot standing; a fold in progress
//! changes nothing it reads.

use std::collections::HashMap;
use std::sync::{Arc, PoisonError};

use super::cases::record_case;
use super::table::{ExperienceTable, Target};
use crate::files::SectionKey;
use crate::persistence::content_hash::turn_stream_id;
use crate::projection::{decode_events, Conversation, Schema, TimelineId};
use crate::provenance::three_phase::chosen::{holding_kind, working_set_kinds};

/// What a fold did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Folded {
    /// Turns read for the first time.
    pub turns: usize,
    /// Records in them.
    pub records: usize,
    /// Of those, reasoning windows a live window can match by signature.
    pub cases: usize,
    /// Records the table now counts: those that taught it something.
    pub table: u64,
}

impl Conversation {
    /// The experience table as last folded.
    pub fn experience_table(&self) -> Arc<ExperienceTable> {
        self.experience.load_full()
    }

    /// Fold the records of every turn of `timelines` not yet folded into the
    /// table, each target resolved against the knowledge base `schema`'s kinds
    /// hold, and publish the result. A turn whose events are not persisted yet
    /// is read again at the next fold. One fold at a time.
    pub fn fold_experience(&self, schema: &Schema, timelines: &[TimelineId]) -> Folded {
        let _one = self
            .experience_fold
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut table = ExperienceTable::clone(&self.experience.load());
        let kinds = working_set_kinds(schema);
        let mut targets: HashMap<SectionKey, Target> = HashMap::new();
        for record in self.files_records() {
            let Some(kind) = holding_kind(&kinds, &record) else {
                continue;
            };
            let path: Arc<str> = Arc::from(record.path.as_str());
            for i in 0..record.chunks.len() {
                targets.insert(
                    record.section_key(i),
                    Target {
                        file: record.key(),
                        kind,
                        path: Arc::clone(&path),
                    },
                );
            }
        }
        let mut folded = Folded::default();
        let mut cases = Vec::new();
        let first_case = table.cases.len() as u64 + 1;
        let read = self.read();
        for &timeline in timelines {
            let indices: Vec<_> = read.turn_indices(timeline).collect();
            for index in indices {
                let stream = turn_stream_id(timeline.raw(), index.0).0;
                if table.has_folded(stream) {
                    continue;
                }
                let Ok(Some(blob)) = read.projection_events_blob(timeline, index) else {
                    continue;
                };
                for event in decode_events(&blob) {
                    for record in &event.experience {
                        table.fold(timeline, record, |s| targets.get(&s).cloned());
                        folded.records += 1;
                        // Each case is named by its place among them.
                        let id = TimelineId::from_raw(first_case + cases.len() as u64)
                            .expect("case ids start at one");
                        if let Some((scan, used)) = record_case(&read, timeline, index, record, id)
                        {
                            cases.push((scan, used, timeline));
                        }
                    }
                }
                table.mark_folded(stream);
                folded.turns += 1;
            }
        }
        drop(read);
        if !cases.is_empty() {
            folded.cases = cases.len();
            table.cases = Arc::new(table.cases.extended(cases));
        }
        folded.table = table.records();
        self.experience.store(Arc::new(table));
        folded
    }
}
