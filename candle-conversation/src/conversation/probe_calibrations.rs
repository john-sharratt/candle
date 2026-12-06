//! The calibration questions a selection probe's phase 1 locks beside each
//! section's content (`docs/calibration_ranking.md` §5,
//! `docs/provenance_selection_v2.md` §7): a section's kept questions as pool
//! entries of their own, each one's lock folded into its section's by the
//! runner ([`crate::provenance::three_phase::run::fold_calibrations`]).
//!
//! A calibration question is the section asked about in words, so a question
//! that matches it locks on it as it would on the content. A section's lock is
//! the best of its content's and its kept questions'; the questions are read
//! in phase 1 only — they hold no K, and phases 2 and 3 read content.

use std::collections::HashMap;

use super::*;
use crate::files::SectionKey;
use crate::persistence::content_hash::section_stream_id;
use crate::persistence::streams::StreamId;
use crate::projection::question_order::{kept_questions, question_order};
use crate::provenance::gallery_arena::HeldLockTurn;
use crate::provenance::three_phase::run::CalibrationEntries;

impl ProbeCtx {
    /// Each section of `pool`'s kept calibration questions at `k` a section —
    /// every one at 0, and every one of a section the ranking has not ranked
    /// ([`kept_questions`]) — as lock entries, with the pool section each is.
    pub(super) fn calibration_entries(
        &self,
        pool: &[HeldLockTurn],
        k: usize,
    ) -> CalibrationEntries {
        let view = self.substrate.read();
        let section_of: HashMap<StreamId, SectionKey> = view
            .file_records()
            .iter()
            .flat_map(|r| {
                r.chunks
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (section_stream_id(c.member.address), r.section_key(i)))
                    .collect::<Vec<_>>()
            })
            .collect();
        let records = view.calibration_snapshot();
        let mut fresh = Vec::new();
        let mut entries = CalibrationEntries::default();
        for (s, turn) in pool.iter().enumerate() {
            let Some(&key) = section_of.get(&turn.sid) else {
                continue;
            };
            let id = key.scan_id();
            let Some(cal) = view.calibration_record(id, &records, &mut fresh) else {
                continue;
            };
            let kept = if k == 0 {
                None
            } else {
                kept_questions(question_order(&view, id).as_deref(), &cal.sids, k)
            };
            for (sid, window) in cal.sids.iter().zip(&cal.sigs) {
                if window.is_empty() || kept.as_ref().is_some_and(|kq| !kq.contains(sid)) {
                    continue;
                }
                entries.turns.push(HeldLockTurn {
                    sid: *sid,
                    window: window.clone(),
                });
                entries.owner.push(s);
            }
        }
        view.publish_calibration_records(fresh);
        entries
    }
}
