//! Ranking the knowledge base's calibration questions
//! (`docs/calibration_ranking.md` §3): each unranked section's questions
//! scored as stored probes against every section of their kind, and stored in
//! forced order ([`QuestionOrder`]).
//!
//! **A section's questions are scored together, its own calibrations left
//! out.** Each is judged by whether it finds its section's *content*, every
//! question of the section against the same gallery, so their order compares
//! like with like; and the section's questions share one launch — a section a
//! launch, where leaving each question's own window out alone took a launch
//! a question. The scan is production's (`scan_file_scans`), every other
//! section as the live scan sees it.

use std::mem::replace;

use super::super::belief_files::FileScan;
use super::super::belief_members::{assemble_member_scans, section_of};
use super::super::files_kinds::kind_records;
use super::super::question_order::{question_order, standing, QuestionOrder, RankedQuestion};
use super::*;
use crate::files::SectionKey;
use crate::persistence::content_hash::section_stream_id;
use crate::provenance::sig_v2::stored_probe;

/// What one ranking call did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RankPass {
    /// Sections ranked by this call, and the questions they hold.
    pub ranked: usize,
    pub questions: usize,
    /// Sections of the kind with calibrations and no standing order, besides
    /// those this call ranked.
    pub remaining: usize,
}

impl Conversation {
    /// Rank up to `limit` sections of the knowledge base's `kind` — one of
    /// `kinds` — whose calibrations hold no standing order, and keep each
    /// order. A section with no calibration has nothing to rank.
    pub fn rank_section_questions(
        &self,
        kinds: &[&GroupSchema],
        kind: &GroupSchema,
        limit: usize,
        arena: Option<&dyn BeliefArena>,
    ) -> RankPass {
        let records = self.files_records();
        let held = kind_records(kind, kinds, &records);
        let mut members: Vec<(SectionKey, StreamId)> = Vec::new();
        let mut path_of: HashMap<SectionKey, &str> = HashMap::new();
        for r in &held {
            for (i, c) in r.chunks.iter().enumerate() {
                let key = r.section_key(i);
                members.push((key, section_stream_id(c.member.address)));
                path_of.insert(key, r.path.as_str());
            }
        }
        let (mut scans, owed) = {
            let sub = self.inner.read();
            let scans = assemble_member_scans(&sub, &members);
            let owed: Vec<usize> = scans
                .iter()
                .enumerate()
                .filter(|(_, f)| {
                    f.cal.as_ref().is_some_and(|r| {
                        !r.sids.is_empty()
                            && question_order(&sub, f.timeline).is_none_or(|o| !o.covers(&r.sids))
                    })
                })
                .map(|(j, _)| j)
                .collect();
            (scans, owed)
        };
        let mut pass = RankPass {
            remaining: owed.len().saturating_sub(limit),
            ..RankPass::default()
        };
        if owed.is_empty() {
            return pass;
        }
        let extensions: Option<Vec<String>> =
            (kind.policy.scan.normalize == ScanNorm::Kind).then(|| {
                scans
                    .iter()
                    .map(|f| {
                        path_of
                            .get(&section_of(f.timeline))
                            .map_or(String::new(), |p| path_kind(p).to_string())
                    })
                    .collect()
            });
        for &j in owed.iter().take(limit) {
            let Some(cal) = scans[j].cal.clone() else {
                continue;
            };
            let probes: Vec<Vec<ProbeRows>> =
                cal.sigs.iter().map(|w| stored_probe(&w.decode())).collect();
            let alone = FileScan {
                cal_windows: Vec::new(),
                ..scans[j].clone()
            };
            let whole = replace(&mut scans[j], alone);
            let refs: Vec<&[ProbeRows]> = probes.iter().map(Vec::as_slice).collect();
            let raws: Vec<Vec<f32>> = scan_file_scans(
                &scans,
                kind,
                &refs,
                arena,
                Holder::Shared,
                &ScanPlans::default(),
            )
            .iter()
            .map(|per| {
                per.iter()
                    .map(|(f, _)| f.first().copied().unwrap_or(0.0))
                    .collect()
            })
            .collect();
            scans[j] = whole;
            let scored: Vec<RankedQuestion> = raws
                .iter()
                .zip(&cal.sids)
                .filter(|(raw, _)| raw.len() == scans.len())
                .map(|(raw, sid)| {
                    let band =
                        pooled_band(&robust_band(raw, extensions.as_deref()), raw, Pool::START);
                    let (own_rank, margin, best) = standing(&band, raw, j);
                    RankedQuestion {
                        sid: sid.0,
                        own_rank,
                        margin,
                        best_other: best.map(|b| scans[b].timeline.raw()),
                    }
                })
                .collect();
            if scored.len() != cal.sids.len() {
                continue;
            }
            let order = QuestionOrder::forced(scored);
            if self
                .shared()
                .put_custom_object(order.to_object(scans[j].timeline))
                .is_ok()
            {
                pass.ranked += 1;
                pass.questions += order.questions.len();
            }
        }
        pass
    }
}
