//! Ranking the knowledge base's calibration questions
//! (`docs/calibration_ranking.md` §3): each unranked section's questions
//! scored as stored probes against every section's **content**, and stored in
//! forced order ([`QuestionOrder`]).
//!
//! **Against content alone, every calibration left out.** A question is
//! judged by whether it finds its section's content, which is what makes it
//! worth scanning; and with every section's calibrations out, no question can
//! find itself, so all of them face the same gallery and share launches — a
//! launch per [`PROBES_PER_LAUNCH`] questions over many sections, where
//! leaving one section's calibrations out took a launch a section. The scan
//! is production's (`scan_file_scans`) over the kind's content as the live
//! scan sees it.

use super::super::belief_members::{assemble_member_scans, section_of};
use super::super::files_kinds::kind_records;
use super::super::question_order::{question_order, standing, QuestionOrder, RankedQuestion};
use super::*;
use crate::files::SectionKey;
use crate::persistence::content_hash::section_stream_id;
use crate::provenance::sig_v2::stored_probe;
use crate::substrate::calibration_record::CalRecord;

/// Questions one launch scores: ~90 sections' worth, so the kernel's fixed
/// cost — the index walk, the upload, the readback — is spread over many
/// probes, as a batched projection's is.
const PROBES_PER_LAUNCH: usize = 1024;

/// What one ranking call did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RankPass {
    /// Sections ranked by this call, and the questions they hold.
    pub ranked: usize,
    pub questions: usize,
    /// Sections of the kind with calibrations and no standing order, besides
    /// those this call ranked.
    pub remaining: usize,
    /// Where the call's time went: assembling the kind's scans, and the
    /// launches that scored its questions.
    pub launches: usize,
    pub assemble_ms: u64,
    pub scan_ms: u64,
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
        let t_assemble = Instant::now();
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
            assemble_ms: t_assemble.elapsed().as_millis() as u64,
            ..RankPass::default()
        };
        if owed.is_empty() {
            return pass;
        }
        // Every section's content, and none of its calibrations.
        let owed: Vec<(usize, Arc<CalRecord>)> = owed
            .into_iter()
            .take(limit)
            .filter_map(|j| scans[j].cal.clone().map(|c| (j, c)))
            .collect();
        for f in &mut scans {
            f.cal_windows.clear();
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
        // Each question: its section's scan index and its stream.
        let questions: Vec<(usize, StreamId, Vec<ProbeRows>)> = owed
            .iter()
            .flat_map(|(j, cal)| {
                cal.sigs
                    .iter()
                    .zip(&cal.sids)
                    .map(move |(w, &sid)| (*j, sid, stored_probe(&w.decode())))
            })
            .collect();
        let mut scored: HashMap<usize, Vec<RankedQuestion>> = HashMap::new();
        // One plan for every launch of the call: the gallery they scan is the
        // same, so its segments are built and keyed once, as a live
        // projection's are, and every later launch reaches the arena's index
        // by its key alone.
        let plans = ScanPlans::default();
        let t_scan = Instant::now();
        for batch in questions.chunks(PROBES_PER_LAUNCH) {
            let refs: Vec<&[ProbeRows]> = batch.iter().map(|(_, _, p)| p.as_slice()).collect();
            let raws = scan_file_scans(&scans, kind, &refs, arena, Holder::Shared, &plans);
            pass.launches += 1;
            for ((j, sid, _), per) in batch.iter().zip(&raws) {
                let raw: Vec<f32> = per
                    .iter()
                    .map(|(f, _)| f.first().copied().unwrap_or(0.0))
                    .collect();
                if raw.len() != scans.len() {
                    continue;
                }
                let band =
                    pooled_band(&robust_band(&raw, extensions.as_deref()), &raw, Pool::START);
                let (own_rank, margin, best) = standing(&band, &raw, *j);
                scored.entry(*j).or_default().push(RankedQuestion {
                    sid: sid.0,
                    own_rank,
                    margin,
                    best_other: best.map(|b| scans[b].timeline.raw()),
                });
            }
        }
        pass.scan_ms = t_scan.elapsed().as_millis() as u64;
        for (j, cal) in &owed {
            let Some(ranked) = scored.remove(j) else {
                continue;
            };
            if ranked.len() != cal.sids.len() {
                continue;
            }
            let order = QuestionOrder::forced(ranked);
            if self
                .shared()
                .put_custom_object(order.to_object(scans[*j].timeline))
                .is_ok()
            {
                pass.ranked += 1;
                pass.questions += order.questions.len();
            }
        }
        pass
    }
}
