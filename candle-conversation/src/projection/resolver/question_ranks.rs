//! Ranking the knowledge base's calibration questions
//! (`docs/calibration_ranking.md` §3): each unranked section's questions
//! scored as stored probes against the **content** of the sections they
//! compete with, and stored in forced order ([`QuestionOrder`]).
//!
//! **Against a field, by content alone.** A question is judged by whether it
//! finds its section's content among the sections that could be taken for it
//! — the batch's own and their neighbours in path order ([`field`]) — with
//! every calibration left out, so no question finds itself and all of a
//! batch's questions face one gallery, one scan plan and one index. The scan
//! is production's (`scan_file_scans`), its launches paced ([`RankPace`]) so
//! the wave thread they run on keeps its forwards.

use super::super::belief_members::{assemble_member_scans, scan_id, section_of};
use super::super::files_kinds::kind_records;
use super::super::question_order::{owing_ranks, standing, QuestionOrder, RankedQuestion};
use super::rank_field::field;
use super::rank_pace::RankPace;
use super::*;
use crate::files::SectionKey;
use crate::persistence::content_hash::section_stream_id;
use crate::provenance::gallery_arena::scan_split;
use crate::provenance::sig_v2::stored_probe;
use crate::substrate::calibration_record::CalRecord;

/// The fewest sections a batch's questions compete among: a section ranked
/// behind its seal is widened by its neighbours to this many.
const FIELD: usize = 512;

/// What one ranking call did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RankPass {
    /// Sections ranked by this call, and the questions they hold.
    pub ranked: usize,
    pub questions: usize,
    /// Sections of the kind with calibrations and no standing order, besides
    /// those this call ranked.
    pub remaining: usize,
    /// The sections its questions competed among.
    pub field: usize,
    /// Where the call's time went: assembling the kind's scans, and the
    /// launches that scored its questions — their wall time, rests included,
    /// what they held the wave thread, and their kernels' device time.
    pub launches: usize,
    pub assemble_ms: u64,
    pub scan_ms: u64,
    pub wave_ms: u64,
    pub kernel_ms: u64,
    /// A launch scored nothing — the scan failed — and the call stopped
    /// there, keeping only the sections already whole.
    pub failed: bool,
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
        pace: &RankPace,
        stop: &dyn Fn() -> bool,
    ) -> RankPass {
        let t_assemble = Instant::now();
        let records = self.files_records();
        // In path order, so a run of sections is a neighbourhood (`field`).
        let mut held = kind_records(kind, kinds, &records);
        held.sort_by(|a, b| a.path.cmp(&b.path));
        let mut members: Vec<(SectionKey, StreamId)> = Vec::new();
        let mut path_of: HashMap<SectionKey, &str> = HashMap::new();
        for r in &held {
            for (i, c) in r.chunks.iter().enumerate() {
                let key = r.section_key(i);
                members.push((key, section_stream_id(c.member.address)));
                path_of.insert(key, r.path.as_str());
            }
        }
        // The owed sections from their calibration records and stored orders
        // alone, and galleries only for the batch's field: the kind's ~21,000
        // galleries, built to find a few hundred owed sections, held the
        // substrate's read lock 27 s after a restart.
        let ids: Vec<TimelineId> = members.iter().map(|&(key, _)| scan_id(key)).collect();
        let (owed, total, competing) = {
            let sub = self.inner.read();
            let owing = owing_ranks(&sub, &ids);
            let total = owing.len();
            // A section with no signature window has no content to be found
            // by, and is left out as the scan leaves it out.
            let owed: Vec<(usize, Arc<CalRecord>)> = owing
                .into_iter()
                .filter(|&(j, _)| {
                    sub.wide_sig_window(members[j].1)
                        .is_some_and(|w| !w.is_empty())
                })
                .take(limit)
                .collect();
            // The batch's field: its sections and their neighbours, each by
            // its content alone.
            let owed_at: Vec<usize> = owed.iter().map(|(j, _)| *j).collect();
            let field_members: Vec<(SectionKey, StreamId)> = field(&owed_at, members.len(), FIELD)
                .into_iter()
                .map(|j| members[j])
                .collect();
            // Its calibrations are left out whole, so no order is read.
            let competing: Vec<FileScan> = assemble_member_scans(&sub, &field_members, 0)
                .0
                .into_iter()
                .map(|f| FileScan {
                    cal_windows: Vec::new(),
                    ..f
                })
                .collect();
            (owed, total, competing)
        };
        let mut pass = RankPass {
            remaining: total.saturating_sub(owed.len()),
            assemble_ms: t_assemble.elapsed().as_millis() as u64,
            field: competing.len(),
            ..RankPass::default()
        };
        if owed.is_empty() {
            return pass;
        }
        let in_field: HashMap<TimelineId, usize> = competing
            .iter()
            .enumerate()
            .map(|(p, f)| (f.timeline, p))
            .collect();
        // Every owed section has a window, so the assembly kept it.
        let owed: Vec<(usize, Arc<CalRecord>)> = owed
            .into_iter()
            .map(|(j, cal)| (in_field[&ids[j]], cal))
            .collect();
        let extensions: Option<Vec<String>> =
            (kind.policy.scan.normalize == ScanNorm::Kind).then(|| {
                competing
                    .iter()
                    .map(|f| {
                        path_of
                            .get(&section_of(f.timeline))
                            .map_or(String::new(), |p| path_kind(p).to_string())
                    })
                    .collect()
            });
        // Each question: its section's place in the field, and its stream.
        let questions: Vec<(usize, StreamId, Vec<ProbeRows>)> = owed
            .iter()
            .flat_map(|&(p, ref cal)| {
                cal.sigs
                    .iter()
                    .zip(&cal.sids)
                    .map(move |(w, &sid)| (p, sid, stored_probe(&w.decode())))
            })
            .collect();
        // Where each owed section's questions end in `questions`: its order is
        // kept as soon as the launch that scored its last one is in, so a stop
        // loses at most the section under way.
        let ends: Vec<usize> = owed
            .iter()
            .scan(0usize, |end, (_, cal)| {
                *end += cal.sigs.len();
                Some(*end)
            })
            .collect();
        let mut ranked: Vec<RankedQuestion> = Vec::new();
        let mut kept = 0usize;
        // One plan for every launch of the call: the field they scan is the
        // same, so its segments are built and keyed once, and every later
        // launch reaches the arena's index by its key alone.
        let plans = ScanPlans::default();
        let t_scan = Instant::now();
        let mut width = pace.first;
        let mut at = 0usize;
        // Whatever this thread had counted is not the launches'.
        scan_split::take();
        while at < questions.len() && !stop() {
            let batch = &questions[at..(at + width).min(questions.len())];
            let refs: Vec<&[ProbeRows]> = batch.iter().map(|(_, _, p)| p.as_slice()).collect();
            let raws = scan_file_scans(&competing, kind, &refs, arena, Holder::Shared, &plans);
            let split = scan_split::take();
            pass.launches += 1;
            pass.wave_ms += split.wave_us() / 1000;
            pass.kernel_ms += split.kernel_gpu_us / 1000;
            for ((p, sid, _), per) in batch.iter().zip(&raws) {
                let raw: Vec<f32> = per
                    .iter()
                    .map(|(f, _)| f.first().copied().unwrap_or(0.0))
                    .collect();
                // Every probe token votes for its best files, so a question
                // scored nowhere is a scan that failed — and scores a failed
                // scan reads as would rank every question alike.
                if raw.len() != competing.len() || raw.iter().all(|&v| v == 0.0) {
                    pass.failed = true;
                    return pass;
                }
                let band =
                    pooled_band(&robust_band(&raw, extensions.as_deref()), &raw, Pool::START);
                let (own_rank, margin, best) = standing(&band, &raw, *p);
                ranked.push(RankedQuestion {
                    sid: sid.0,
                    own_rank,
                    margin,
                    best_other: best.map(|b| competing[b].timeline.raw()),
                });
            }
            at += batch.len();
            while kept < owed.len() && ends[kept] <= at {
                let start = if kept == 0 { 0 } else { ends[kept - 1] };
                let order = QuestionOrder::forced(ranked[start..ends[kept]].to_vec());
                let timeline = competing[owed[kept].0].timeline;
                if self
                    .shared()
                    .put_custom_object(order.to_object(timeline))
                    .is_ok()
                {
                    pass.ranked += 1;
                    pass.questions += order.questions.len();
                }
                kept += 1;
            }
            width = pace.width_after(batch.len(), &split);
            std::thread::sleep(pace.rest_after(&split));
        }
        pass.scan_ms = t_scan.elapsed().as_millis() as u64;
        pass
    }
}
