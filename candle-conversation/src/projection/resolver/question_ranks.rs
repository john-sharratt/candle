//! Ranking the knowledge base's calibration questions
//! (`docs/calibration_ranking.md` §3): each unranked section's questions
//! scored as stored probes against every section's **content**, and stored in
//! forced order ([`QuestionOrder`]).
//!
//! **Against content alone, every calibration left out.** A question is
//! judged by whether it finds its section's content, which is what makes it
//! worth scanning; and with every section's calibrations out, no question can
//! find itself, so all of them face the same gallery and share one scan plan
//! and index, where leaving one section's calibrations out took a launch and
//! an index a section. The scan is production's (`scan_file_scans`) over the
//! kind's content as the live scan sees it, each launch sized to a time
//! budget ([`LAUNCH_BUDGET_MS`]) so live waves run between them.

use super::super::belief_members::{assemble_member_scans, section_of};
use super::super::files_kinds::kind_records;
use super::super::question_order::{question_order, standing, QuestionOrder, RankedQuestion};
use super::*;
use crate::files::SectionKey;
use crate::persistence::content_hash::section_stream_id;
use crate::provenance::sig_v2::stored_probe;
use crate::substrate::calibration_record::CalRecord;

/// How long one launch may hold the card. The scan is compute-bound — its
/// cost is the question tokens times the gallery's, ~35 ms a question over a
/// 25.7M-token gallery on BlackWorld — so a wider launch saves only its fixed
/// cost, while every wave waits it out: 1,024 questions a launch held the
/// card 36 s and stalled every live turn behind it. Each launch is sized from
/// the last one's time a question to fit this budget, so ranking runs between
/// waves.
const LAUNCH_BUDGET_MS: f64 = 150.0;

/// Questions the first launch scores, before any time a question is known.
const FIRST_LAUNCH: usize = 2;

/// The widest launch, whatever the measured rate.
const MAX_LAUNCH: usize = 256;

/// Questions the next launch scores, from the last launch's `n` questions in
/// `ms`: as many as fit [`LAUNCH_BUDGET_MS`] at that rate, at least one and
/// at most [`MAX_LAUNCH`].
fn next_launch(n: usize, ms: f64) -> usize {
    let per_question = ms.max(f64::EPSILON) / n.max(1) as f64;
    ((LAUNCH_BUDGET_MS / per_question) as usize).clamp(1, MAX_LAUNCH)
}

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
        let mut width = FIRST_LAUNCH;
        let mut at = 0usize;
        while at < questions.len() {
            let batch = &questions[at..(at + width).min(questions.len())];
            at += batch.len();
            let refs: Vec<&[ProbeRows]> = batch.iter().map(|(_, _, p)| p.as_slice()).collect();
            let t_launch = Instant::now();
            let raws = scan_file_scans(&scans, kind, &refs, arena, Holder::Shared, &plans);
            width = next_launch(batch.len(), t_launch.elapsed().as_secs_f64() * 1e3);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_is_sized_to_the_budget_at_the_last_launchs_rate() {
        // 2 questions in 70 ms: 35 ms a question, 4 fit 150 ms.
        assert_eq!(next_launch(2, 70.0), 4);
        // 1,024 questions in 36 s: the same rate, the same width.
        assert_eq!(next_launch(1024, 36_000.0), 4);
        // Slower than the budget a question: still one.
        assert_eq!(next_launch(1, 400.0), 1);
        // Fast: capped.
        assert_eq!(next_launch(10, 1.0), MAX_LAUNCH);
        // A launch that took no measurable time does not divide by zero.
        assert_eq!(next_launch(3, 0.0), MAX_LAUNCH);
    }
}
