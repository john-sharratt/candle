//! Reprojections prepared as one batch (`docs/reprojection_batching.md`).
//!
//! A reprojection's prepare is five steps, and three of them read nothing of
//! the scheduler's: the belief scan, which is mostly host work — assembling
//! galleries from the substrate and normalizing what comes back — around a
//! few launches; and the projection, which walks the scored substrate. Run
//! one reprojection after another, every turn that came due in a step paid
//! its scan and its projection alone, on the scheduler thread. Batched, the
//! steps run stage by stage across every reprojection due:
//!
//! 1. the front — each turn's probe, from its slot — one after another;
//! 2. the scans, side by side on their own threads, their launches served on
//!    the scheduler thread and merged where they read the same segments;
//! 3. what each scan feeds back into its slot, one after another;
//! 4. the projections, side by side;
//! 5. each rebuild, one after another.
//!
//! A batch is gathered by the cool-off (`cooloff`): after a batch, the next
//! waits a share of the last one's time — `projection.cooloff_pct` — so the
//! turns that come due meanwhile ride it together. A `High` or `Urgent` turn
//! does not wait.
//!
//! - `cooloff`: when the next batch may run.
//! - `local_arena`: the gallery arena as a batch's threads reach it.
//! - `serve`: running a batch's jobs side by side and serving their launches.
//! - `tally`: how batched the window's reprojections were, for telemetry.

use std::sync::atomic::Ordering::Relaxed;
use std::thread::available_parallelism;
use std::time::Instant;

use super::*;
use crate::projection::scan_census::{self, ScanCensus};
use crate::projection::{Observe, ProjectionEvent};
use crate::provenance::gallery_arena::BeliefArena;

mod cooloff;
mod local_arena;
mod serve;
mod tally;
#[cfg(test)]
mod tests;

pub(super) use cooloff::CoolOff;
pub(super) use serve::{in_parallel, Served};
pub(super) use tally::BatchTally;

/// A reprojection's front: what it reads of its turn and the turn's probe,
/// taken from the slot before the scan ([`Scheduler::reproject_front`]).
pub(in crate::scheduler) struct ReprojectFront {
    pub(in crate::scheduler) view_id: SequenceId,
    pub(in crate::scheduler) policy: ReprojectionPolicy,
    pub(in crate::scheduler) prior_belief: PriorBelief,
    pub(in crate::scheduler) decode_pos: Option<usize>,
    pub(in crate::scheduler) is_turn_boundary: bool,
    pub(in crate::scheduler) t_repro: Instant,
    pub(in crate::scheduler) probe: Vec<ProbeRows>,
    pub(in crate::scheduler) probe_q: Vec<ProbeRows>,
    pub(in crate::scheduler) probe_ms: u64,
    pub(in crate::scheduler) warm_us: u64,
}

/// What a front's belief scan scored, and the census of the scan — taken on
/// the thread that ran it, for the scheduler's thread to count.
pub(in crate::scheduler) struct Scored {
    pub(in crate::scheduler) scores: ProjectionScores,
    pub(in crate::scheduler) candidates: Vec<(GroupId, Vec<(TurnKey, f32)>)>,
    pub(in crate::scheduler) score_us: u64,
    pub(in crate::scheduler) census: ScanCensus,
}

/// A front its scan has been fed back into ([`Scheduler::reproject_observe`]).
pub(in crate::scheduler) struct Observed {
    pub(in crate::scheduler) view_id: SequenceId,
    pub(in crate::scheduler) policy: ReprojectionPolicy,
    pub(in crate::scheduler) prior_belief: PriorBelief,
    pub(in crate::scheduler) decode_pos: Option<usize>,
    pub(in crate::scheduler) projection_scores: ProjectionScores,
    pub(in crate::scheduler) t_repro: Instant,
    pub(in crate::scheduler) probe_ms: u64,
    pub(in crate::scheduler) probe_tokens: usize,
    pub(in crate::scheduler) scan_ms: u64,
    pub(in crate::scheduler) warm_us: u64,
    pub(in crate::scheduler) score_us: u64,
    pub(in crate::scheduler) observe_us: u64,
}

/// The selection a projection made ([`Scheduler::reproject_project`]).
pub(in crate::scheduler) struct Projected {
    pub(in crate::scheduler) sections: Vec<SectionId>,
    pub(in crate::scheduler) segments: Vec<ProjectionSegment>,
    pub(in crate::scheduler) turns: Vec<TurnKey>,
    pub(in crate::scheduler) composition: ProjectionEvent,
    pub(in crate::scheduler) project_us: u64,
}

/// A front's belief scan: every belief node its projection will consult,
/// read-only.
///
/// A live reprojection only READS the normalization levels; the turn teaches
/// them once, at seal, where its tags are known. The scan runs on the GPU when
/// `arena` is there — paged segmented BDP over the resident gallery arena, per
/// file z — numerically equivalent to the CPU per-file scan up to fast-math
/// ULP (`examples/gpu_belief_parity.rs`).
pub(in crate::scheduler) fn score_front(
    front: &ReprojectFront,
    arena: Option<&dyn BeliefArena>,
) -> Scored {
    let t_score = Instant::now();
    let span = profile::span("reproject:score_beliefs");
    // This thread's census holds this scan alone.
    scan_census::take();
    let (scores, candidates) = front.policy.substrate.score_beliefs(
        front.policy.projection.schema(),
        front.policy.target,
        &front.probe,
        (!front.probe_q.is_empty()).then_some(front.probe_q.as_slice()),
        Observe::No,
        arena,
    );
    span.end();
    Scored {
        scores,
        candidates,
        score_us: t_score.elapsed().as_micros() as u64,
        census: scan_census::take(),
    }
}

/// What one batch prepared: each reprojection's view and what it came to.
type Prepared = Vec<(
    SequenceId,
    Result<Option<ReprojectInFlight>, ConversationError>,
)>;

impl Scheduler {
    /// Prepare every front as one batch — see the module documentation — and
    /// what each came to, in the fronts' order.
    ///
    /// **The decode floor is held between parts.** Each front passed the floor
    /// on its own (`reproject_front`), before any scan of the batch placed its
    /// gallery pages; side by side, every scan would place them against that
    /// one reading. So the batch runs in parts no wider than its threads, and
    /// a part the floor no longer holds for keeps its turns on their views —
    /// a batch spends at most one part past the floor, as one reprojection
    /// after another spent at most one scan.
    pub(in crate::scheduler) fn prepare_fronts(&mut self, fronts: Vec<ReprojectFront>) -> Prepared {
        let part = available_parallelism().map_or(4, |p| p.get());
        let mut prepared: Prepared = Vec::with_capacity(fronts.len());
        let mut fronts = fronts.into_iter().peekable();
        while fronts.peek().is_some() {
            if !prepared.is_empty() && !self.decode_floor_holds_after(0) {
                prepared.extend(fronts.map(|f| (f.view_id, Ok(None))));
                break;
            }
            let batch: Vec<ReprojectFront> = fronts.by_ref().take(part).collect();
            prepared.extend(self.prepare_part(batch));
        }
        prepared
    }

    /// [`Self::prepare_fronts`] for one part.
    fn prepare_part(&mut self, fronts: Vec<ReprojectFront>) -> Prepared {
        let t_scan = Instant::now();
        // The fronts' own warm-ups ran before the batch, one after another.
        let warm_us: u64 = fronts.iter().map(|f| f.warm_us).sum();
        let (scored, served) = in_parallel(&fronts, self.gallery_arena.as_deref(), score_front);
        let observed: Vec<Observed> = fronts
            .into_iter()
            .zip(scored)
            .map(|(front, scored)| {
                scan_census::merge(&scored.census);
                self.reproject_observe(front, scored, t_scan)
            })
            .collect();
        // The scan band, once for the batch: its wall-clock, not the sum of
        // scans that ran side by side.
        REPROJ_SCAN_US.fetch_add(t_scan.elapsed().as_micros() as u64 + warm_us, Relaxed);
        let t_layout = Instant::now();
        let tokenizer = &self.tokenizer;
        let (projected, _) = in_parallel(&observed, None, |o, _| {
            Self::reproject_project(o, tokenizer)
        });
        REPROJ_LAYOUT_US.fetch_add(t_layout.elapsed().as_micros() as u64, Relaxed);
        self.wave_stats
            .reproject_batches
            .note(observed.len(), served);
        observed
            .into_iter()
            .zip(projected)
            .map(|(observed, projected)| {
                let view = observed.view_id;
                (view, self.reproject_select(observed, projected))
            })
            .collect()
    }
}
