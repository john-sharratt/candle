//! Submitted turns' opening projections, batched (`docs/reprojection_batching.md`
//! §5).
//!
//! A submitted turn's handler projects its opening — the scored read of its
//! conversation, the projection, the composition its opening event carries
//! and the segments it lays on the slot — before anything of it reaches the
//! device. That reads nothing of the scheduler's, so a drain projects the
//! openings of the turns at its head side by side before it handles any
//! request ([`Scheduler::project_openings`]), and each submit's handler takes
//! the opening made for it.
//!
//! **Only the head of the drain.** The batch is the unbroken run of background
//! submits the drain starts with: nothing is handled before them, so nothing
//! can change what they project against — a request that writes the
//! conversation, an ingest into it, a retirement — and no turn a person waits
//! on is held behind them. Within the run a submit is projected ahead only
//! where its handler projects it, on a parent with no turn in flight that no
//! other submit of the run names. Every other submit projects as it is
//! handled, through the same [`project_opening`].

use tokenizers::Tokenizer;

use super::prefill::is_background;
use super::reproject_batch::in_parallel;
use super::*;
use crate::projection::{
    from_projection, from_projection_with_origins, Projection, ProjectionEvent,
};

mod split;
mod tally;
#[cfg(test)]
mod tests;

use split::{OpeningSplit, OpeningStage};
pub(in crate::scheduler) use tally::OpeningTally;

/// One submitted turn's opening, to project.
pub(in crate::scheduler) struct OpeningJob {
    pub(in crate::scheduler) parent: SequenceId,
    pub(in crate::scheduler) conversation: Conversation,
    pub(in crate::scheduler) target: ProjectionTarget,
    pub(in crate::scheduler) projection: Arc<Builder>,
    pub(in crate::scheduler) selection: SelectionState,
    /// The conversation's carried belief, decayed at the turn boundary.
    pub(in crate::scheduler) belief: PriorBelief,
    /// A request's first reading's scores, when it had one (`first_reading`).
    pub(in crate::scheduler) scores: Option<ProjectionScores>,
    /// The turn's prefill is a calibration's staged one, emitting a
    /// projection event at each of its points.
    pub(in crate::scheduler) staged: bool,
}

/// A turn's opening, projected — everything its handler takes from the read
/// it was projected against, so the handler reads the substrate no second
/// time.
pub(in crate::scheduler) struct Opening {
    pub(in crate::scheduler) projection: Projection,
    /// The score-density diagnostics the projection reported, if any.
    pub(in crate::scheduler) diag: Option<SelectionDiagnostics>,
    /// The opening projection's event: a point at token 0 carrying the
    /// composition the turn decodes against.
    pub(in crate::scheduler) event: ProjectionEvent,
    /// A new user message waits for its first boundary.
    pub(in crate::scheduler) question_pending: bool,
    /// The projected sections present in any tier, for the lift.
    pub(in crate::scheduler) sections: Vec<SectionId>,
    /// The segments the slot is laid from, in declaration order.
    pub(in crate::scheduler) segments: Vec<ProjectionSegment>,
    /// The projected turns, for the lift.
    pub(in crate::scheduler) turns: Vec<TurnKey>,
    /// A staged prefill's composition, which its points' events share.
    pub(in crate::scheduler) staged: Option<ProjectionEvent>,
}

/// Project `job`'s opening. Reads the conversation and the tokenizer and
/// nothing of the scheduler's, so any number run side by side.
///
/// Prefill mode: section scoring uses the calibrated prefill profile (Max /
/// semantic depth, no threshold) against the prefill-Q section corpus. The
/// opening projects at decode position 0: the early-decode window excludes it
/// (its prior is the previous turn's decayed belief), so submit selects on
/// the steady band, and the grace window engages once decode starts.
pub(in crate::scheduler) fn project_opening(job: &OpeningJob, tokenizer: &Tokenizer) -> Opening {
    let _g = profile::span("drain:project");
    let mut split = OpeningSplit::new();
    // Target-aware read: the projection sees only `target.timeline` within
    // `target.group`, masking sibling timelines; a request's second reading
    // projects by its first reading's scores.
    let view = match &job.scores {
        Some(scores) => job.conversation.read_for_scored(job.target, scores),
        None => job.conversation.read_for(job.target),
    };
    let question_pending =
        ContentResolver::working_set_boundary(&view).is_some_and(|b| b.question_pending);
    split.lap(OpeningStage::Read);
    let mut diag = None;
    let projection = job.projection.project_with_mode_and_sink(
        job.target,
        &view,
        ProjectionMode::Prefill,
        &job.selection,
        &job.belief,
        Some(0),
        &mut |d| diag = Some(d),
    );
    split.lap(OpeningStage::Project);
    let schema = job.projection.schema();
    let total = view.total_token_count(job.target.timeline) as u32;
    let mut event = from_projection_with_origins(
        &projection.segments,
        &projection.selection_origins,
        schema,
        &view,
        &projection.selection_scores,
        total,
        0,
        0.0,
    );
    event.pieces = projection.fill.clone();
    event.unpooled = projection.unpooled.clone();
    event.placed = projection.files_placed.clone();
    split.lap(OpeningStage::Event);
    event.materialized = projection_assembler::materialize_conversation(
        &projection.segments,
        &projection.selection_origins,
        &view,
        schema,
        |toks| tokenizer.decode(toks, false).unwrap_or_default(),
    );
    split.lap(OpeningStage::Materialize);
    // One walk of the segments builds the lift's side-lists and the segments
    // the slot is laid from. A section is kept in any tier — a cold-marker
    // section the lift brings up must survive — and a turn carries its
    // resolved conversation (stamped at projection); a timeline-less
    // (mock/untracked) turn is skipped. Live-prefill runs, new-user-message
    // captures and holes have no side-list entry: their K/V is produced on
    // the slot, or there is none.
    let mut sections: Vec<SectionId> = Vec::new();
    let mut segments: Vec<ProjectionSegment> = Vec::new();
    let mut turns: Vec<TurnKey> = Vec::new();
    for seg in &projection.segments {
        match seg {
            ProjectionSegment::Sealed(SealedKind::Section(rs)) => {
                if view.section_tier_state(rs.id).is_some() {
                    sections.push(rs.id);
                    segments.push(seg.clone());
                }
            }
            ProjectionSegment::Sealed(SealedKind::Turn(rt, _)) => {
                let Some(timeline) = rt.timeline else {
                    continue;
                };
                turns.push(TurnKey::new(timeline, rt.index()));
                segments.push(seg.clone());
            }
            ProjectionSegment::Generated { .. }
            | ProjectionSegment::NewUserMessage { .. }
            | ProjectionSegment::Hole { .. } => segments.push(seg.clone()),
        }
    }
    // A staged prefill's per-segment events share one composition: the
    // calibration projection is pinned (`SelectionRule::Named`), and the wave
    // overrides each emission's point.
    let staged = job.staged.then(|| {
        from_projection(
            &projection.segments,
            schema,
            &view,
            &projection.selection_scores,
            total,
            0,
            0.0,
        )
    });
    split.lap(OpeningStage::Segments);
    split.log(job.parent, projection.segments.len(), total);
    Opening {
        projection,
        diag,
        event,
        question_pending,
        sections,
        segments,
        turns,
        staged,
    }
}

/// What decides whether a submit of the drain's head run is projected ahead.
#[derive(Debug, Clone, Copy)]
pub(in crate::scheduler) struct Ahead {
    /// How many submits of the run name its parent.
    pub(in crate::scheduler) named: usize,
    /// Its parent has a turn in flight, which its handler winds down or
    /// refuses the submit over.
    pub(in crate::scheduler) in_flight: bool,
    /// An append-only slot holding its blocks: the handler skips projection.
    pub(in crate::scheduler) skips: bool,
    /// A frame lays the context instead of a projection.
    pub(in crate::scheduler) framed: bool,
}

/// Whether a submit of the head run is projected ahead: its handler projects
/// it, and its parent is its own in the run and free of a turn in flight.
pub(in crate::scheduler) fn projects_ahead(a: Ahead) -> bool {
    a.named == 1 && !a.in_flight && !a.skips && !a.framed
}

/// How many requests at the head of a drain are background submits — the run
/// projected ahead. `background(i)` says whether the `i`-th is one.
pub(in crate::scheduler) fn head_run(len: usize, background: impl Fn(usize) -> bool) -> usize {
    (0..len).take_while(|&i| background(i)).count()
}

impl Scheduler {
    /// `parent`'s opening job for a submit carrying `inputs`: its
    /// conversation, its target and its carried belief, decayed at the turn
    /// boundary so it seeds as a soft prior — the incoming query has no
    /// decode-Q evidence yet, and a full-strength prior would let the previous
    /// turn's pick own the opening window. `scores` are the turn's first
    /// reading's, when it had one; `staged` whether its prefill is a
    /// calibration's staged one.
    pub(in crate::scheduler) fn opening_job(
        &self,
        parent: SequenceId,
        conversation: Conversation,
        target: ProjectionTarget,
        inputs: &ProjectionInputs,
        scores: Option<ProjectionScores>,
        staged: bool,
    ) -> OpeningJob {
        let mut belief = self
            .carried_beliefs
            .get(&parent)
            .cloned()
            .unwrap_or_default();
        belief.decay_scores(CARRIED_BELIEF_TURN_DECAY);
        OpeningJob {
            parent,
            conversation,
            target,
            projection: Arc::clone(&inputs.projection),
            selection: inputs.selection.clone(),
            belief,
            scores,
            staged,
        }
    }

    /// Whether `request` is a background submit — one of the run a drain
    /// projects ahead.
    fn background_submit(&self, request: &SchedulerRequest) -> bool {
        match request {
            SchedulerRequest::SubmitTurn { sequence_id, .. } => {
                is_background(self.decode_priority_or_high(*sequence_id))
            }
            _ => false,
        }
    }

    /// The opening job of a submit of the head run its handler will project,
    /// see the module documentation. `named` is how many submits of the run
    /// name each parent.
    fn ahead_job(
        &self,
        request: &SchedulerRequest,
        named: &HashMap<SequenceId, usize>,
    ) -> Option<OpeningJob> {
        let SchedulerRequest::SubmitTurn {
            sequence_id,
            projection_inputs: Some(inputs),
            disable_reprojection,
            projection_offsets,
            ..
        } = request
        else {
            return None;
        };
        let parent = *sequence_id;
        let target = self.slot_targets.get(&parent).copied()?;
        let conversation = self.slot_conversations.get(&parent).cloned()?;
        let holds_blocks = self.session.sequence_block_count(parent.0).unwrap_or(0) > 0;
        let ahead = projects_ahead(Ahead {
            named: named.get(&parent).copied().unwrap_or(0),
            in_flight: self.turn_in_flight(parent),
            skips: *disable_reprojection && holds_blocks,
            framed: inputs.frame.is_some() && frames(*disable_reprojection, holds_blocks),
        });
        if !ahead {
            return None;
        }
        let scores = self.first_readings.get(&parent).cloned();
        Some(self.opening_job(
            parent,
            conversation,
            target,
            inputs,
            scores,
            !projection_offsets.is_empty(),
        ))
    }

    /// Project the openings of the background submits `requests` starts with,
    /// side by side, for each handler to take ([`Self::openings`]).
    pub(in crate::scheduler) fn project_openings(&mut self, requests: &[SchedulerRequest]) {
        let run = &requests[..head_run(requests.len(), |i| self.background_submit(&requests[i]))];
        let mut named: HashMap<SequenceId, usize> = HashMap::new();
        for request in run {
            if let SchedulerRequest::SubmitTurn { sequence_id, .. } = request {
                *named.entry(*sequence_id).or_default() += 1;
            }
        }
        let jobs: Vec<OpeningJob> = run
            .iter()
            .filter_map(|r| self.ahead_job(r, &named))
            .collect();
        if jobs.is_empty() {
            return;
        }
        let tokenizer = &self.tokenizer;
        let (openings, _) = in_parallel(&jobs, None, |job, _| project_opening(job, tokenizer));
        self.wave_stats.opening_batches.note_openings(jobs.len());
        for (job, opening) in jobs.into_iter().zip(openings) {
            self.openings.insert(job.parent, opening);
        }
    }
}
