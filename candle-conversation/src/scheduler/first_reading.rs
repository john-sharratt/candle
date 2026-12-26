//! A request's first reading (`docs/hit_driven_projection.md` §7.4).
//!
//! The question a new user message opens is read twice on the conversation's
//! own slot. The first reading prefills it, to the token before its last,
//! against the projection with the seeds held out (`WorkingSet::holds_out`),
//! and scores it: the question chooses the knowledge base by the three phases
//! (`first_reading_choice`), its fresh scores feed the working set's momentum
//! and the boundary takes the question, which brings the seeds back. The index's hits
//! on each knowledge-base section — the mandatory seed files among them, which
//! the first reading places — are the range's first step
//! (`docs/placed_section_layout.md` §3.2): their rates seed the files set's
//! hit momentum, so the opening lays the range out in the order the first
//! decode step would, the section the question read most beside it. The
//! conversation rounds' counts were earned against a slot the reply never
//! sees, and are dropped, and so is the view: nothing was sealed, so the
//! parent stands where it stood. The turn is then submitted again, unchanged,
//! and its opening projection places the seeds and what the question ranked
//! in one ranking, chosen whole, before the question is prefilled a second
//! time and the reply decodes.
//!
//! The seeds are background every conversation starts from, and the question
//! read against them scored a different set of files: on BlackWorld
//! (2026-11-20) the question naming `recorded_reply` ranked
//! `recorded_reply.rs` second read alone and fifth read against the seeds.
//! A first reading that cannot be scored fails the turn: nothing decodes on a
//! slot chosen half-way.

use super::projection_assembler::section_rates;
use super::reasoning_widen::{keep_window, Widening};
use super::*;
use crate::files::experience_table::reading_of;
use crate::projection::{ExperienceRecord, SpanPart, WindowSpan};
use crate::provenance::three_phase::question_window::question_window;

/// What a submitted turn is, as far as reading it first depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Request {
    /// A new user message waits for its first boundary
    /// (`SlotBoundary::question_pending`).
    pub(super) question_pending: bool,
    /// It seals into the substrate as a turn.
    pub(super) seals_a_turn: bool,
    /// It is a turn group's.
    pub(super) grouped: bool,
    /// It reprojects.
    pub(super) reprojects: bool,
    /// Its prefill carries a calibration's staged points or recurrent arms.
    pub(super) staged: bool,
    /// It replays a recorded turn, whose reprojections are its recording's.
    pub(super) replayed: bool,
    /// Tokens it prefills.
    pub(super) tokens: usize,
}

/// Whether the turn is read first without the seeds: a request — a dialogue
/// turn a new user message opens, sealing as itself and reprojecting — of at
/// least two tokens, so its first reading stops before anything is sampled.
pub(super) fn rereads(r: Request) -> bool {
    r.question_pending
        && r.seals_a_turn
        && !r.grouped
        && r.reprojects
        && !r.staged
        && !r.replayed
        && r.tokens >= 2
}

/// The turn `work` submitted again on `parent`, exactly as it first was.
fn resubmission(work: PrefillWork, parent: SequenceId) -> Option<SchedulerRequest> {
    let policy = work.reprojection.as_ref()?;
    let projection_inputs = ProjectionInputs {
        projection: Arc::clone(&policy.projection),
        selection: policy.selection.clone(),
        frame: None,
    };
    Some(SchedulerRequest::SubmitTurn {
        seal_group: None,
        sequence_id: parent,
        projection_inputs: Some(projection_inputs),
        prefill_tokens: work.tokens,
        prefill_text: work.prefill_text,
        user_text: work.user_text,
        tags: work.tags,
        user_content_start: work.user_content_start,
        user_content_end: work.user_content_end,
        assistant_content_start: work.assistant_content_start,
        no_think: work.no_think,
        projection_offsets: work.projection_offsets,
        prefill_assistant_text: work.prefill_assistant_text,
        post_decode_tokens: work.post_decode_tokens,
        max_decode_tokens: work.max_decode_tokens,
        end_at_answer: work.end_at_answer,
        sampling: work.sampling,
        event_tx: work.event_tx,
        reprojection: work.reprojection,
        disable_reprojection: false,
        triggers: work.triggers,
        turn_grammar: work.turn_grammar,
        free_tool_calls_from_penalties: work.free_tool_calls_from_penalties,
        recorded_reply: work.recorded_reply,
        recurrent_spans: work.recurrent_spans,
        image_spans: work.image_spans,
    })
}

impl Scheduler {
    /// Score `view_id`'s first reading, discard it, and submit its turn again.
    /// A reading that cannot be scored fails the turn with the cause.
    pub(super) fn read_first(&mut self, view_id: SequenceId) {
        let Some(at) = self
            .active_prefills
            .iter()
            .position(|p| p.work.sequence_id == view_id && p.awaiting && p.work.rereads)
        else {
            return;
        };
        let prefill = self.active_prefills.remove(at);
        let parent = self.turn_views.get(&view_id).map(|v| v.parent_id);
        let t = Instant::now();
        let scored = self.score_first_reading(view_id, &prefill.work);
        self.discard_turn_view(view_id);
        let event_tx = prefill.work.event_tx.clone();
        let fail = |why: ConversationError| {
            let _ = event_tx.send(TurnEvent::Error(why));
        };
        match (scored, parent) {
            (Err(e), _) => fail(e),
            (Ok(_), None) => fail(ConversationError::Channel(format!(
                "first reading: view {view_id} has no parent to submit its turn again on"
            ))),
            (Ok((candidates, rated, scores)), Some(parent)) => {
                self.first_readings.insert(parent, scores);
                note("first reading", || {
                    format!(
                        "view={} parent={} tokens={} candidates={candidates} \
                         sections_rated={rated} scored_ms={}",
                        view_id.0,
                        parent.0,
                        prefill.offset,
                        t.elapsed().as_millis()
                    )
                });
                let tokens = prefill.work.tokens.len();
                match resubmission(prefill.work, parent) {
                    Some(request) => {
                        self.handle_request_now(request);
                    }
                    None => fail(ConversationError::Channel(format!(
                        "first reading: the turn of {tokens} tokens on view {view_id} carries \
                         no reprojection policy to submit it again with"
                    ))),
                }
            }
        }
    }

    /// Score the reading `view_id` holds: its probe through the belief scan,
    /// folded into the working set's momentum at a boundary that takes the
    /// question. Its hits rate the knowledge base's sections, the range's
    /// first step (`Substrate::files_read_first`). Returns how many candidates
    /// the scan scored, how many sections the index rated, and the scan's
    /// scores, which the second reading's opening projection is ranked by.
    fn score_first_reading(
        &mut self,
        view_id: SequenceId,
        work: &PrefillWork,
    ) -> Result<(usize, usize, ProjectionScores), ConversationError> {
        let policy = work.reprojection.clone().ok_or_else(|| {
            ConversationError::Channel(format!(
                "first reading: view {view_id} carries no reprojection policy"
            ))
        })?;
        let view_state = self.turn_views.get(&view_id).copied().ok_or_else(|| {
            ConversationError::Channel(format!("first reading: missing view state {view_id}"))
        })?;
        let probe = self
            .turn_probe(
                view_id,
                view_state.turn_start_parent_blocks,
                view_state.question_tokens,
                policy.max_probe_tokens,
            )
            .ok_or_else(|| {
                ConversationError::Other(format!(
                    "first reading: view {view_id} captured no probe of its question"
                ))
            })?;
        // The knowledge base first, from the question alone: chosen, the
        // files set takes no scan for the rest of the question.
        let t_choice = Instant::now();
        let earlier = self
            .slot_projection_state
            .get(&view_state.parent_id)
            .and_then(|s| s.question.clone());
        let (choice, question) = self.choose_first_reading_files(
            view_id,
            view_state.turn_start_parent_blocks,
            view_state.question_tokens,
            &work.tokens,
            &policy,
            earlier.as_deref(),
        )?;
        // The question stays with the slot for the turn: its reasoning
        // windows attend with it, and they start again from the early
        // reasoning's (`reasoning_widen`).
        let state = self
            .slot_projection_state
            .entry(view_state.parent_id)
            .or_default();
        // What the question ranked, pending until the turn's seal: the run's
        // first experience record (`docs/calibration_experience.md` §2.1). Its
        // span is the question the first reading read; it stands on the
        // run's lead, the one section read before the reasoning starts.
        if question.is_some() {
            let read = question_window(view_state.question_tokens);
            let target = policy.target.timeline;
            let (reading, standing) = policy
                .substrate
                .read()
                .files_set_of(target)
                .map(|set| (reading_of(set), set.standing()))
                .unwrap_or_default();
            let capture = question
                .as_deref()
                .and_then(|q| keep_window(&policy.substrate, target, q));
            state.experience.push(
                ExperienceRecord::pending(
                    WindowSpan {
                        part: SpanPart::User,
                        start: read.start as u32,
                        end: read.end as u32,
                    },
                    &choice.ranked,
                    &reading,
                )
                .standing_on(&standing, capture),
            );
        }
        state.question = question;
        state.widening = Widening::default();
        tracing::info!(
            target: "candle_conversation::provenance",
            files = choice.files.len(),
            sections = choice.sections,
            pool_sections = choice.timings.sections,
            ms = t_choice.elapsed().as_millis() as u64,
            capture_ms = choice.timings.capture_ms as u64,
            pool_ms = choice.timings.pool_ms as u64,
            lock_ms = choice.timings.lock_ms as u64,
            lock_turns = choice.timings.lock_turns,
            calibrations = choice.timings.calibrations,
            lock_uploaded = choice.timings.lock_uploaded_turns,
            lock_uploaded_mib = choice.timings.lock_uploaded_bytes >> 20,
            lock_ensure_ms = choice.timings.lock_ensure_ms as u64,
            lock_tables_ms = choice.timings.lock_tables_ms as u64,
            lock_kernel_ms = choice.timings.lock_kernel_ms as u64,
            exact_ms = choice.timings.exact_ms as u64,
            reverse_ms = choice.timings.reverse_ms as u64,
            forward_ms = choice.timings.forward_ms as u64,
            placed = %choice.files.join(" "),
            "first reading chose the knowledge base by the three phases"
        );
        let schema = policy.projection.schema();
        let (scores, group_candidates) = policy.substrate.score_beliefs(
            schema,
            policy.target,
            &probe.probe,
            (!probe.question.is_empty()).then_some(probe.question.as_slice()),
            self.gallery_arena.as_deref().map(|a| a as &dyn BeliefArena),
        );
        // The reading's hits are read, so the counters start the second
        // reading at zero. What the index read of each knowledge-base section
        // is the question's, wherever the section sat: its rates are the
        // range's first step, which the opening orders by. The conversation
        // rounds' counts were earned against a slot the reply never sees, and
        // are dropped.
        let slot = view_state.parent_id;
        let rates = match self.slot_projection_state.get_mut(&slot) {
            Some(state) => {
                state.unread_hits.clear();
                let hits = self
                    .model
                    .take_hits(slot.0)
                    .map_err(ConversationError::Model)?;
                match hits {
                    // Only a read that counted the selection's queries says
                    // how the placed sections were read.
                    Some(h) if h.queries > 0 => {
                        section_rates(&state.hit_keys, &h, &state.kb_rounds)
                    }
                    _ => HashMap::new(),
                }
            }
            None => HashMap::new(),
        };
        if !rates.is_empty() {
            let target = policy.target.timeline;
            policy
                .substrate
                .update(|s| s.files_read_first(target, &rates));
        }
        if policy.substrate.read().pool_size() != self.pool_size {
            let size = self.pool_size;
            policy.substrate.update(|s| s.set_pool_size(size));
        }
        let placed = self
            .slot_projection_state
            .get(&slot)
            .map(|s| s.placed_turns())
            .unwrap_or_default();
        policy.substrate.observe_working_set(
            schema,
            policy.target,
            &placed,
            &group_candidates,
            &HashMap::new(),
        );
        Ok((
            group_candidates.iter().map(|(_, c)| c.len()).sum(),
            rates.len(),
            scores,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> Request {
        Request {
            question_pending: true,
            seals_a_turn: true,
            grouped: false,
            reprojects: true,
            staged: false,
            replayed: false,
            tokens: 40,
        }
    }

    /// **A request is read first**: a dialogue turn a new user message
    /// opens, sealing as itself and reprojecting.
    #[test]
    fn a_request_is_read_first() {
        assert!(rereads(request()));
    }

    /// **Every other turn is read once**: a tool result (no question
    /// waiting), a probe or summary that seals nothing, a turn group's case,
    /// a turn that does not reproject, a calibration's staged prefill, a
    /// replay, and a turn too short to stop before its last token.
    #[test]
    fn every_other_turn_is_read_once() {
        let r = request();
        for (why, turn) in [
            (
                "a tool result",
                Request {
                    question_pending: false,
                    ..r
                },
            ),
            (
                "seals nothing",
                Request {
                    seals_a_turn: false,
                    ..r
                },
            ),
            ("a group's case", Request { grouped: true, ..r }),
            (
                "does not reproject",
                Request {
                    reprojects: false,
                    ..r
                },
            ),
            ("staged", Request { staged: true, ..r }),
            (
                "a replay",
                Request {
                    replayed: true,
                    ..r
                },
            ),
            ("one token", Request { tokens: 1, ..r }),
        ] {
            assert!(!rereads(turn), "{why}");
        }
    }
}
