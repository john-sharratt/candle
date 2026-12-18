//! Bringing a checkpointed turn back and handing it to decode — the
//! reprojection's complete half (`reprojection::reproject_view_complete`)
//! without a rebuild: the parent already holds the prefix the turn was
//! prefilled against, so its K/V goes back on at the tail, a view is carved
//! over the whole parent, and the parent's state moves onto it.

use std::time::Instant;

use super::*;
use crate::scheduler::counters::warm_lift_ring;
use crate::scheduler::prefill::rate_model::RATES_LOG_EVERY;
use crate::tuning::DECODE_WIDTH;
use candle::Device;
use candle_nn::kv_cache::{is_device_oom, is_span_full, lift_warm_to_gpu};

/// What became of a checkpointed turn asked to resume.
enum Resumed {
    /// Handed to decode, or ended with its caller told why.
    Done,
    /// The card had no ground for its K/V: it waits as it was.
    Waits(Box<ParkedTurn>),
}

impl Scheduler {
    /// Resume checkpointed turns, oldest first, while the decode floor holds
    /// with each one's K/V back on the card and the decode set has room — in a
    /// decode phase or while blending; a prefill phase is building the backlog.
    pub(in crate::scheduler) fn resume_parked_turns(&mut self) {
        self.step_phase();
        self.resume_in_phase();
    }

    /// [`Self::resume_parked_turns`] in the phase as it stands.
    pub(in crate::scheduler::prefill) fn resume_in_phase(&mut self) {
        if self.background_phase.phase == Phase::Prefill {
            return;
        }
        let had = !self.parked_turns.is_empty();
        self.resume_front();
        // The backlog gone, background prompts held behind it are offered at
        // the next pass.
        if had && self.parked_turns.is_empty() {
            self.settled_since_admit = true;
        }
    }

    /// The most background decodes checkpointed turns resume into now
    /// ([`decode_ceiling`]): the decode width, or the width this card steps
    /// best at while its cache misses.
    pub(in crate::scheduler) fn background_decode_ceiling(&self) -> usize {
        decode_ceiling(
            self.width_steps.best_width(Instant::now(), RATES_LOG_EVERY),
            self.experts_missed,
            DECODE_WIDTH.count(),
        )
    }

    /// [`Self::resume_parked_turns`]'s loop over the backlog's front, the
    /// decode set held to [`Self::background_decode_ceiling`].
    fn resume_front(&mut self) {
        let ceiling = self.background_decode_ceiling();
        while let Some(front) = self.parked_turns.front() {
            let go = resumes(
                self.decode_floor_holds_after(front.bytes),
                self.active_decodes.len(),
                ceiling,
            );
            if !go {
                return;
            }
            let parked = self.parked_turns.pop_front().expect("front was read");
            if let Resumed::Waits(parked) = self.resume_parked(parked) {
                self.parked_turns.push_front(*parked);
                return;
            }
        }
    }

    /// Resume every turn checkpointed on `parent` now, whatever the floor:
    /// the parent is about to be wound down or torn down, and those paths know
    /// what to do with a decode. One the card has no ground for ends with its
    /// caller told, its recurrent state handed back to the parent.
    pub(in crate::scheduler) fn resume_parked_of(&mut self, parent: SequenceId) {
        let (mine, rest): (VecDeque<ParkedTurn>, VecDeque<ParkedTurn>) =
            take(&mut self.parked_turns)
                .into_iter()
                .partition(|p| p.parent() == parent);
        self.parked_turns = rest;
        for parked in mine {
            if let Resumed::Waits(parked) = self.resume_parked(parked) {
                let ParkedTurn {
                    finished,
                    recurrent,
                    ..
                } = *parked;
                if let Some((hash, layers)) = recurrent {
                    if let Err(e) = self.model.stage_recurrent(parent.0, hash, layers) {
                        tracing::warn!(
                            slot = parent.0,
                            "handoff: a dropped checkpoint's state could not go back to its \
                             parent: {e}"
                        );
                    }
                }
                let _ = finished
                    .work
                    .event_tx
                    .send(TurnEvent::Error(ConversationError::Channel(
                        "the turn was checkpointed at its prefill's end and its slot was \
                         wound down before the card had ground to resume it"
                            .into(),
                    )));
            }
        }
    }

    /// Put `parked` back on its parent, carve its view and hand it to decode.
    fn resume_parked(&mut self, parked: ParkedTurn) -> Resumed {
        let parent_id = parked.parent();
        self.coverage_at("resume: parent", parent_id);
        // The K/V first: the one step the card can refuse for want of ground,
        // and nothing has changed if it does.
        let hot = match self.lift_checkpoint(&parked.warm) {
            Ok(hot) => hot,
            Err(e) if is_span_full(&e) || is_device_oom(&e) => {
                return Resumed::Waits(Box::new(parked));
            }
            Err(e) => {
                self.end_parked(parked.finished, ConversationError::Model(e));
                return Resumed::Done;
            }
        };
        self.coverage_at("resume: parent's K/V on the card", parent_id);
        let ParkedTurn {
            mut finished,
            sampled,
            view,
            warm: _,
            recurrent,
            bytes,
        } = parked;
        if let Some((hash, layers)) = recurrent {
            if let Err(e) = self.model.stage_recurrent(parent_id.0, hash, layers) {
                self.end_parked(finished, ConversationError::Model(e));
                return Resumed::Done;
            }
        }
        self.coverage_at("resume: parent staged", parent_id);
        // The turn's own content starts where the parent's does now — the
        // checkpoint cut it back there, and nothing runs on a parent whose turn
        // is checkpointed.
        let turn_start = match self.session.sequence_content_block_count(parent_id.0) {
            Ok(Some(n)) => n,
            Ok(None) => {
                self.end_parked(
                    finished,
                    ConversationError::Channel(format!(
                        "handoff: parent slot {parent_id} is not in the session"
                    )),
                );
                return Resumed::Done;
            }
            Err(e) => {
                self.end_parked(finished, ConversationError::Model(e));
                return Resumed::Done;
            }
        };
        if turn_start != view.turn_start_parent_blocks {
            tracing::warn!(
                slot = parent_id.0,
                turn_start,
                checkpointed_at = view.turn_start_parent_blocks,
                "handoff: the parent's content ends at a different block than the turn was \
                 checkpointed against"
            );
        }
        let placed = match self.session.inject_sealed_at_tail(parent_id.0, &hot) {
            Ok(placed) => placed,
            Err(e) => {
                self.end_parked(finished, ConversationError::Model(e));
                return Resumed::Done;
            }
        };
        if placed.was_cut() {
            self.end_parked(
                finished,
                ConversationError::Other(format!(
                    "handoff: the checkpointed tail's layers describe different token windows \
                     — {} chunk(s) cut, {} token(s) placed",
                    placed.cut_chunks, placed.tokens
                )),
            );
            return Resumed::Done;
        }
        self.coverage_at("resume: parent's K/V back", parent_id);
        // The turn's index rows never left the parent; its K/V is back to meet
        // them. A gap here is the last point it is attributable to the
        // checkpoint.
        if let Some(cov) = self.model.positional_coverage(parent_id.0) {
            let held = self.session.sequence_position(parent_id.0).unwrap_or(0);
            if cov != held {
                tracing::warn!(
                    slot = parent_id.0,
                    held,
                    coverage = cov,
                    "handoff: the resumed slot's index is {} position(s) {} its K/V",
                    cov.abs_diff(held),
                    if cov < held { "short of" } else { "past" }
                );
            }
        }
        let parent_blocks = self.session.sequence_block_count(parent_id.0).unwrap_or(0);
        let (view_id, borrowed) =
            match self.carve_view(parent_id, &[BlockRange::new(0, parent_blocks)]) {
                Ok(carved) => carved,
                Err(e) => {
                    self.end_parked(finished, e);
                    return Resumed::Done;
                }
            };
        self.coverage_at("resume: view carved", view_id);
        // Moved, not copied: the parent holds nothing while its turn runs, and
        // the turn's seal — or a discard — moves it back.
        if let Err(e) = self.model.move_recurrent(parent_id.0, view_id.0) {
            if let Err(free) = self.session.free_sequence(view_id.0) {
                tracing::warn!(
                    "handoff: failed to free view {view_id} after a failed move: {free}"
                );
            }
            self.sampling_states.remove(&view_id);
            self.end_parked(finished, ConversationError::Model(e));
            return Resumed::Done;
        }
        self.coverage_at("resume: view took the parent's state", view_id);
        self.slot_tokens.remove(&view_id);
        // The first sample carries the turn's own sampling state; the one the
        // carve seeded from the parent gives way to it.
        self.sampling_states.remove(&view_id);
        self.turn_views.insert(
            view_id,
            ViewState {
                original_borrowed: borrowed,
                turn_start_parent_blocks: turn_start,
                state_forked: true,
                holds_parent_state: true,
                ..view
            },
        );
        note("prefill handoff resume", || {
            format!(
                "view={} parent={} kv_bytes={bytes} waited_ms={}",
                view_id.0,
                parent_id.0,
                finished.turn_start.elapsed().as_millis()
            )
        });
        finished.work.sequence_id = view_id;
        self.finish_first_sample(finished, sampled.first, sampled.token);
        Resumed::Done
    }

    /// A checkpoint's warm K/V, every layer's, back on the card: on a CUDA
    /// device through the warm lift (`lift_warm_to_gpu`) — one plan over every
    /// layer and one scatter a ring slot, on the device's stream, rebuilding
    /// the resident records as an elevate does. One chunk band at a time it
    /// cost 0.6–1.2 s a turn on BlackWorld (2026-11-29).
    fn lift_checkpoint(&mut self, warm: &[SealedSequence]) -> candle::Result<Vec<SealedSequence>> {
        let device = self.session.device().clone();
        if !matches!(device, Device::Cuda(_)) {
            return self.session.sealed_to_gpu(warm);
        }
        let layers: Vec<Vec<&SealedSequence>> = warm.iter().map(|layer| vec![layer]).collect();
        let backings = self.session.backings();
        let ring = warm_lift_ring(&mut self.warm_lift_ring)?;
        let lifted = lift_warm_to_gpu(backings, ring, &device, &layers)?;
        Ok(lifted
            .layers
            .into_iter()
            .map(|mut layer| layer.remove(0))
            .collect())
    }

    /// End a checkpointed turn that cannot resume: its caller gets `error`.
    fn end_parked(&self, finished: FinishedPrefill, error: ConversationError) {
        tracing::warn!("handoff: a checkpointed turn could not resume: {error}");
        let _ = finished.work.event_tx.send(TurnEvent::Error(error));
    }
}
