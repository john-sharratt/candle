//! Judging a finished prefill at its handoff to decode, and checkpointing one
//! the decode floor cannot carry.
//!
//! The checkpoint is the reprojection's swap without the rebuild
//! (`reproject_prepare`): the turn's own blocks are snapshotted off its view,
//! the view's state moves onto the parent, the view is freed and the parent cut
//! back to where the turn began. What the swap re-injects at once, the
//! checkpoint holds in warm memory, and the parent's recurrent store — the
//! other ground the turn holds — is exported and parked beside it. The parent
//! keeps its index, live tail and all: the turn's rows stay there for the K/V
//! that comes back to meet them.
//!
//! Everything that can fail before the parent changes hands the turn to decode
//! as if it had never been judged; only a parent that cannot be cut back fails
//! the turn.

use super::*;
use crate::tuning::handoff::{LARGE_TOKENS, PARK_CHANCE};
use candle::Device;
use std::time::Instant;

/// A turn the handoff did not checkpoint, handed back to go on to decode.
pub(in crate::scheduler::prefill) type NotParked = Box<(FinishedPrefill, FirstSampled)>;

impl Scheduler {
    /// Checkpoint `finished` if the handoff judges it should be; otherwise hand
    /// it back, untouched, to go on to decode.
    pub(in crate::scheduler::prefill) fn park_at_handoff(
        &mut self,
        finished: FinishedPrefill,
        sampled: FirstSampled,
    ) -> Result<(), NotParked> {
        let view_id = finished.work.sequence_id;
        let view = match self.turn_views.get(&view_id).copied() {
            // A turn on a view of its own, which still holds a copy of its
            // parent's state rather than the state itself.
            Some(v) if v.state_forked && !v.holds_parent_state => v,
            _ => return Err(Box::new((finished, sampled))),
        };
        if !matches!(finished.work.seal_action, SealAction::Turn) || sampled.token.is_err() {
            return Err(Box::new((finished, sampled)));
        }
        // **A `High` or `Urgent` turn crosses into decode without delay**, in
        // every phase and whatever the floor; a band the engine cannot read is
        // taken as `High`.
        if !is_background(self.decode_priority_or_high(view_id)) {
            return Err(Box::new((finished, sampled)));
        }
        // A prefill phase — a backlog's or a timed period's — checkpoints every
        // background turn: its K/V and recurrent store leave the card for the
        // prompts it runs, and the backlog is what the decode phase resumes.
        // Otherwise the turn is judged.
        let judged = self.background_phase.phase == Phase::Prefill
            || parks(
                finished.work.tokens.len(),
                LARGE_TOKENS.count(),
                PARK_CHANCE.get(),
                self.decode_floor_holds_after(0),
                rand::random::<f64>(),
            );
        if !judged {
            return Err(Box::new((finished, sampled)));
        }
        self.checkpoint_turn(finished, sampled, view)
    }

    /// Checkpoint `finished`, the turn on `view`: its K/V tail to warm memory,
    /// its state to the parent and parked there, its view freed. A turn that
    /// cannot be checkpointed before the parent changes is handed back.
    pub(in crate::scheduler::prefill) fn checkpoint_turn(
        &mut self,
        finished: FinishedPrefill,
        sampled: FirstSampled,
        view: ViewState,
    ) -> Result<(), NotParked> {
        let started = Instant::now();
        let view_id = finished.work.sequence_id;
        let parent_id = view.parent_id;
        self.coverage_at("checkpoint: view", view_id);
        self.coverage_at("checkpoint: parent", parent_id);

        // ── nothing has changed yet: a failure goes on to decode ──
        //
        // The outstanding gap's rows go in place first, so the snapshot carries
        // them converted — as the reprojection's does.
        self.catch_up_outstanding_gap();
        self.coverage_at("checkpoint: view's gap caught up", view_id);
        let warm = match self.checkpoint_tail(view_id, view.turn_start_parent_blocks) {
            Ok(warm) => warm,
            Err(e) => {
                tracing::warn!(
                    seq = view_id.0,
                    "handoff: the turn's K/V could not be checkpointed, so it goes on to \
                     decode: {e}"
                );
                return Err(Box::new((finished, sampled)));
            }
        };
        let bytes = sealed_total_bytes(&warm);
        self.coverage_at("checkpoint: view's K/V in warm memory", view_id);
        // The view's state — the turn's prefill in its recurrent store and its
        // index rows — goes to the parent, which keeps it while the turn waits.
        if let Err(e) = self.model.move_recurrent(view_id.0, parent_id.0) {
            tracing::warn!(
                seq = view_id.0,
                "handoff: the turn's state could not move to its parent, so it goes on to \
                 decode: {e}"
            );
            return Err(Box::new((finished, sampled)));
        }
        self.coverage_at("checkpoint: parent took the view's state", parent_id);
        let exported = match self.model.export_recurrent(parent_id.0) {
            Ok(exported) => exported,
            Err(e) => {
                // Back where it was, and on to decode as if never judged.
                if let Err(back) = self.model.move_recurrent(parent_id.0, view_id.0) {
                    tracing::error!(
                        seq = view_id.0,
                        "handoff: the turn's state could not return to its view after a \
                         failed export ({e}): {back}"
                    );
                }
                return Err(Box::new((finished, sampled)));
            }
        };

        // ── the parent holds the turn's state: the view goes ──
        self.turn_views.remove(&view_id);
        if let Err(e) = self.session.free_sequence(view_id.0) {
            tracing::warn!("handoff: failed to free turn view {view_id}: {e}");
        }
        if let Err(e) = self.model.release_sequence(view_id.0) {
            tracing::warn!("handoff: failed to release turn view {view_id}: {e}");
        }
        self.slot_tokens.remove(&view_id);
        self.purge_freed_slot_scheduling_state(view_id);
        self.coverage_at("checkpoint: parent after the view freed", parent_id);
        if let Err(e) = self
            .session
            .truncate_sequence_to_blocks(parent_id.0, view.turn_start_parent_blocks)
        {
            // The view and its K/V are gone and the parent cannot be cut back
            // to meet them again: the turn ends here, with the reason.
            let _ = finished
                .work
                .event_tx
                .send(TurnEvent::Error(ConversationError::Model(e)));
            return Ok(());
        }
        self.coverage_at("checkpoint: parent cut back", parent_id);
        // Parked only once exported: a store the model keeps is a store resume
        // finds where it was.
        let recurrent = match exported {
            Some((hash, layers)) => match self.model.park_recurrent(parent_id.0) {
                Ok(true) => Some((hash, Arc::from(layers))),
                Ok(false) => None,
                Err(e) => {
                    tracing::warn!(
                        slot = parent_id.0,
                        "handoff: the parent's recurrent store stays on the card: {e}"
                    );
                    None
                }
            },
            None => None,
        };
        self.coverage_at("checkpoint: parent parked", parent_id);
        note("prefill handoff checkpoint", || {
            format!(
                "view={} parent={} prompt_tokens={} kv_bytes={bytes} recurrent={}",
                view_id.0,
                parent_id.0,
                finished.work.tokens.len(),
                recurrent.is_some()
            )
        });
        self.parked_turns.push_back(ParkedTurn {
            finished,
            sampled,
            view,
            warm,
            recurrent,
            bytes,
        });
        // Half the round trip the automatic cycle is sized from.
        self.auto_periods.checkpoint_cost(started.elapsed());
        self.auto_periods.checkpointed += 1;
        Ok(())
    }

    /// The turn's own blocks off `view`, from `from_block` on, copied to warm
    /// memory. Reads only: the view is as it was if this fails.
    fn checkpoint_tail(
        &mut self,
        view: SequenceId,
        from_block: usize,
    ) -> Result<Vec<SealedSequence>, candle::Error> {
        // A windowed creep's per-layer skew is reconciled first, so every
        // layer's snapshot covers the same blocks.
        self.session.reconcile_block_counts(view.0)?;
        let tail = self.session.snapshot_sequence_tail(view.0, from_block)?;
        // On the card, each layer's tail goes down as one gather and one copy
        // through the scheduler's pinned scratch (the hot→warm path), not as
        // a locked copy per chunk band: across every layer a turn's tail is
        // ~a thousand bands, which one at a time cost ~0.45 s a turn on
        // BlackWorld (2026-11-29).
        let device = self.session.device().clone();
        let Device::Cuda(cuda) = &device else {
            return self.session.sealed_to_cpu(&tail);
        };
        let stream = cuda.cuda_stream();
        self.session
            .backings()
            .iter()
            .zip(&tail)
            .map(|(backing, layer)| {
                backing
                    .migrate_sealed_to_cpu_batch_async(
                        &device,
                        &stream,
                        &mut self.quantize_pinned_scratch,
                        &[layer],
                    )
                    .map(|mut warm| warm.remove(0))
            })
            .collect()
    }
}
