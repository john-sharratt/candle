//! Queues and runs the reprojections that a decode triggers, which rebuild a
//! view's context from fresh provenance and fold the gap-fill into one shared
//! forward.
//!
//! Every trigger goes through one queue that deduplicates the pending views, so
//! its invariants live in one place. Preparation scores the view and injects its
//! sealed prefix. One batched gap-fill forward then computes the boundary glue for
//! every prepared view together, which amortises the fixed cost of a forward
//! across them. Each view is completed afterwards, independently. Ground refused
//! before a view's state has moved skips that reprojection and lets the turn go
//! on, since failing a live turn over a full span is worse than a slightly stale
//! view.

use std::time::{Duration, Instant};

use super::*;
use crate::scheduler::prefill::is_background;
use crate::scheduler::{ReprojectFront, ReprojectInFlight};
use crate::tuning::projection::{cooloff_of, crowd_wait, layout_rest, paced, COOLOFF_PCT};

impl Scheduler {
    /// Log the expert-pipeline cost of one gap-fill wave as a before/after
    /// counter delta: expert activations routed by the forward, VRAM hit rate,
    /// DMA traffic, and Markov-prediction precision. This is the ground truth
    /// for why a glue forward costs what it does — a low hit rate means the
    /// expert GEMMs' workers pulled the missing experts across PCIe from pinned
    /// memory, and `cold_misses` counts the ones they waited on the stager for.
    pub(super) fn log_glue_expert_telemetry(
        before: &PipelineStats,
        after: &PipelineStats,
        glue_ms: u64,
        glue_tokens: usize,
    ) {
        let hits = after.expert_hits.saturating_sub(before.expert_hits);
        let misses = after.expert_misses.saturating_sub(before.expert_misses);
        let activations = hits + misses;
        let predicted_hits = after.predicted_hits.saturating_sub(before.predicted_hits);
        let predicted_total = after.predicted_total.saturating_sub(before.predicted_total);
        let pct = |num: usize, den: usize| {
            if den == 0 {
                100.0
            } else {
                100.0 * num as f64 / den as f64
            }
        };
        tracing::trace!(
            target: "candle_conversation::scheduler::reproject",
            glue_ms,
            glue_tokens,
            activations,
            hits,
            misses,
            hit_rate_pct = format!("{:.1}", pct(hits, activations)).as_str(),
            worker_promotions = after.worker_promotions.saturating_sub(before.worker_promotions),
            ahead_claims = after.ahead_claims.saturating_sub(before.ahead_claims),
            pred_precision_pct =
                format!("{:.1}", pct(predicted_hits, predicted_total)).as_str(),
            cold_misses = after.worker_cold.saturating_sub(before.worker_cold),
            ahead_mb = after.ahead_bytes.saturating_sub(before.ahead_bytes) >> 20,
            resident_mb = after.resident_vram_bytes >> 20,
            "gap-fill wave: expert telemetry",
        );
    }

    /// Render a profile snapshot as one compact `name=totalms/count` list,
    /// sorted by total time descending, for a single trace line.
    pub(super) fn format_profile_spans(snap: &ProfileSnapshot) -> String {
        let mut entries = snap.entries.clone();
        entries.sort_by(|a, b| b.1.total_cmp(&a.1));
        entries
            .iter()
            .map(|(name, total_ms, count)| format!("{name}={total_ms:.1}ms/{count}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Queue a view for reprojection at the next drain, deduplicating against
    /// entries already pending. Every reprojection trigger — cadence,
    /// punctuation, an opening's stride, a played-back turn's script — enqueues through
    /// here so the queue's invariants live in one place. An associated fn over
    /// the queue field (not `&mut self`) so trigger sites that hold a
    /// `DecodeState` borrow can still call it.
    pub(in super::super) fn queue_reprojection(pending: &mut Vec<SequenceId>, seq_id: SequenceId) {
        if !pending.contains(&seq_id) {
            pending.push(seq_id);
        }
    }

    /// How long `view`'s reprojection may wait for a batch after the last: its
    /// band's cool-off (`cooloff_of`), stretched to `share` of the last
    /// batch's time where that is longer — or none for a played-back turn,
    /// whose reprojections fall where its recording's did, or a view that is
    /// neither decoding nor held at its opening. A decoding one waits for the
    /// turns beside it as well (`Self::crowd`).
    fn patience(&self, view: SequenceId, share: f64) -> Duration {
        let waits = self.awaiting_opening(view).is_some()
            || self
                .active_decodes
                .get(&view)
                .is_some_and(|d| d.recorded_reply.is_none());
        if !waits {
            return Duration::ZERO;
        }
        let crowd = match self.active_decodes.contains_key(&view) {
            true => self.crowd(),
            false => Duration::ZERO,
        };
        self.reprojection_cooloff
            .wait(share, cooloff_of(self.decode_priority_or_high(view)))
            .max(crowd)
    }

    /// What a decoding turn waits for the others that decode beside it, so
    /// what they bring is laid out and read together ([`crowd_wait`]). A
    /// background turn is no crowd: it rides few of a person's steps
    /// (`urgent_hold`).
    fn crowd(&self) -> Duration {
        let live = self
            .active_decodes
            .iter()
            .filter(|(&id, d)| !d.finished && !is_background(self.decode_priority_or_high(id)))
            .count();
        crowd_wait(live.saturating_sub(1))
    }

    /// Of `relayouts`, those whose slot has stood its rest since it was last
    /// laid out ([`layout_rest`]); the rest are queued again. Only a live
    /// decode rests: a played-back turn's layouts fall where its recording's
    /// did.
    fn rested(&mut self, relayouts: Vec<SequenceId>) -> Vec<SequenceId> {
        let rest = layout_rest().max(self.crowd());
        let (due, waiting): (Vec<SequenceId>, Vec<SequenceId>) =
            relayouts.into_iter().partition(|v| {
                let live = self
                    .active_decodes
                    .get(v)
                    .is_some_and(|d| !d.finished && d.recorded_reply.is_none());
                let laid = self
                    .turn_views
                    .get(v)
                    .and_then(|view| self.slot_projection_state.get(&view.parent_id))
                    .and_then(|slot| slot.laid_at);
                !live || laid.is_none_or(|at| at.elapsed() >= rest)
            });
        for view in waiting {
            Self::queue_reprojection(&mut self.pending_relayouts, view);
        }
        due
    }

    /// Of `views`, the ones that are due and the ones still writing the tokens
    /// that stand between one layout and the next ([`paced`]). Only a live
    /// decode is paced: a played-back turn's fall where its recording's did.
    fn keeping_pace(&self, views: Vec<SequenceId>) -> (Vec<SequenceId>, Vec<SequenceId>) {
        views.into_iter().partition(|v| {
            self.active_decodes
                .get(v)
                .filter(|d| !d.finished && d.recorded_reply.is_none())
                .is_none_or(|d| paced(d.laid_out_at, d.generated_tokens.len()))
        })
    }

    /// Drain the queue of views whose decoded count crossed an
    /// `every_n_tokens` boundary, as one batch (`reproject_batch`).
    ///
    /// Each entry triggers a provenance scan + projection + view swap; on
    /// success the view's `SequenceId` changes (the new id is internal
    /// to the scheduler — never visible to the caller).  Failures mark
    /// the view as finished with an error event.
    ///
    /// **The queue waits out the cool-off** — each turn its band's
    /// (`projection.cooloff_<band>_ms`), after the last batch ended — so the
    /// turns that come due meanwhile share one batch. It runs once its most
    /// impatient turn's wait is up (`Self::patience`).
    pub(in super::super) fn drain_pending_reprojections(&mut self) {
        // What the last step read on its way is held before anything is laid out.
        self.land_heads();
        if self.pending_reprojections.is_empty() && self.pending_relayouts.is_empty() {
            return;
        }
        let share = COOLOFF_PCT.get();
        let wait = self
            .pending_reprojections
            .iter()
            .chain(&self.pending_relayouts)
            .map(|&v| self.patience(v, share))
            .min()
            .unwrap_or(Duration::ZERO);
        if !self.reprojection_cooloff.due(Instant::now(), wait) {
            return;
        }
        let _t_drain = super::super::PhaseTimer::new("drain_reprojections");
        let _diag = decode_diag::reproject_span();
        let pending = std::mem::take(&mut self.pending_reprojections);
        // A view reprojected whole has its range laid out by that too.
        let relayouts: Vec<SequenceId> = std::mem::take(&mut self.pending_relayouts)
            .into_iter()
            .filter(|v| !pending.contains(v))
            .collect();
        // Both keep the turn's pace, and a re-layout rests a while from the last.
        let (pending, waiting) = self.keeping_pace(pending);
        for view in waiting {
            Self::queue_reprojection(&mut self.pending_reprojections, view);
        }
        let (relayouts, waiting) = self.keeping_pace(relayouts);
        for view in waiting {
            Self::queue_reprojection(&mut self.pending_relayouts, view);
        }
        let relayouts = self.rested(relayouts);
        for view in pending.iter().chain(&relayouts) {
            if let Some(d) = self.active_decodes.get_mut(view) {
                d.laid_out_at = Some(d.generated_tokens.len());
            }
        }

        // Phase 1 — prepare each view: provenance scan + projection + tier elevate +
        // inject the sealed prefix + build the gap-fill descriptor. Removes the
        // view's `DecodeState` into the in-flight; does NOT fire the forward. A
        // re-layout prepares the same rebuild over the slot's last segments.
        let mut inflights: Vec<ReprojectInFlight> = Vec::new();
        let t_relayouts = Instant::now();
        let laid_out = relayouts.len();
        let work = pending
            .into_iter()
            .map(|v| (v, false))
            .chain(relayouts.into_iter().map(|v| (v, true)));
        // Each turn's front, one after another, gathered for the batch; a
        // re-layout prepares on its own.
        let mut fronts: Vec<ReprojectFront> = Vec::new();
        let mut prepared: Vec<(
            SequenceId,
            Result<Option<ReprojectInFlight>, ConversationError>,
        )> = Vec::new();
        for (view_id, relayout) in work {
            // The view may have finished (EOS/health) between trigger and
            // drain; an opening stopped at a boundary is reprojected like a
            // decoding view (`held_turn`).
            let decoding = self
                .active_decodes
                .get(&view_id)
                .is_some_and(|s| !s.finished);
            if !decoding && self.awaiting_opening(view_id).is_none() {
                continue;
            }
            // A request's first reading is scored and the turn submitted again
            // with the seeds (`first_reading`), not reprojected.
            if self
                .awaiting_opening(view_id)
                .is_some_and(|p| p.work.rereads)
            {
                self.read_first(view_id);
                continue;
            }
            if decode_diag::fresh() {
                self.diag_forget_placement(view_id);
            }
            match relayout {
                true => prepared.push((view_id, self.relayout_view_prepare(view_id))),
                false => match self.reproject_front(view_id) {
                    Ok(Some(front)) => fronts.push(front),
                    other => prepared.push((view_id, other.map(|_| None))),
                },
            }
        }
        // The first readings that stopped are chosen for together, off this thread.
        self.choose_first_files();
        // The batch: every front's scan side by side, then each one's selection.
        // A drain that prepared nothing — every view finished or read first —
        // was no batch, and starts no cool-off. One of re-layouts alone was:
        // what comes due in the cool-off after it reads its sections together.
        if !fronts.is_empty() {
            let t_batch = Instant::now();
            prepared.extend(self.prepare_fronts(fronts));
            self.reprojection_cooloff.ran(t_batch, Instant::now());
        } else if laid_out > 0 {
            self.reprojection_cooloff.ran(t_relayouts, Instant::now());
        }
        for (view_id, prepared) in prepared {
            match prepared {
                Ok(Some(inflight)) => inflights.push(inflight),
                // Nothing to swap — a selection the slot already holds, or no
                // ground for a scan: the turn goes on as it stood.
                Ok(None) => self.resume_unreprojected(view_id),
                // **Refused ground before the turn's state moved: skip, not
                // fail.** A reprojection is a refresh of a view the turn is
                // still on, and nothing of that view has changed yet, so the
                // turn goes on and a later trigger tries again — where failing
                // it ended a live turn because the span was full that moment
                // (`.5`, 2026-10-18).
                Err(e) if self.turn_reading(view_id).is_some() && is_ground_refusal(&e) => {
                    tracing::warn!(
                        target: "candle_conversation::scheduler::reproject",
                        view_id = view_id.0, err = %e,
                        "reprojection skipped: no ground for it now; the turn goes on on its view"
                    );
                    self.resume_unreprojected(view_id);
                }
                Err(e) => {
                    tracing::warn!(
                        target: "candle_conversation::scheduler::reproject",
                        view_id = view_id.0, err = %e,
                        "reprojection prepare failed; aborting the turn on this view"
                    );
                    // A failure before prepare took the turn's state leaves it
                    // here to fail; one after has told the turn already
                    // (`reproject_abandon.rs`).
                    self.fail_turn_in_place(view_id, e);
                }
            }
        }
        if inflights.is_empty() {
            return;
        }

        // Phase 2 — the cross-conversation wave: ONE batched multi-slot gap-fill
        // forward computes every prepared conversation's boundary glue at once,
        // amortising the per-forward fixed cost (MoE expert loads, layer loop,
        // launch) across all of them.
        let plan_refs: Vec<&super::super::projection_assembler::GapFillPlan> =
            inflights.iter().map(|i| &i.plan).collect();
        let glue_total: usize = inflights.iter().map(|i| i.plan.n_glue_tokens).sum();
        tracing::trace!(
            target: "candle_conversation::scheduler::reproject",
            n_slots = inflights.len(),
            glue_total,
            "gap-fill wave: batched multi-slot forward",
        );
        // Snapshot the expert-pipeline counters so the wave's cost can be
        // reported as a delta: how many expert activations this forward routed,
        // how many were VRAM-resident (hits) vs fetched by the expert GEMMs'
        // workers from pinned memory or the stager (misses), and how well
        // the Markov predictor pre-staged them. `None` on dense models — and
        // where no plan holds glue, since no forward runs: each read settles
        // the pipeline thread, which most relayouts would wait on for nothing.
        let fires = glue_total > 0;
        let expert_before = match fires {
            true => self.model.expert_stats(),
            false => None,
        };
        // With `--features profile`, drain the kernel-span accumulators built up
        // by decode waves since the last drain, so the post-forward snapshot
        // attributes spans to this glue forward alone.
        if cfg!(feature = "profile") && fires {
            let decode_spans = self.model.snapshot_profiles();
            if !decode_spans.entries.is_empty() {
                tracing::debug!(
                    target: "candle_conversation::scheduler::reproject",
                    spans = %Self::format_profile_spans(&decode_spans),
                    "decode kernel spans since last wave",
                );
            }
        }
        let t_fire = std::time::Instant::now();
        if let Err(e) = super::super::projection_assembler::fire_gap_fill_batch(
            &mut self.session,
            &*self.model,
            &plan_refs,
        ) {
            tracing::warn!(
                target: "candle_conversation::scheduler::reproject",
                err = %e, n = inflights.len(),
                "batched gap-fill forward failed; aborting decode for all prepared views"
            );
            for inflight in inflights {
                // Its assembly recorded the glue pieces as placed; unfilled,
                // they are zero chunks no later rebuild may keep.
                if let Some(state) = self.slot_projection_state.get_mut(&inflight.plan.parent_id) {
                    state.placed_pieces.clear();
                }
                let _ =
                    inflight
                        .turn
                        .event_tx()
                        .send(TurnEvent::Error(ConversationError::Channel(format!(
                            "gap-fill wave forward failed: {e}"
                        ))));
            }
            return;
        }
        // The batched gap-fill forward time — for the wave it's shared across all
        // slots, so each view's reproject log reports the same `glue_ms`.
        let glue_ms = t_fire.elapsed().as_millis() as u64;
        super::super::REPROJ_GLUE_US.fetch_add(
            t_fire.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        if let Some(before) = expert_before {
            if let Some(after) = self.model.expert_stats() {
                Self::log_glue_expert_telemetry(&before, &after, glue_ms, glue_total);
            }
        }
        // Kernel-span breakdown of the glue forward — populated only when built
        // with `--features profile` (snapshot also clears the accumulators, so
        // each wave reports its own spans).
        if cfg!(feature = "profile") && fires {
            let glue_spans = self.model.snapshot_profiles();
            if !glue_spans.entries.is_empty() {
                tracing::debug!(
                    target: "candle_conversation::scheduler::reproject",
                    glue_ms,
                    spans = %Self::format_profile_spans(&glue_spans),
                    "gap-fill wave: kernel spans",
                );
            }
        }

        // Phase 3 — complete each view: finish (deferred user + restore tail) +
        // carve the new view + re-key. Independent per view.
        self.step_census.laid_out();
        for inflight in inflights {
            let view_id = inflight.view_id;
            if let Err(e) = self.reproject_view_complete(inflight, glue_ms) {
                tracing::warn!(
                    target: "candle_conversation::scheduler::reproject",
                    view_id = view_id.0, err = %e,
                    "reprojection complete failed; decode for this view ends"
                );
            }
        }
    }
}
