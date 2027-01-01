//! An idle conversation's recurrent state lives in its record, not on the device.
//!
//! A conversation keeps its slot between turns for minutes, and on a hybrid
//! its recurrent store with it — on blackworld (2026-10-18) 155 regions,
//! 2.37 GB, mostly held by conversations no forward was running. The seal
//! already writes that state to the substrate: the store is exported at the
//! turn's seal, after its closing tail has been prefilled, and the slot then
//! sits idle holding exactly what the record holds. So once the record is
//! durable the store is dropped ([`ManagedBatchedModel::park_recurrent`]), and
//! the slot's next use stages the state back from the record
//! ([`Scheduler::unpark_from_record`]) — no host copy kept in between, and no
//! readback beyond the seal's own. The record is read by the thread that submits
//! the slot's next turn, before it sends the turn
//! ([`Conversation::read_ahead_parked`]), and here only for a use that came
//! another way.

use super::*;

impl Scheduler {
    /// Drop the store of every idle slot whose last seal the persistence layer
    /// now reports durable. A slot back in a forward since its seal is left
    /// alone: its next seal is what will park it.
    pub(super) fn park_durable_states(&mut self) {
        if self.sealed_snapshots.is_empty() {
            return;
        }
        let durable: HashSet<(TimelineId, u32)> = self
            .distinct_substrates()
            .iter()
            .flat_map(|c| c.drain_durable_snapshots())
            .collect();
        if durable.is_empty() {
            return;
        }
        let reached: Vec<SequenceId> = self
            .sealed_snapshots
            .iter()
            .filter(|(_, sealed)| durable.contains(sealed))
            .map(|(&slot, _)| slot)
            .collect();
        for slot in reached {
            let Some(sealed) = self.sealed_snapshots.remove(&slot) else {
                continue;
            };
            if !self.slot_idle(slot) {
                continue;
            }
            let Some(conversation) = self.slot_conversations.get(&slot).cloned() else {
                continue;
            };
            match self.model.park_recurrent(slot.0) {
                Ok(true) => {
                    let (timeline, turn) = sealed;
                    self.parked_at
                        .insert(slot, conversation.note_parked(slot, timeline, turn));
                    tracing::debug!(
                        target: "candle_conversation::scheduler::recurrent_park",
                        slot = slot.0,
                        "an idle slot's recurrent state is parked in its record"
                    );
                }
                Ok(false) => {}
                Err(e) => tracing::warn!("failed to park slot {slot}'s recurrent state: {e}"),
            }
        }
    }

    /// Whether `slot`'s timeline is marked unresumed — content read and never
    /// extended, which no slot continues — so its state is never read after a
    /// seal. Not a transient timeline: that one persists nothing, but its turns
    /// may continue in-process on the same slot.
    fn never_resumed(&self, slot: SequenceId) -> bool {
        match (
            self.slot_conversations.get(&slot),
            self.slot_targets.get(&slot),
        ) {
            (Some(conversation), Some(target)) => {
                conversation.read().is_timeline_unresumed(target.timeline)
            }
            _ => false,
        }
    }

    /// Drop a just-sealed slot's store when its timeline is unresumed. Such a
    /// timeline writes no snapshot, so the durable signal that parks
    /// every other slot never comes for it, and its store stood until the slot
    /// was released — minutes, for an ingested document.
    pub(super) fn park_never_resumed(&mut self, slot: SequenceId) {
        if !self.never_resumed(slot) || !self.slot_idle(slot) {
            return;
        }
        self.sealed_snapshots.remove(&slot);
        if let Err(e) = self.model.park_recurrent(slot.0) {
            tracing::warn!("failed to park slot {slot}'s recurrent state: {e}");
        }
    }

    /// Note which slots are idle now and since when, keeping the earliest
    /// time each was seen idle and forgetting a slot that ran again.
    pub(super) fn observe_idle_slots(&mut self, now: Instant) {
        let idle: Vec<SequenceId> = self
            .slot_conversations
            .keys()
            .copied()
            .filter(|&s| self.slot_idle(s))
            .collect();
        self.idle_since.retain(|s, _| idle.contains(s));
        for slot in idle {
            self.idle_since.entry(slot).or_insert(now);
        }
        self.rest_idle_hits();
    }

    /// Let go of the block every idle conversation's hit tables stand in
    /// ([`ManagedBatchedModel::rest_hits`]): nothing is counted for a conversation
    /// nobody is writing to, and it keeps its slot for minutes. Its next turn is
    /// projected before it runs, and the projection declares its rounds in a block
    /// taken then.
    pub(super) fn rest_idle_hits(&self) {
        let mut rested = 0usize;
        for &slot in self.slot_conversations.keys() {
            if !self.slot_idle(slot) {
                continue;
            }
            match self.model.rest_hits(slot.0) {
                Ok(held) => rested += usize::from(held),
                Err(e) => tracing::warn!("slot {slot}'s hit tables were not let go of: {e}"),
            }
        }
        if rested > 0 {
            tracing::debug!(
                target: "candle_conversation::scheduler::recurrent_park",
                rested,
                "idle conversations let go of their hit tables"
            );
        }
    }

    /// The idle slots as last observed: how many, the tokens of K/V they
    /// hold, and how long they have stood idle — the median and the longest.
    pub(super) fn idle_census(&self, now: Instant) -> String {
        let mut idle: Vec<Duration> = self
            .idle_since
            .values()
            .map(|&t| now.saturating_duration_since(t))
            .collect();
        idle.sort();
        let tokens: usize = self
            .idle_since
            .keys()
            .map(|s| self.session.sequence_offset(s.0).unwrap_or(0))
            .sum();
        let at = |q: usize| idle.get(q).map_or(0, |d| d.as_secs());
        format!(
            "slots={} tokens={} p50={}s max={}s",
            idle.len(),
            tokens,
            at(idle.len() / 2),
            at(idle.len().saturating_sub(1)),
        )
    }

    /// Whether nothing is running or waiting on `slot`: no turn view carved
    /// from it, no decode or prefill of its own, no section ingest, and no
    /// ephemeral fork waiting for it — none of what `slot_doing` names.
    pub(super) fn slot_idle(&self, slot: SequenceId) -> bool {
        self.slot_doing(slot).is_empty()
    }

    /// Stage `slot`'s state back from its record if it is parked, before
    /// anything reads it. A parked slot whose record cannot be read is an
    /// error, not a slot that starts over: that would read fluently and
    /// remember nothing.
    pub(super) fn unpark_from_record(&mut self, slot: SequenceId) -> Result<(), ConversationError> {
        if !self.model.recurrent_parked(slot.0) {
            return Ok(());
        }
        // A never-resumed timeline has no record of its own, and its lineage's
        // would be some ancestor's state: wrong for a slot that continued it.
        if self.never_resumed(slot) {
            return Err(ConversationError::Channel(format!(
                "slot {slot} continues a timeline marked unresumed; its recurrent \
                 state was dropped at its last seal"
            )));
        }
        // **Only what parking dropped comes back: the GDN layers.** The slot
        // kept its PLE history and its QSA index, so the record's aux blob —
        // which a resume installs into an empty slot — must not be laid over
        // them: installed on 3432 it put a second copy of the index on a live
        // one, and every wave after found the index 602 tokens off its K/V.
        // And from this slot's own record, at the turn it parked at, never an
        // ancestor's through the lineage.
        let began = Instant::now();
        let mut read_ahead = false;
        let staged = match (
            self.parked_at.get(&slot).cloned(),
            self.slot_conversations.get(&slot).cloned(),
        ) {
            (Some(parked), Some(conversation)) => {
                let turn = parked.turn;
                let ahead = parked.take_read();
                read_ahead = ahead.is_some();
                let record = match ahead {
                    Some(payload) => Ok(Some(payload)),
                    None => conversation.read_recurrent_snapshot(parked.timeline),
                };
                match record {
                    Ok(Some(payload)) if payload.turn_index == turn => {
                        // Moved, not copied — see `restore_recurrent_state`.
                        let schedule_hash = payload.schedule_hash;
                        let layers: Vec<ExportedLayerState> = payload
                            .layers
                            .into_iter()
                            .map(ExportedLayerState::from)
                            .collect();
                        self.model
                            .stage_recurrent(slot.0, schedule_hash, Arc::from(layers))
                            .map_err(ConversationError::Model)
                            .map(|_| ())
                    }
                    Ok(Some(payload)) => Err(ConversationError::Channel(format!(
                        "slot {slot} parked at turn {turn} but its record holds turn {}",
                        payload.turn_index
                    ))),
                    Ok(None) => Err(ConversationError::Channel(format!(
                        "slot {slot} parked at turn {turn} but its record holds no snapshot"
                    ))),
                    Err(e) => Err(e),
                }
            }
            _ => Err(ConversationError::Channel(format!(
                "slot {slot} is parked with no record of where"
            ))),
        };
        if let Err(e) = staged {
            return Err(ConversationError::Channel(format!(
                "slot {slot}'s recurrent state is parked and its record could not be read back: {e}"
            )));
        }
        self.parked_at.remove(&slot);
        if self.model.recurrent_parked(slot.0) {
            return Err(ConversationError::Channel(format!(
                "slot {slot}'s recurrent state is parked and its record could not be read back"
            )));
        }
        tracing::debug!(
            target: "candle_conversation::scheduler::recurrent_park",
            slot = slot.0,
            read_ahead,
            took_us = began.elapsed().as_micros() as u64,
            "a parked slot's recurrent state is staged from its record"
        );
        Ok(())
    }
}
