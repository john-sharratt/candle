//! Persists a slot's live recurrent memory as its timeline's snapshot, outside
//! a seal.
//!
//! A seal writes the snapshot of the turn it seals. A merge
//! (`docs/fork_and_merge.md` §5.3) changes a trunk's memory without sealing
//! anything: it catches the memory up over the fork's turns, and re-records the
//! trunk's tail under new indices. The snapshot the trunk sealed last then
//! describes a memory that has not taken the fork in, at an index that may no
//! longer be the trunk's head — a restart would install it and the trunk would
//! hold K/V its recurrent layers never saw. So the merge asks for the live
//! memory to be written as the snapshot of the trunk's head turn, which is the
//! state the next turn continues from.

use super::*;

impl Scheduler {
    /// Write `sequence_id`'s live recurrent memory as its timeline's snapshot
    /// at `turn_index`. `Ok(false)` when the model carries no recurrent memory,
    /// the slot has no conversation, or the timeline is transient — a
    /// transient timeline's snapshots are dropped on arrival, so none is
    /// exported.
    pub(super) fn handle_snapshot_recurrent(
        &mut self,
        sequence_id: SequenceId,
        turn_index: u32,
    ) -> Result<bool, ConversationError> {
        if !self.model.carries_recurrent_state() {
            return Ok(false);
        }
        let (Some(conversation), Some(target)) = (
            self.slot_conversations.get(&sequence_id).cloned(),
            self.slot_targets.get(&sequence_id).copied(),
        ) else {
            return Ok(false);
        };
        if conversation.read().is_timeline_transient(target.timeline) {
            return Ok(false);
        }
        // The two recurrences exported together, as a seal exports them: one
        // state, one token count.
        let aux = self
            .model
            .export_aux_state(sequence_id.0)
            .map_err(ConversationError::Model)?
            .unwrap_or_default();
        let Some((schedule_hash, layers)) = self
            .model
            .export_recurrent(sequence_id.0)
            .map_err(ConversationError::Model)?
        else {
            return Ok(false);
        };
        let payload = SnapshotPayload {
            timeline_id: target.timeline.raw(),
            turn_index,
            schedule_hash,
            layers: layers.into_iter().map(SnapshotLayer::from).collect(),
            aux,
        };
        // Recorded as a seal records it, so the slot's store is parked against
        // this snapshot once it is durable, and comes back from it.
        self.sealed_snapshots
            .insert(sequence_id, (target.timeline, turn_index));
        conversation.enqueue_recurrent_snapshot(target.timeline, payload);
        Ok(true)
    }
}
