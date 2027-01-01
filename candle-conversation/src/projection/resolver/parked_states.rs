//! Which slots' recurrent states are parked in their records, where the thread
//! that submits a slot's next turn finds it, and the record as that thread read
//! it.
//!
//! An idle slot's state is dropped from the device once its record is durable
//! and staged back at its next use (`scheduler::recurrent_park`). The record is
//! tens of megabytes: read and decoded on the scheduler thread it held every
//! decode for some 60 ms a turn submitted. The submitting thread waits for its
//! turn anyway, so it reads the record before it sends the turn
//! ([`Conversation::read_ahead_parked`]), and the scheduler finds it read.
//!
//! **The scheduler decides what is parked; this only names it.** It holds each
//! [`ParkedState`] for as long as the slot is parked, and a state let go of —
//! staged, or its slot freed — takes its read record with it: what stands here
//! is a weak reference. A slot nobody read ahead for is read by the scheduler
//! itself, as is one whose record did not read, so the failure is reported
//! where it matters.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use crate::persistence::record::SnapshotPayload;
use crate::projection::{Conversation, TimelineId};
use crate::sequence_handle::SequenceId;

/// One parked slot's state: the turn of its timeline it was dropped at, which
/// its record holds, and the record once somebody has read it ahead.
pub(crate) struct ParkedState {
    pub(crate) timeline: TimelineId,
    pub(crate) turn: u32,
    read: Mutex<Option<SnapshotPayload>>,
}

impl ParkedState {
    /// The record as it was read ahead, for the one who stages it.
    pub(crate) fn take_read(&self) -> Option<SnapshotPayload> {
        self.read.lock().unwrap().take()
    }
}

/// The parked slots of one substrate's conversations.
#[derive(Default)]
pub(super) struct ParkedStates(Mutex<HashMap<SequenceId, Weak<ParkedState>>>);

impl ParkedStates {
    fn name(&self, slot: SequenceId, state: &Arc<ParkedState>) {
        let mut slots = self.0.lock().unwrap();
        slots.retain(|_, s| s.strong_count() > 0);
        slots.insert(slot, Arc::downgrade(state));
    }

    fn of(&self, slot: SequenceId) -> Option<Arc<ParkedState>> {
        self.0.lock().unwrap().get(&slot)?.upgrade()
    }
}

impl Conversation {
    /// `slot`'s state was dropped at `turn` of `timeline`, whose record is
    /// durable. The state is parked for as long as what this returns is held.
    pub(crate) fn note_parked(
        &self,
        slot: SequenceId,
        timeline: TimelineId,
        turn: u32,
    ) -> Arc<ParkedState> {
        let state = Arc::new(ParkedState {
            timeline,
            turn,
            read: Mutex::new(None),
        });
        self.parked.name(slot, &state);
        state
    }

    /// Read `slot`'s record if its state is parked, on this thread, for the
    /// scheduler to stage without reading it. Called by whoever is about to
    /// give the slot work. Nothing is kept unless the record holds the turn the
    /// slot was parked at.
    pub(crate) fn read_ahead_parked(&self, slot: SequenceId) {
        let Some(state) = self.parked.of(slot) else {
            return;
        };
        if state.read.lock().unwrap().is_some() {
            return;
        }
        match self.read_recurrent_snapshot(state.timeline) {
            Ok(Some(payload)) if payload.turn_index == state.turn => {
                *state.read.lock().unwrap() = Some(payload);
            }
            Ok(_) => {}
            Err(e) => tracing::debug!(
                target: "candle_conversation::scheduler::recurrent_park",
                slot = slot.0,
                "a parked slot's record did not read ahead ({e}); the scheduler reads it"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timeline() -> TimelineId {
        TimelineId::for_test(61)
    }

    fn payload(turn_index: u32) -> SnapshotPayload {
        SnapshotPayload {
            timeline_id: timeline().raw(),
            turn_index,
            schedule_hash: 7,
            layers: Vec::new(),
            aux: vec![1, 2, 3],
        }
    }

    fn recorded(turn: u32) -> Conversation {
        let conv = Conversation::ephemeral();
        conv.enqueue_recurrent_snapshot(timeline(), payload(turn));
        conv.flush_writer();
        conv
    }

    /// The record of the turn the slot was parked at is read once and handed
    /// over once, byte for byte, through any clone of the conversation.
    #[test]
    fn a_parked_slots_record_is_read_ahead_and_taken_once() {
        let conv = recorded(4);
        let slot = SequenceId(9);
        let state = conv.note_parked(slot, timeline(), 4);

        conv.clone().read_ahead_parked(slot);
        assert_eq!(state.take_read(), Some(payload(4)));
        assert_eq!(state.take_read(), None);
    }

    /// A record of another turn is not what the slot dropped, and one that is
    /// not there is nothing to hand over: the scheduler reads for itself, and
    /// says what is wrong.
    #[test]
    fn only_the_turn_it_was_parked_at_is_kept() {
        let slot = SequenceId(9);
        let conv = recorded(4);
        let state = conv.note_parked(slot, timeline(), 5);
        conv.read_ahead_parked(slot);
        assert_eq!(state.take_read(), None);

        let bare = Conversation::ephemeral();
        let state = bare.note_parked(slot, timeline(), 0);
        bare.read_ahead_parked(slot);
        assert_eq!(state.take_read(), None);
    }

    /// **A state let go of is parked no longer**, and nothing read for it
    /// stays behind: a slot freed or staged is not read for, and its name goes
    /// at the next park.
    #[test]
    fn a_state_let_go_of_leaves_nothing_behind() {
        let conv = recorded(4);
        let (gone, kept) = (SequenceId(9), SequenceId(10));
        drop(conv.note_parked(gone, timeline(), 4));
        conv.read_ahead_parked(gone);
        assert!(conv.parked.of(gone).is_none());

        let _state = conv.note_parked(kept, timeline(), 4);
        assert_eq!(conv.parked.0.lock().unwrap().len(), 1);
    }
}
