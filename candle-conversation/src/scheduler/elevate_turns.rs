//! Lifts named turns into the hot tier on request, for a caller about to take
//! their K/V by reference.
//!
//! A merge (`docs/fork_and_merge.md` §5.2) re-records a fork's turns and its
//! trunk's tail by reference to their resident copies. A turn demoted to cold —
//! every turn after a restart, an old trunk turn under pressure — holds none, so
//! the merge asks for its turns to be lifted first. The lift is the projection's
//! own, on this thread, because the warm ring and the cold stager it runs
//! through are this thread's, and it publishes the lifted turns in the eviction
//! keep-set as every elevate does.

use super::Scheduler;
use crate::projection::{Conversation, TurnKey};

impl Scheduler {
    /// Lift `turns` of `conversation` into the hot tier, from whichever tier
    /// holds them, and answer how many of them hold a resident copy after it.
    /// A turn that fails to lift is not counted, and the caller finds it still
    /// not resident.
    pub(super) fn handle_elevate_turns(
        &mut self,
        conversation: &Conversation,
        turns: &[TurnKey],
    ) -> usize {
        self.elevate_projection_working_set(conversation, &[], turns, "merge");
        turns
            .iter()
            .filter(|k| conversation.holds_resident_kv(k.timeline, k.index))
            .count()
    }
}
