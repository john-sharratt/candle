//! Turns their own conversation no longer reads
//! (`docs/keeper_in_the_game.md` §6).
//!
//! A folded turn is sealed and stays: its text, its place in the conversation and what
//! was journaled of it are as they were. Only the projection of its conversation passes
//! over it, and its room goes to an older turn. Who folds says in a later turn what
//! stood there. Held in RAM: it is the owner's to fold them again after a restart.

use std::collections::BTreeSet;
use std::sync::Arc;

use super::Substrate;
use crate::projection::{TimelineId, TurnIndex};

/// The turns of one conversation that are folded.
pub(super) type FoldedTurns = Arc<BTreeSet<TurnIndex>>;

impl Substrate {
    /// Leave `turns` of `timeline` out of what it reads. An exchange of which some are
    /// folded is read without them: the answer to the last call of a folded run then
    /// stands behind the turn before the run.
    pub fn fold_turns(&mut self, timeline: TimelineId, turns: &[TurnIndex]) {
        if !turns.is_empty() {
            Arc::make_mut(self.folded_turns.entry(timeline).or_default()).extend(turns);
        }
    }

    /// Whether `turn` of `timeline` is folded.
    pub fn is_folded(&self, timeline: TimelineId, turn: TurnIndex) -> bool {
        self.folded_turns
            .get(&timeline)
            .is_some_and(|folded| folded.contains(&turn))
    }
}
