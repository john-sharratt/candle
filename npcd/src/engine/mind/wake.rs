//! Keeps the turns of one wake of a character that plays as one exchange
//! (`docs/keeper_in_the_game.md` §6).
//!
//! A wake is everything from the turn that woke the character to the one after
//! which it waits again. Each of its turns is coupled to the one before, as a
//! tool's answer is to its call, so the conversation's window takes a wake
//! whole or leaves it out whole. A wake that has grown past half the window is
//! closed at its next turn, which opens an exchange of its own: one wake can
//! then never push every other out of view.
//!
//! What the newest exchange holds is read from the substrate each time and not
//! carried beside the conversation, so a restart, a merged fork and a decode
//! that failed leave nothing to put right. Only a conversation on the `playing`
//! layer is kept so; a turn of any other is its own exchange.

use super::*;

/// Whether a wake holding `held` tokens takes another turn, in a conversation
/// whose window is `window` tokens.
fn takes_another(held: usize, window: usize) -> bool {
    held <= window / 2
}

impl Minds {
    /// Have `npc_id`'s next turn go on with the wake of its last one. Called
    /// before the turn is taken, for a character that has not waited since. A
    /// character with no conversation open has no wake to go on with.
    pub async fn go_on(&self, npc_id: u64) {
        if let Some(resident) = self.resident_of(npc_id) {
            self.couple(&resident.conversation.lock().await.sequence);
        }
    }

    /// Couple `sequence`'s newest turn to the one about to be taken, where its
    /// conversation is one that plays and its newest exchange has room.
    ///
    /// A coupling that cannot be recorded is said in the log, and the turn then
    /// opens an exchange of its own.
    pub(super) fn couple(&self, sequence: &Sequence) {
        let timeline = sequence.timeline_id();
        let window = self
            .projected()
            .and_then(|p| p.playing)
            .filter(|playing| self.kept_on(timeline) == Some((playing.layer, playing.group)))
            .map(|playing| playing.window);
        let Some(window) = window else {
            return;
        };
        let (newest, held) = {
            let read = self.substrate.read();
            let exchange = read.exchanges_of(timeline).pop().unwrap_or_default();
            let held = exchange
                .iter()
                .map(|turn| read.turn_token_count_of(timeline, *turn))
                .sum();
            (exchange.last().copied(), held)
        };
        let Some(newest) = newest.filter(|_| takes_another(held, window)) else {
            return;
        };
        if let Err(e) = sequence.couple_turn(newest.0) {
            tracing::warn!("{timeline}: turn {} was not coupled: {e:?}", newest.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A wake is closed once it is past half the window**, and not before: at
    /// the half itself it goes on.
    #[test]
    fn a_wake_goes_on_to_half_the_window() {
        assert!(takes_another(0, 16_000));
        assert!(takes_another(8_000, 16_000));
        assert!(!takes_another(8_001, 16_000));
    }
}
