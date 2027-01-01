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
//!
//! A wake in which the character only rested is read until the next one. Then it is
//! folded, and a line of the turn that follows says how many there were
//! ([`crate::engine::workspace::rests`]). So are turns that only do again what the one
//! before them did ([`super::again`]).

use candle_conversation::projection::TurnIndex;

use super::*;
use crate::engine::workspace::acts::RUN;
use crate::engine::workspace::rests::program_of;

/// How many of a conversation's newest exchanges are looked through for rests: many
/// times those its window holds.
const LOOKED_THROUGH: usize = 256;

/// What a turn's wake is to it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wake<'a> {
    /// How hard what woke the character is thought about.
    pub thinking: identity::Deliberation,
    /// The program it rests with, where its world has one.
    pub rests_with: Option<&'a str>,
}

/// Whether a turn that wrote `text` only rested: its one call runs `program` in front.
fn only_rested(text: &str, program: &str, specs: &[ToolSpec]) -> bool {
    let parsed = act::parse(text, specs);
    let [call] = parsed.acts.as_slice() else {
        return false;
    };
    let command = call.args.get("command").and_then(|c| c.as_str());
    parsed.rejected.is_empty()
        && call.tool == RUN.name
        && command.and_then(program_of) == Some(program)
        && !call.is_true("background")
}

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

    /// Leave out of what `sequence` reads every wake in which its character only rested
    /// with `program`, but for the newest wake of all, whose answer is still to be read.
    pub(super) fn fold_rests(&self, sequence: &Sequence, program: &str, within: &tools::Within) {
        let timeline = sequence.timeline_id();
        let specs = act_specs(Catalog::ROOM, within);
        let rests: Vec<TurnIndex> = {
            let read = self.substrate.read();
            let rested = |turn: &TurnIndex| {
                only_rested(&read.assistant_text_of(timeline, *turn), program, &specs)
            };
            read.exchanges_of(timeline)
                .into_iter()
                .rev()
                .take(LOOKED_THROUGH)
                .skip(1)
                .filter(|wake| !wake.iter().any(|turn| read.is_folded(timeline, *turn)))
                .filter(|wake| wake.iter().all(rested))
                .flatten()
                .collect()
        };
        if !rests.is_empty() {
            tracing::info!(
                "{timeline}: {} turn(s) that only rested are folded",
                rests.len()
            );
            self.substrate.update(|s| s.fold_turns(timeline, &rests));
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
                .filter(|turn| !read.is_folded(timeline, **turn))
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
    use crate::engine::tools::JobNames;

    /// **A turn whose one call waits in front only rested**, and one that did anything
    /// beside it, or waited for something else, did not.
    #[test]
    fn a_turn_that_only_waits_only_rested() {
        let within = tools::Within {
            workspace: Some(JobNames {
                running: Vec::new(),
                known: Vec::new(),
            }),
            ..tools::Within::nowhere()
        };
        let specs = act_specs(Catalog::ROOM, &within);
        let run = |command: &str| {
            format!("<tool_call>\n<function=run>\n<parameter=command>\n{command}\n</parameter>\n</function>\n</tool_call>")
        };
        let rested = |text: &str| only_rested(text, "std/wait.py", &specs);
        let wait = run("std/wait.py --most 2h");
        assert!(rested(&wait));
        assert!(rested(&format!(
            "<think>\nNothing to do.\n</think>\n\n{wait}"
        )));
        assert!(!rested(&run("std/hunt.py")));
        assert!(!rested(&format!("{}\n{wait}", run("std/hunt.py"))));
        assert!(!rested("I wait."));
        let behind = wait.replace(
            "</function>",
            "<parameter=background>\ntrue\n</parameter>\n</function>",
        );
        assert!(!rested(&behind));
    }

    /// **A wake is closed once it is past half the window**, and not before: at
    /// the half itself it goes on.
    #[test]
    fn a_wake_goes_on_to_half_the_window() {
        assert!(takes_another(0, 16_000));
        assert!(takes_another(8_000, 16_000));
        assert!(!takes_another(8_001, 16_000));
    }
}
