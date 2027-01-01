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
//! ([`crate::engine::workspace::rests`]). So are turns in a row that only write one note
//! again, all but the first of them ([`Minds::fold_notes`]).

use candle_conversation::projection::TurnIndex;

use super::*;
use crate::engine::loopguard::alike;
use crate::engine::workspace::acts::RUN;
use crate::engine::workspace::note_act::{JOURNAL_NOTE, NOTED, STANDS};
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

/// The one note that a turn which wrote `text` made; `None` for one that did anything
/// else.
fn only_noted(text: &str, specs: &[ToolSpec]) -> Option<String> {
    if !text.contains(JOURNAL_NOTE.name) {
        return None;
    }
    let parsed = act::parse(text, specs);
    let [call] = parsed.acts.as_slice() else {
        return None;
    };
    let note = call.args.get("text").and_then(|t| t.as_str());
    let alone = parsed.rejected.is_empty() && call.tool == JOURNAL_NOTE.name;
    note.filter(|_| alone).map(str::to_string)
}

/// Whether `read`, what a turn read, is no more than the answer to a note.
fn read_nothing(read: &str) -> bool {
    let read = brief::unasked(read);
    [NOTED, STANDS]
        .iter()
        .any(|answer| read == compose_narrated(&[answer.to_string()], "").trim())
}

/// A turn as far as it may be one of a row that say the same.
struct Noted {
    turn: TurnIndex,
    /// The note, where that is all it did.
    note: Option<String>,
    /// Whether it read nothing new.
    bare: bool,
}

/// Those of `turns`, oldest first, that say again what the turn before them in the row
/// said, having read nothing new: all of a row but its first.
fn said_again(turns: &[Noted]) -> Vec<TurnIndex> {
    let mut first: Option<&str> = None;
    let mut before: Option<&str> = None;
    let mut again = Vec::new();
    for t in turns {
        let note = t.note.as_deref();
        let same = |had: Option<&str>| {
            had.zip(note).is_some_and(|(had, note)| had.trim() == note.trim() || alike(had, note))
        };
        if t.bare && (same(before) || same(first)) {
            again.push(t.turn);
        } else {
            first = note;
        }
        before = note;
    }
    again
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
            tracing::info!("{timeline}: {} turn(s) that only rested are folded", rests.len());
            self.substrate.update(|s| s.fold_turns(timeline, &rests));
        }
    }

    /// Leave out of what `sequence` reads the turns that only wrote the note of the turn
    /// before them again, but for the newest turn of all. A character that reads thirty
    /// copies of one note writes the next.
    pub(super) fn fold_notes(&self, sequence: &Sequence, within: &tools::Within) {
        let timeline = sequence.timeline_id();
        let specs = act_specs(Catalog::ROOM, within);
        let again = {
            let read = self.substrate.read();
            let mut newest: Vec<TurnIndex> = read
                .exchanges_of(timeline)
                .into_iter()
                .rev()
                .flat_map(|wake| wake.into_iter().rev())
                .filter(|turn| !read.is_folded(timeline, *turn))
                .take(LOOKED_THROUGH)
                .skip(1)
                .collect();
            newest.reverse();
            let turns: Vec<Noted> = newest
                .into_iter()
                .map(|turn| Noted {
                    turn,
                    note: only_noted(&read.assistant_text_of(timeline, turn), &specs),
                    bare: read_nothing(&read.user_text_of(timeline, turn)),
                })
                .collect();
            said_again(&turns)
        };
        if !again.is_empty() {
            tracing::info!("{timeline}: {} turn(s) that say the same are folded", again.len());
            self.substrate.update(|s| s.fold_turns(timeline, &again));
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
        assert!(rested(&format!("<think>\nNothing to do.\n</think>\n\n{wait}")));
        assert!(!rested(&run("std/hunt.py")));
        assert!(!rested(&format!("{}\n{wait}", run("std/hunt.py"))));
        assert!(!rested("I wait."));
        let behind = wait.replace(
            "</function>",
            "<parameter=background>\ntrue\n</parameter>\n</function>",
        );
        assert!(!rested(&behind));
    }

    /// **Of turns in a row that write one note again the first is read**, and every one
    /// that read something, did something or says something else.
    #[test]
    fn a_note_written_again_is_folded() {
        let report = "Report: count and guard both running. Offers sent to Ann, Ben and Cleo.";
        let turn = |at: u32, note: Option<&str>, bare: bool| Noted {
            turn: TurnIndex(at),
            note: note.map(str::to_string),
            bare,
        };
        let final_report = report.replace("Report:", "Final report:");
        let turns = [
            turn(0, None, false),
            turn(1, Some(report), false),
            turn(2, Some(&final_report), true),
            turn(3, Some(report), true),
            turn(4, Some(report), false),
            turn(5, Some(report), true),
            turn(6, Some("Ann said yes, so we share the big shelf from Friday on."), true),
            turn(7, None, true),
            turn(8, Some(report), true),
        ];
        assert_eq!(said_again(&turns), [2, 3, 5].map(TurnIndex));
    }

    /// A turn that did more than write a note, or read more than that it was noted, is no
    /// copy of another.
    #[test]
    fn a_turn_that_only_noted_is_told_from_others() {
        let within = tools::Within {
            workspace: Some(JobNames {
                running: Vec::new(),
                known: Vec::new(),
            }),
            ..tools::Within::nowhere()
        };
        let specs = act_specs(Catalog::ROOM, &within);
        let call = |name: &str, key: &str, value: &str| {
            format!("<tool_call>\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n</tool_call>")
        };
        let note = call("journal_note", "text", "All is well.");
        assert_eq!(only_noted(&note, &specs).as_deref(), Some("All is well."));
        let run = call("run", "command", "std/hunt.py");
        assert_eq!(only_noted(&run, &specs), None);
        assert_eq!(only_noted(&format!("{note}\n{run}"), &specs), None);
        assert!(read_nothing(&compose_narrated(&[NOTED.into()], "")));
        assert!(read_nothing(&compose_narrated(&[STANDS.into()], "")));
        assert!(!read_nothing(&compose_narrated(&[NOTED.into()], "Ann speaks.")));
        assert!(!read_nothing("Ann speaks."));
        let noted = compose_narrated(&[NOTED.into()], "");
        assert!(read_nothing(&brief::asked(&noted, identity::Deliberation::Quick)));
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
