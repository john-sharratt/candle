//! The turns in which a character of a workspace only did again what it had done
//! (`docs/keeper_in_the_game.md` §6).
//!
//! A character that reads eight copies of one call makes the next: what its conversation
//! shows it doing is what it goes on with, whatever it thinks. So a turn that read nothing
//! new and did what the turn before it did is folded as a rest is
//! ([`super::wake`]), and so is one that only asked for a file that stands further up
//! ([`STANDING`]). The first of a row is read, which is where the answer stands, and the
//! newest turn of all, whose answer is still to be read.

use candle_conversation::projection::TurnIndex;

use super::*;
use crate::engine::loopguard::alike;
use crate::engine::workspace::file_told::STANDING;
use crate::engine::workspace::note_act::{JOURNAL_NOTE, NOTED, STANDS};
use crate::engine::workspace::repeats::LOOPED;

/// How many of a conversation's newest turns that are not folded are looked through:
/// twice those its window holds.
const LOOKED_THROUGH: usize = 64;

/// What opens and closes an answer among what a turn read, and opens a call.
const OPENS: &str = "<tool_response>\n";
const CLOSES: &str = "\n</tool_response>";
const CALL: &str = "<tool_call>";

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

/// The calls of a turn that wrote `text`, as they stand in it.
fn calls_in(text: &str) -> Option<String> {
    let said = text.rsplit("</think>").next().unwrap_or(text);
    said.find(CALL).map(|at| said[at..].trim().to_string())
}

/// What a turn read.
#[derive(Debug, Default, PartialEq, Eq)]
struct Read {
    /// The answers to the calls before it, without the rest of a character that did the
    /// same over and over.
    answers: Vec<String>,
    /// Whether anything stood beside the answers.
    more: bool,
    /// Whether it had been put to such a rest.
    rested: bool,
}

impl Read {
    fn of(text: &str) -> Self {
        let mut read = Self::default();
        let mut left = brief::unasked(text);
        while let Some((answer, after)) = left
            .strip_prefix(OPENS)
            .and_then(|opened| opened.split_once(CLOSES))
        {
            let (own, rested) = match answer.find(LOOPED) {
                Some(at) => (answer[..at].trim_end(), true),
                None => (answer, false),
            };
            read.rested |= rested;
            if !own.is_empty() {
                read.answers.push(own.to_string());
            }
            left = after.trim_start();
        }
        read.more = !left.is_empty();
        read
    }

    /// Whether every answer says that the file asked for stands further up.
    fn stands(&self) -> bool {
        !self.answers.is_empty() && self.answers.iter().all(|a| a.starts_with(STANDING))
    }

    /// Whether it is no more than answers that say nothing.
    fn is_nothing(&self) -> bool {
        let empty = |a: &String| a == NOTED || a == STANDS || a.starts_with(STANDING);
        !self.more && !self.answers.is_empty() && self.answers.iter().all(empty)
    }
}

/// A turn as far as it may be one of a row that do the same.
struct Turned {
    turn: TurnIndex,
    /// What it called.
    calls: Option<String>,
    /// The note, where that is all it did.
    note: Option<String>,
    read: Read,
}

impl Turned {
    fn does_as(&self, had: &Self) -> bool {
        match (&had.note, &self.note) {
            (Some(had), Some(note)) => had.trim() == note.trim() || alike(had, note),
            (None, None) => self.calls.is_some() && self.calls == had.calls,
            _ => false,
        }
    }
}

/// Those of `turns`, oldest first, that are not worth reading: having read nothing new,
/// they did what the turn before them or the first of their row did, or asked only for
/// files that stand further up. One that came out of a rest the character was put to is
/// kept the first time the same brought it there, and not after. The newest is never one.
fn done_again(turns: &[Turned]) -> Vec<TurnIndex> {
    let mut first: Option<&Turned> = None;
    let mut before: Option<&Turned> = None;
    let mut rested: Option<&Turned> = None;
    let mut again = Vec::new();
    for pair in turns.windows(2) {
        let (t, next) = (&pair[0], &pair[1]);
        let same = |had: Option<&Turned>| had.is_some_and(|had| t.does_as(had));
        let in_vain = next.read.stands();
        let read_before = before.is_some_and(|had| had.read.answers == t.read.answers);
        let nothing_new = t.read.is_nothing() || !t.read.more && read_before;
        let in_row = in_vain || same(before) || same(first);
        if nothing_new && in_row && (!t.read.rested || same(rested)) {
            again.push(t.turn);
        } else {
            first = Some(t);
            if t.read.rested {
                rested = Some(t);
            }
        }
        before = Some(t);
    }
    again
}

impl Minds {
    /// Leave out of what `sequence` reads the turns that only did again what the turn
    /// before them did ([`done_again`]).
    pub(super) fn fold_repeats(&self, sequence: &Sequence, within: &tools::Within) {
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
                .collect();
            newest.reverse();
            let turned = |turn: TurnIndex| {
                let wrote = read.assistant_text_of(timeline, turn);
                Turned {
                    turn,
                    calls: calls_in(&wrote),
                    note: only_noted(&wrote, &specs),
                    read: read
                        .with_user_text(timeline, turn, Read::of)
                        .unwrap_or_default(),
                }
            };
            done_again(&newest.into_iter().map(turned).collect::<Vec<_>>())
        };
        if !again.is_empty() {
            tracing::info!(
                "{timeline}: {} turn(s) that do the same are folded",
                again.len()
            );
            self.substrate.update(|s| s.fold_turns(timeline, &again));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tools::JobNames;

    fn answers(of: &[&str]) -> String {
        let of: Vec<String> = of.iter().map(|a| a.to_string()).collect();
        brief::asked(&compose_narrated(&of, ""), identity::Deliberation::Quick)
    }

    /// The turns `of`, each what it read and what it called.
    fn turns(of: &[(String, &str)]) -> Vec<Turned> {
        let turned = |(at, (read, calls)): (usize, &(String, &str))| Turned {
            turn: TurnIndex(at as u32),
            calls: Some(calls.to_string()),
            note: None,
            read: Read::of(read),
        };
        of.iter().enumerate().map(turned).collect()
    }

    fn folded(of: &[(String, &str)]) -> Vec<u32> {
        done_again(&turns(of)).into_iter().map(|t| t.0).collect()
    }

    /// **Of turns in a row that write one note again the first is read**, and every one
    /// that read something, did something or says something else.
    #[test]
    fn a_note_written_again_is_folded() {
        let report = "Report: count and guard both running. Offers sent to Ann, Ben and Cleo.";
        let turn = |at: u32, note: Option<&str>, bare: bool| Turned {
            turn: TurnIndex(at),
            calls: Some(format!("call {at}")),
            note: note.map(str::to_string),
            read: Read::of(&match bare {
                true => compose_narrated(&[NOTED.into()], ""),
                false => compose_narrated(&[NOTED.into()], "Ann speaks."),
            }),
        };
        let final_report = report.replace("Report:", "Final report:");
        let turns = [
            turn(0, None, false),
            turn(1, Some(report), false),
            turn(2, Some(&final_report), true),
            turn(3, Some(report), true),
            turn(4, Some(report), false),
            turn(5, Some(report), true),
            turn(
                6,
                Some("Ann said yes, so we share the big shelf from Friday on."),
                true,
            ),
            turn(7, None, true),
            turn(8, Some(report), true),
        ];
        assert_eq!(done_again(&turns), [2, 3, 5].map(TurnIndex));
    }

    /// **A file read over and over is read once**: the turn that called for it, and the
    /// first that had its text before it, stand, and the newest. Something new beside the
    /// answer, or another call, and the turn is read.
    #[test]
    fn a_file_read_over_and_over_is_read_once() {
        let text = answers(&["std/count, lines 1 to 2 of 2:\none\ntwo"]);
        let with_news = compose_narrated(
            &["std/count, lines 1 to 2 of 2:\none\ntwo".into()],
            "Ann speaks.",
        );
        let of = [
            (answers(&["count done after 1s"]), "read"),
            (text.clone(), "read"),
            (text.clone(), "read"),
            (text.clone(), "read"),
            (with_news, "read"),
            (text.clone(), "run"),
            (text, "read"),
        ];
        assert_eq!(folded(&of), [2, 3]);
    }

    /// **A call for a file that stands further up leaves nothing behind it**, whichever
    /// lines it asked for; a turn that had something else to read stays.
    #[test]
    fn a_call_for_what_stands_is_folded() {
        let text = answers(&["std/count, lines 1 to 2 of 2:\none\ntwo"]);
        let stands = answers(&[&format!("{STANDING}: std/count, lines 1 to 1 of 2.")]);
        let of = [
            (text, "read"),
            (stands.clone(), "read 1"),
            (stands.clone(), "read 2"),
            (stands.clone(), "read"),
            (stands, "run"),
        ];
        assert_eq!(folded(&of), [1, 2, 3]);
    }

    /// **The second rest that the same brings about is not read**, and the first is.
    #[test]
    fn a_second_rest_for_the_same_is_folded() {
        let text = "std/count, lines 1 to 2 of 2:\none\ntwo";
        let rest =
            format!("{LOOPED}, so you rested with `wait`. This ended it:\nwait done after 3m");
        let (once, rested) = (answers(&[text]), answers(&[&format!("{text}\n{rest}")]));
        let apart = answers(&[text, &rest]);
        assert_eq!(Read::of(&rested), Read::of(&apart));
        let of = [
            (once.clone(), "read"),
            (rested.clone(), "read"),
            (once.clone(), "read"),
            (apart, "read"),
            (rested, "run"),
            (once, "read"),
        ];
        assert_eq!(folded(&of), [2, 3]);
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
        assert_eq!(
            calls_in(&format!("<think>\nI run it.\n</think>\n\n{run}\n")),
            Some(run)
        );
        assert_eq!(
            calls_in("<think>\nA <tool_call> then.\n</think>\n\nI wait."),
            None
        );

        let nothing = |read: &str| Read::of(read).is_nothing();
        assert!(nothing(&compose_narrated(&[NOTED.into()], "")));
        assert!(nothing(&answers(&[NOTED, STANDS])));
        assert!(!nothing(&answers(&[NOTED, "count done after 1s"])));
        assert!(!nothing(&compose_narrated(&[NOTED.into()], "Ann speaks.")));
        assert!(!nothing("Ann speaks."));
        assert!(!nothing(""));
    }
}
