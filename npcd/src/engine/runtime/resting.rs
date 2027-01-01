//! The rest npcd begins for a character of a workspace that has nothing more to do
//! (`docs/world_workspace.md` §7).
//!
//! A character that is done writes itself a note, or makes no call, and would be asked
//! again at once. So it rests with the program its world names, as if it had started that
//! in front: what reaches it or the end of a job ends the rest, and it reads that it
//! rested and what woke it. One whose turns are the same over and over rests too.

use super::*;
use crate::engine::workspace::acts::RUN;
use crate::engine::workspace::calls::Failed;
use crate::engine::workspace::note_act::JOURNAL_NOTE;
use crate::engine::workspace::repeats::LOOPED;

/// How long a character is left alone that is to rest and has no program for it.
const ALONE: Duration = Duration::from_secs(600);

/// The most signs of a call that stand in the log.
const LOGGED: usize = 160;

/// Why a character rests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Why {
    /// It has nothing more to do.
    Done,
    /// It does the same over and over.
    Looped,
}

/// The program in front that a turn ended with.
pub(super) struct Front {
    pub owed: Owed,
    /// What the character reads before the answer, where npcd began the program.
    pub rest: Option<String>,
    /// The turn's calls, where they may be a loop.
    pub calls: Option<String>,
    /// Whether the character had read something new in that turn.
    pub news: bool,
}

/// Whether a turn of `acts` says that its character is done: it made no call, or its last
/// is a note and none before it has an answer to be read. A program started before the
/// last call runs in the background, and its end calls the character; `landed` says of
/// each act whether it was taken.
pub(super) fn is_done(acts: &[Act], landed: impl Fn(usize) -> bool) -> bool {
    let notes = |a: &Act| a.tool == JOURNAL_NOTE.name;
    let nothing_to_read = |(at, a): (usize, &Act)| notes(a) || a.tool == RUN.name && landed(at);
    acts.last().is_none_or(notes) && acts.iter().enumerate().all(nothing_to_read)
}

/// What a turn did, word for word.
pub(super) fn calls_of(acts: &[Act]) -> String {
    let call = |a: &Act| format!("{} {}", a.tool, Value::Object(a.args.clone()));
    acts.iter().map(call).collect::<Vec<_>>().join("\n")
}

impl Runtime {
    /// Begin `npc`'s rest in front, and say what it reads of it before what ends it.
    /// `None` when there is no program to rest with or it did not start: the character
    /// is then left alone for a while.
    pub(super) async fn rest(&self, npc: u64, why: Why) -> Option<String> {
        let ws = self.workspace_of(npc).await?;
        let command = self.workspaces.with(npc, |held| held.rests.command.clone());
        let begun = match command.as_deref() {
            Some(command) => self.run_program(npc, &ws, command, false).await.map(drop),
            None => Err(Failed::Refused("its world names no program for it".into())),
        };
        self.workspaces.with(npc, |held| held.repeats.broken());
        if let Err(e) = begun {
            tracing::warn!(npc, "it rests without a program: {e:?}");
            self.workspaces
                .with(npc, |held| held.refusals.leave_alone(ALONE));
            return None;
        }
        let command = command.unwrap_or_default();
        tracing::info!(npc, ?why, command, "it is put to rest");
        let why = match why {
            Why::Done => "You had nothing more to do",
            Why::Looped => LOOPED,
        };
        Some(format!(
            "{why}, so you rested with `{command}`. This ended it:"
        ))
    }

    /// The command `npc` rests by, as the record of a turn has it.
    pub(super) fn rests_by(&self, npc: u64) -> String {
        let command = self.workspaces.with(npc, |held| held.rests.command.clone());
        command.unwrap_or_default()
    }

    /// Whether something waits that would end a rest of `npc`'s at once.
    pub(super) fn is_wanted(&self, npc: u64) -> bool {
        self.scheduler.is_woken(npc) || self.workspaces.with(npc, |held| !held.ended.is_empty())
    }

    /// Whether `npc`, whose turn made `calls` and read `answer`, does the same over and
    /// over.
    pub(super) fn loops(&self, npc: u64, calls: &str, answer: &str, news: bool) -> bool {
        let times = self
            .workspaces
            .with(npc, |held| held.repeats.turned(calls, answer, news));
        if let Some(times) = times {
            self.log_loop(npc, calls, times);
        }
        times.is_some()
    }

    /// Say in the log that `npc` has made `call` `times` times in a row.
    pub(super) fn log_loop(&self, npc: u64, call: &str, times: u32) {
        let call: String = call.chars().take(LOGGED).collect();
        tracing::warn!(npc, times, "looped: {call}");
    }

    /// Wait for the program in `front`, and give `npc` its answer. One that has made the
    /// same call over and over rests before it reads it. `false` when it was retired.
    pub(super) async fn answer_front(&self, npc: u64, front: Front) -> bool {
        let Some(mut line) = self.wait_in_front(npc).await else {
            return false;
        };
        if let Some(rest) = &front.rest {
            line = format!("{rest}\n{line}");
        }
        let calls = front.calls.as_deref();
        let looped = calls.is_some_and(|calls| self.loops(npc, calls, &line, front.news));
        let mut alone = false;
        if looped && !self.is_wanted(npc) {
            match self.rest(npc, Why::Looped).await {
                Some(rest) => {
                    let Some(ended) = self.wait_in_front(npc).await else {
                        return false;
                    };
                    line = format!("{line}\n{rest}\n{ended}");
                }
                None => alone = true,
            }
        }
        self.settle_owed(npc, front.owed, Some(line)).await;
        if alone {
            self.leave_refused_alone(npc);
        }
        true
    }

    /// Count a turn of `npc`'s, and say in the log once a minute how many there were.
    pub(super) fn count_turn(&self, npc: u64) {
        let counted = self
            .workspaces
            .with(npc, |held| held.pace.turned(Instant::now()));
        if let Some((turns, seconds)) = counted {
            tracing::info!(npc, turns, seconds, "turns taken");
        }
    }
}
