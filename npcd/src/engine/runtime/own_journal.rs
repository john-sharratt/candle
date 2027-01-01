//! What a character of a world with a workspace looks up in its own journal
//! (`docs/keeper_in_the_game.md` §6), and what an ended mission leaves behind the line it
//! has there.

use journal_core::entry::Entry;
use tokio::task::spawn_blocking;

use super::*;
use crate::engine::journal::{closing, text};
use crate::engine::workspace::journal_acts::{found, missed, page, JOURNAL_GREP};

/// How many lines a search shows.
const HITS: usize = 20;

/// The most lines of an entry one read gives.
const LINES: usize = 200;

impl Runtime {
    /// Make `act`, a journal act, and say what came of it. `call` is the call as it was
    /// written, which is counted when it is refused again and again.
    ///
    /// The turn's row has the first line of the answer alone: what was looked up stands in
    /// the journal already, and would be found there twice.
    pub(super) async fn own_journal_act(&self, npc: u64, act: &Act, call: &str) -> Recorded {
        let did = self.looked_up(npc, act).await;
        let mark = if did.is_ok() { LANDED } else { REFUSED };
        let recorded = self.recorded_own(npc, act.summary(), call, did);
        let head = recorded.answer.lines().next().unwrap_or_default();
        Recorded {
            feed: format!("{} {mark} {head}", act.summary()),
            ..recorded
        }
    }

    /// The record of an act that npcd keeps for `npc` itself, whose `row` is how the feed
    /// names it: what it `did`, or why not and what comes of being refused that again.
    pub(super) fn recorded_own(
        &self,
        npc: u64,
        row: String,
        call: &str,
        did: Result<String, String>,
    ) -> Recorded {
        let (landed, answer) = match did {
            Ok(answer) => {
                self.workspaces.with(npc, |held| held.refusals.landed(call));
                (true, answer)
            }
            Err(why) => match self.refuse(npc, call) {
                Some(again) => (false, format!("{why}\n{again}")),
                None => (false, why),
            },
        };
        let mark = if landed { LANDED } else { REFUSED };
        Recorded {
            feed: format!("{row} {mark} {answer}"),
            answer,
            landed,
            departing: false,
        }
    }

    /// What `npc`'s journal holds of what `act` asks for, or why it was not looked up.
    async fn looked_up(&self, npc: u64, act: &Act) -> Result<String, String> {
        let Some(shared) = self.substrate() else {
            return Err("Your journal is not open yet. Try again in a moment.".into());
        };
        let kept = text::of(shared, npc);
        let looked = if act.tool == JOURNAL_GREP.name {
            let pattern = act.args.get("pattern").and_then(Value::as_str);
            let pattern = pattern.unwrap_or("").trim().to_string();
            if pattern.is_empty() {
                return Err("Nothing was looked up: say `pattern`.".into());
            }
            spawn_blocking(move || kept.grep(&pattern, None, HITS).map(|hits| found(&hits))).await
        } else {
            let Some(entry) = act.count("entry") else {
                return Err("Nothing was looked up: say `entry`, a number.".into());
            };
            let from = act.count("offset").unwrap_or(1) as usize;
            spawn_blocking(move || kept.read(entry, from, LINES).map(|read| page(&read))).await
        };
        match looked {
            Ok(answer) => answer.map_err(|miss| missed(&miss)),
            Err(e) => {
                tracing::warn!(npc, "a look into the journal stopped: {e}");
                Err("Nothing was looked up. Try again in a moment.".into())
            }
        }
    }

    /// Keep behind `entry`, which closes `mission`, all that was asked and said of it, for
    /// `npc`'s journal tools. The entry stands without it when it cannot be kept.
    pub(super) fn keep_behind(&self, npc: u64, mission: &Mission, entry: &Entry) {
        let Some(shared) = self.substrate() else {
            return;
        };
        let filed = closing::closing_text(mission, entry);
        if let Err(e) = text::of(shared, npc).file(&filed) {
            tracing::warn!(npc, entry = entry.id, "nothing is kept behind it: {e:#}");
        }
    }
}
