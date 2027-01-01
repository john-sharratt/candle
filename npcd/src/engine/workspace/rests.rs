//! The turns in a row in which a character only rested
//! (`docs/keeper_in_the_game.md` §6).
//!
//! A rest is a program that does nothing but wait, and its world says which does. A
//! character that reads fifty of its own turns that only rested rests again. So it
//! reads the newest alone, and in one line how many there were and how long.

use super::calls::{Ended, Started};
use super::told;

/// How many in a row are worth a line.
const WORTH_TELLING: u32 = 2;

/// What one character's rests are.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rests {
    /// The program it rests with.
    pub program: Option<String>,
    /// How npcd starts a rest for it: as its world's file says, and otherwise as it last
    /// rested itself.
    pub command: Option<String>,
    /// How many turns in a row only rested.
    times: u32,
    /// How long those rests were, in seconds.
    seconds: u64,
}

/// The program `command` runs.
pub fn program_of(command: &str) -> Option<&str> {
    command.split_whitespace().next()
}

impl Rests {
    /// `started` runs `command`.
    pub fn started(&mut self, started: &Started, command: &str) {
        if started.waits {
            self.program = program_of(command).map(str::to_string);
            self.command = Some(command.to_string());
        }
    }

    /// Whether `e` is the end of a rest.
    pub fn is_rest(&self, e: &Ended) -> bool {
        let program = e.command.as_deref().and_then(program_of);
        program.is_some() && program == self.program.as_deref()
    }

    /// A turn is over, and it `only_rested` or did something.
    pub fn turned(&mut self, only_rested: bool) {
        match only_rested {
            true => self.times += 1,
            false => (self.times, self.seconds) = (0, 0),
        }
    }

    /// `e` was a rest and is over.
    pub fn over(&mut self, e: &Ended) {
        self.seconds += e.after_s;
    }

    /// The line that stands for the turns that are read no more.
    pub fn line(&self) -> Option<String> {
        (self.times >= WORTH_TELLING).then(|| {
            format!(
                "You have only rested {} times in a row, {} in all.",
                self.times,
                told::lasting(self.seconds)
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{from_value, json};

    use super::*;

    /// **Rests in a row are one line**, and a turn that did something begins anew.
    #[test]
    fn rests_in_a_row_are_counted_until_something_is_done() {
        let mut rests = Rests::default();
        let end = |command: &str| {
            let e = json!({"job": "a", "how": "done", "after_s": 90});
            Ended {
                command: Some(command.into()),
                ..from_value(e).unwrap()
            }
        };
        assert!(
            !rests.is_rest(&end("std/wait.py")),
            "which one rests is not known yet"
        );
        let started = |waits| from_value(json!({"job": "a", "waits": waits})).unwrap();
        rests.started(&started(true), "std/wait.py --most 2h");
        rests.started(&started(false), "std/count.py");
        assert!(rests.is_rest(&end("std/wait.py")));
        assert!(!rests.is_rest(&end("std/count.py")));
        for _ in 0..2 {
            assert_eq!(rests.line(), None);
            rests.turned(true);
            rests.over(&end("std/wait.py"));
        }
        let line = "You have only rested 2 times in a row, 3m00s in all.";
        assert_eq!(rests.line().as_deref(), Some(line));
        rests.turned(false);
        assert_eq!(rests.line(), None);
    }
}
