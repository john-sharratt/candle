//! What a character of a workspace does over and over (`docs/world_workspace.md` §7).
//!
//! Every answer there brings a turn, so a character that says the same again is asked
//! again at once, and each copy it reads makes the next likelier. So a note that says
//! what one of its last notes said is not written, and a turn made over and over with the
//! same answer each time ends in a rest.

use std::collections::VecDeque;

use super::file_told::STANDING;
use crate::engine::loopguard::alike;

/// How a character that did the same over and over is told that it was put to rest.
pub const LOOPED: &str = "You did the same again and again, and it came to the same each time";

/// How many of its last notes a new one is compared with.
const NOTES: usize = 3;

/// From which time in a row on the same turn is a loop.
const SAME: u32 = 3;

/// What one character did last, as far as it may do it again.
#[derive(Clone, Debug, Default)]
pub struct Repeats {
    notes: VecDeque<String>,
    /// How many notes in a row were not written.
    unwritten: u32,
    /// The calls of its last turn, and what they came back with but for how long each
    /// took.
    last: Option<(String, String)>,
    /// How many times in a row that was.
    times: u32,
}

/// `answer` without the lengths of time in the lines that say how a program ended.
fn timeless(answer: &str) -> String {
    let line = |l: &str| match l.contains(" after ") {
        true => l.chars().filter(|c| !c.is_ascii_digit()).collect(),
        false => l.to_string(),
    };
    answer.lines().map(line).collect::<Vec<_>>().join("\n")
}

impl Repeats {
    /// Keep the note `text`, or say how many in a row now say what stands already.
    pub fn note(&mut self, text: &str) -> Option<u32> {
        if self
            .notes
            .iter()
            .any(|had| had.trim() == text.trim() || alike(had, text))
        {
            self.unwritten += 1;
            return Some(self.unwritten);
        }
        self.unwritten = 0;
        self.notes.push_back(text.to_string());
        if self.notes.len() > NOTES {
            self.notes.pop_front();
        }
        None
    }

    /// A turn made `calls`, which came back with `answer`, and the character had read
    /// something new in it or not. How many times in a row that was, once it is a loop;
    /// the count then begins anew. Turns that only asked for what they had before them
    /// are the same turn, whichever lines of which file they asked for.
    pub fn turned(&mut self, calls: &str, answer: &str, news: bool) -> Option<u32> {
        let stands = !answer.is_empty() && answer.lines().all(|l| l.starts_with(STANDING));
        let now = match stands {
            true => (String::new(), STANDING.to_string()),
            false => (calls.to_string(), timeless(answer)),
        };
        let same = !news && self.last.as_ref() == Some(&now);
        self.times = if same { self.times + 1 } else { 1 };
        self.last = Some(now);
        let times = self.times;
        (times >= SAME).then(|| {
            self.broken();
            times
        })
    }

    /// Something stands between its last turn and the next: it rested.
    pub fn broken(&mut self) {
        self.last = None;
        self.times = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A note is written once**, whatever few words of it change, and another is
    /// written.
    #[test]
    fn a_note_that_stands_is_not_written_again() {
        let mut r = Repeats::default();
        let report = "Report: count and guard both running. Offers sent to Ann, Ben and Cleo. \
                      The shelf is won. All automated.";
        assert_eq!(r.note(report), None);
        assert_eq!(
            r.note("Sorting breaks on an empty shelf, so I mend that before I sort."),
            None
        );
        let again = report
            .replace("Report:", "Final report:")
            .replace("All automated.", "");
        assert_eq!(r.note(&again), Some(1));
        assert_eq!(r.note(report), Some(2));
        assert_eq!(
            r.note("Ann said yes: we share the big shelf from Friday on."),
            None
        );
        assert_eq!(
            r.note("Ben wants nothing to do with us while Ann is here."),
            None
        );
        assert_eq!(r.note("Cleo is silent."), None);
        assert_eq!(r.note(report), None, "three others have been written since");
        assert_eq!(
            r.note("Cleo is silent."),
            Some(1),
            "a short one is the same word for word"
        );
    }

    /// **The same calls with the same answers three times in a row are a loop.** Another
    /// answer, something new, or a rest between them makes it none.
    #[test]
    fn the_same_turn_three_times_is_a_loop() {
        let mut r = Repeats::default();
        let ended = |s: u32, line: &str| format!("count done after {s}s\n  {line}");
        assert_eq!(r.turned("run count", &ended(4, "212"), true), None);
        assert_eq!(r.turned("run count", &ended(5, "212"), false), None);
        assert_eq!(r.turned("run count", &ended(61, "212"), false), Some(3));
        assert_eq!(
            r.turned("run count", &ended(4, "212"), false),
            None,
            "it begins anew"
        );

        assert_eq!(r.turned("run count", &ended(4, "212"), false), None);
        assert_eq!(
            r.turned("run count", &ended(4, "213"), false),
            None,
            "it counted more"
        );
        assert_eq!(r.turned("run count", &ended(4, "213"), false), None);
        assert_eq!(
            r.turned("run count", &ended(4, "213"), true),
            None,
            "something was new"
        );
        assert_eq!(r.turned("run count", &ended(4, "213"), false), None);
        r.broken();
        assert_eq!(r.turned("run count", &ended(4, "213"), false), None);
    }

    /// **Asking for one piece after another of what stands further up is a loop too.**
    #[test]
    fn reading_what_stands_is_a_loop() {
        let mut r = Repeats::default();
        let stands = |lines: &str| format!("{STANDING}: std/count, {lines}.");
        assert_eq!(
            r.turned("read", "std/count, lines 1 to 1 of 1:\none", false),
            None
        );
        assert_eq!(
            r.turned("read 1", &stands("lines 1 to 9 of 99"), false),
            None
        );
        assert_eq!(
            r.turned("read 2", &stands("lines 2 to 9 of 99"), false),
            None
        );
        let both = format!(
            "{}\n{}",
            stands("lines 3 to 9 of 99"),
            stands("lines 1 to 2 of 2")
        );
        assert_eq!(r.turned("read 3, read 4", &both, false), Some(3));
    }
}
