//! How often people may call a character whose world is another program's
//! (`docs/world_workspace.md` §7).
//!
//! What they say is never lost. Past the limit it is gathered, and read with the next
//! turn there is, or at the latest when the limit has room again.

use std::collections::VecDeque;

/// Within how long calls are counted.
const SPAN_MS: u64 = 5 * 60 * 1000;

/// How many calls in [`SPAN_MS`] one person has.
const EACH: usize = 3;

/// How many calls in [`SPAN_MS`] all of them have together.
const TOGETHER: usize = 12;

/// Who called one character lately, and when, oldest first.
#[derive(Clone, Debug, Default)]
pub struct Callers {
    calls: VecDeque<(u64, String)>,
}

impl Callers {
    /// When `person`, who wants the character at `now_ms`, may call it: `now_ms`, which
    /// is counted, or the moment there is room again.
    pub fn call(&mut self, person: &str, now_ms: u64) -> u64 {
        self.calls.retain(|(at, _)| now_ms < at + SPAN_MS);
        let free = |mut at: Vec<u64>, most: usize| {
            let over = at.len().checked_sub(most)?;
            Some(at.swap_remove(over) + SPAN_MS)
        };
        let theirs = self.calls.iter().filter(|(_, who)| who == person);
        let each = free(theirs.map(|(at, _)| *at).collect(), EACH);
        let together = free(self.calls.iter().map(|(at, _)| *at).collect(), TOGETHER);
        match each.max(together) {
            Some(at) => at,
            None => {
                self.calls.push_back((now_ms, person.to_string()));
                now_ms
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **One person calls three times in five minutes**, and the fourth waits until the
    /// first is five minutes old. Somebody else calls at once all the while.
    #[test]
    fn one_person_calls_three_times() {
        let mut c = Callers::default();
        for at in [10, 20, 30] {
            assert_eq!(c.call("Ann", at), at);
        }
        assert_eq!(c.call("Ann", 40), 10 + SPAN_MS);
        assert_eq!(c.call("Ben", 40), 40);
        assert_eq!(c.call("Ann", 10 + SPAN_MS), 10 + SPAN_MS);
        assert_eq!(c.call("Ann", 11 + SPAN_MS), 20 + SPAN_MS);
    }

    /// **All together call twelve times**, whoever they are.
    #[test]
    fn a_crowd_calls_twelve_times() {
        let mut c = Callers::default();
        for n in 0..12 {
            assert_eq!(c.call(&format!("guest {n}"), n), n);
        }
        assert_eq!(c.call("one more", 20), SPAN_MS);
    }
}
