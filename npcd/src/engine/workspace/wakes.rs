//! How often programs that break may call the model of one character
//! (`docs/world_workspace.md` §7).
//!
//! The program itself is never held back: it may be started again at once. What is dear
//! is the turn its end asks for, so past a number of them an end waits for the next
//! turn there is, and a program that broke twice as it stands calls nobody any more.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use super::calls::{Ended, How};

/// How many turns broken programs may ask for within [`SPAN`].
const MOST: usize = 6;

/// See [`MOST`].
const SPAN: Duration = Duration::from_secs(5 * 60);

/// How long after the last such turn the next one may be asked for, past [`MOST`].
pub(super) const APART: Duration = Duration::from_secs(60);

/// How many times running a program may break, as it stands, and still call.
const TWICE: u32 = 2;

/// What one character has been called for by programs that broke.
#[derive(Clone, Debug, Default)]
pub struct Wakes {
    /// When, oldest first, and none older than [`SPAN`].
    called: VecDeque<Instant>,
    /// How many times running each command has ended in an error.
    broke: HashMap<String, u32>,
}

/// Whether an end is a program's that broke or gave up, and its world does not press.
fn is_broken(e: &Ended) -> bool {
    matches!(e.how, How::Error | How::Panic) && !e.pressing
}

impl Wakes {
    /// When the character is to be called for `e`, which ended at `now` and would be told
    /// at `soon`. `None` for one that calls nobody, and is told at the next turn there is.
    pub fn of(&mut self, e: &Ended, now: Instant, soon: Instant) -> Option<Instant> {
        let broke = match (&e.command, e.how) {
            (Some(command), How::Error) => {
                let broke = self.broke.entry(command.clone()).or_default();
                *broke += 1;
                *broke
            }
            (Some(command), How::Done) => {
                self.broke.remove(command);
                0
            }
            _ => 0,
        };
        if !is_broken(e) {
            return Some(soon);
        }
        if broke > TWICE {
            return None;
        }
        self.called
            .retain(|at| now.saturating_duration_since(*at) < SPAN);
        match self.called.back() {
            Some(last) if self.called.len() >= MOST => Some(soon.max(*last + APART)),
            _ => Some(soon),
        }
    }

    /// The character is called at `now` for `ended`.
    pub fn called(&mut self, ended: &[Ended], now: Instant) {
        if !ended.is_empty() && ended.iter().all(is_broken) {
            self.called.push_back(now);
        }
    }

    /// A file was changed, so what broke may be mended.
    pub fn mended(&mut self) {
        self.broke.clear();
    }

    /// What the character is told of `command` besides its end, when it broke again as it
    /// stands.
    pub fn told(&self, job: &str, command: &str) -> Option<String> {
        let broke = *self.broke.get(command)?;
        (broke >= TWICE).then(|| {
            format!(
                "{job} has broken {broke} times running, and no file was changed in between. \
                 Started again as it is, it no longer calls you when it breaks."
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{from_value, json};

    use super::*;

    fn end(command: &str, how: &str) -> Ended {
        let mut e: Ended = from_value(json!({"job": command, "how": how})).unwrap();
        e.command = Some(command.into());
        e
    }

    /// **Six calls for broken programs in five minutes, and then one a minute.** An end
    /// that is none of those, or that the world presses, is told as soon as any.
    #[test]
    fn a_program_that_panics_without_end_calls_once_a_minute() {
        let start = Instant::now();
        let mut wakes = Wakes::default();
        let s = Duration::from_secs;
        for n in 0..6 {
            let now = start + s(n);
            let panic = end("watch", "panic");
            assert_eq!(wakes.of(&panic, now, now + s(2)), Some(now + s(2)));
            wakes.called(&[panic], now);
        }
        let now = start + s(10);
        let soon = now + s(2);
        assert_eq!(
            wakes.of(&end("watch", "panic"), now, soon),
            Some(start + s(65))
        );
        assert_eq!(wakes.of(&end("watch", "done"), now, soon), Some(soon));
        let mut pressing = end("watch", "panic");
        pressing.pressing = true;
        assert_eq!(wakes.of(&pressing, now, soon), Some(soon));
        let later = start + SPAN + s(1);
        let soon = later + s(2);
        assert_eq!(wakes.of(&end("watch", "panic"), later, soon), Some(soon));
    }

    /// **A program that breaks a third time as it stands calls nobody**, and its
    /// character was told so the second time. A changed file, or one good end, and it
    /// calls again; another command was never concerned.
    #[test]
    fn the_third_break_calls_nobody() {
        let now = Instant::now();
        let mut wakes = Wakes::default();
        let of = |wakes: &mut Wakes, command, how| wakes.of(&end(command, how), now, now).is_some();
        assert!(of(&mut wakes, "count", "error"));
        assert_eq!(wakes.told("count", "count"), None);
        assert!(of(&mut wakes, "count", "error"));
        assert!(wakes
            .told("count", "count")
            .unwrap()
            .contains("2 times running"));
        assert!(!of(&mut wakes, "count", "error"));
        assert!(of(&mut wakes, "count 4", "error"));
        wakes.mended();
        assert!(of(&mut wakes, "count", "error"));
        assert!(of(&mut wakes, "count", "error"));
        assert!(of(&mut wakes, "count", "done"));
        assert!(of(&mut wakes, "count", "error"));
        assert_eq!(wakes.told("count", "count"), None);
    }
}
