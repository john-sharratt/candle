//! The jobs of each character, as npcd last heard of them from its world.
//!
//! The jobs are the world's and go on whatever becomes of npcd, so nothing here is
//! kept on disk: what runs is asked again ([`super::calls::Workspace::list`]) after a
//! restart of either side. What is here is what the character has still to be told.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::calls::{Ended, How, Job, Started, State};
use super::pace::Pace;
use super::refusals::Refusals;
use super::repeats::Repeats;
use super::rests::Rests;
use super::told;
use super::wakes::{Wakes, APART};
use super::weight::{WakeWords, Weight};

/// How long the ends that come close together are gathered, so that they are told as
/// one (`docs/world_workspace.md` §7).
pub const GATHERED_FOR: Duration = Duration::from_secs(2);

/// What a character is told whose jobs were there before npcd was.
const FOUND: &str = "You were away for a moment, and what you waited for was not answered. Your \
                     jobs are as the list of them says.";

/// The jobs of every character whose world has a workspace.
#[derive(Default)]
pub struct Workspaces {
    held: Mutex<HashMap<u64, Held>>,
}

/// What one character's jobs are, and what it is owed of them.
#[derive(Clone, Debug, Default)]
pub struct Held {
    /// Whether the character's world had a workspace when it was last looked at.
    pub working: bool,
    /// As the world last listed them.
    pub jobs: Vec<Job>,
    /// Whether the list has been had since npcd began, or since the world was away.
    pub known: bool,
    /// The job in front, which the character waits for.
    pub front: Option<Started>,
    /// Those that have ended and have not been told of.
    pub ended: Vec<Ended>,
    /// When the ends gathered are to be told.
    pub tell_at: Option<Instant>,
    /// The character has been called for them, and has not come yet.
    pub called: bool,
    /// npcd began while these jobs were there, and the character has not been told: what
    /// it waited for then was lost with the call.
    pub found: bool,
    /// Jobs whose end the character has read from the program it waited with, before the
    /// world said that they ended.
    pub read: Vec<String>,
    /// The version of each file, by path, that the character last read or saved.
    pub versions: HashMap<String, String>,
    /// How often programs that broke have called it.
    pub wakes: Wakes,
    /// Which of its calls were refused.
    pub refusals: Refusals,
    /// The turns in a row in which it only rested.
    pub rests: Rests,
    /// What it does over and over.
    pub repeats: Repeats,
    /// How many turns it takes.
    pub pace: Pace,
    /// The words its world's programs say that it cannot wait by, or that nothing was the
    /// matter.
    pub words: Arc<WakeWords>,
    /// What the ends told since its last turn weigh ([`Self::take_weight`]).
    pub weight: Option<Weight>,
}

impl Held {
    /// The names of those that run.
    pub fn running(&self) -> Vec<String> {
        let running = self.jobs.iter().filter(|j| j.runs());
        running.map(|j| j.job.clone()).collect()
    }

    /// Take that `ended` have ended, from `now`. One the character has read of is told
    /// to it no more. One that broke too often to call it ([`Wakes`]) is told at the next
    /// turn there is, or after a while when it was waited for.
    pub fn end(&mut self, ended: Vec<Ended>, now: Instant) {
        for mut e in ended {
            if let Some(at) = self.jobs.iter().position(|j| j.job == e.job) {
                e.command = Some(self.jobs.remove(at).command);
            }
            if let Some(at) = self.read.iter().position(|job| *job == e.job) {
                self.read.remove(at);
            } else if !self.ended.iter().any(|had| had.job == e.job) {
                let waited = self.front.as_ref().is_some_and(|f| f.job == e.job);
                let soon = match waited {
                    true => now,
                    false => now + GATHERED_FOR,
                };
                let at = self.wakes.of(&e, now, soon);
                if at != Some(soon) {
                    tracing::info!(job = e.job, how = ?e.how, "an end calls nobody for now: too many like it");
                }
                if let Some(at) = at.or(waited.then(|| now + APART)) {
                    self.tell_at = Some(self.tell_at.map_or(at, |had| had.min(at)));
                }
                self.ended.push(e);
            }
        }
    }

    /// The character is called for what has ended, at `now`.
    pub fn call(&mut self, now: Instant) {
        self.called = true;
        self.wakes.called(&self.ended, now);
    }

    /// `started` runs `command` since `now_ms`.
    pub fn started(&mut self, started: &Started, command: &str, now_ms: u64) {
        self.gone(&started.job);
        self.rests.started(started, command);
        self.jobs.push(Job {
            job: started.job.clone(),
            command: command.to_string(),
            since_ms: now_ms,
            state: State::Running,
            last: None,
        });
    }

    /// `job` is over, and there is nothing to tell of it.
    pub fn gone(&mut self, job: &str) {
        self.jobs.retain(|j| j.job != job);
        self.ended.retain(|e| e.job != job);
        self.read.retain(|read| read != job);
    }

    /// Take the world's list, and that `ended` have ended that were held for running.
    ///
    /// The first list npcd has of a character with jobs is told to it: it was waiting
    /// for one of them, or would have been called, when npcd went away.
    pub fn listed(&mut self, jobs: Vec<Job>, ended: Vec<Ended>, now: Instant) {
        self.end(ended, now);
        let first = !self.known && self.jobs.is_empty() && self.ended.is_empty();
        if first && !jobs.is_empty() {
            self.found = true;
            self.tell_at.get_or_insert(now);
        }
        self.jobs = jobs;
        self.known = true;
        let running = self.running();
        self.read.retain(|read| running.contains(read));
    }

    /// What the character is told of what has ended, with what still runs, and none of it
    /// again. `None` when there is nothing to tell.
    pub fn take_ends(&mut self) -> Option<String> {
        self.called = false;
        self.tell_at = None;
        let found = std::mem::take(&mut self.found);
        let ended = std::mem::take(&mut self.ended);
        if ended.is_empty() && !found {
            return None;
        }
        self.weigh(&ended, found);
        let broke = ended.iter().filter(|e| e.how == How::Error);
        let mut again: String = broke
            .filter_map(|e| self.wakes.told(&e.job, e.command.as_deref()?))
            .map(|line| format!("\n{line}"))
            .collect();
        for rest in ended
            .iter()
            .filter(|e| self.rests.is_rest(e))
            .collect::<Vec<_>>()
        {
            self.rests.over(rest);
            again.extend(self.rests.line().map(|line| format!("\n{line}")));
        }
        let front = self.front.as_ref().map(|f| f.job.clone());
        if front.is_some_and(|f| ended.iter().any(|e| e.job == f)) {
            let front = self.front.take().map(|f| f.job);
            let waited = ended.iter().find(|e| Some(&e.job) == front.as_ref());
            let lines = waited.map(|w| w.lines.as_slice()).unwrap_or_default();
            let read = |j: &&Job| j.runs() && told::told_of(lines, &j.job, Some(&j.command));
            self.read = self
                .jobs
                .iter()
                .filter(read)
                .map(|j| j.job.clone())
                .collect();
            let mut running = self.running();
            running.retain(|job| !self.read.contains(job));
            return Some(told::ends(&ended, front.as_deref(), &running) + &again);
        }
        let ends = told::ends(&ended, None, &self.running()) + &again;
        Some(match found {
            true => format!("{FOUND}\n{ends}").trim_end().to_string(),
            false => ends,
        })
    }

    /// Weigh `ended`, which are about to be told, and that jobs were `found`.
    fn weigh(&mut self, ended: &[Ended], found: bool) {
        let of = |e: &Ended| Weight::of_end(e, self.rests.is_rest(e), &self.words);
        let heaviest = ended.iter().map(of).max();
        let found = found.then_some(Weight::Something);
        self.weight = self.weight.max(heaviest).max(found);
    }

    /// What the ends it was told of since its last turn weigh, and none of it again.
    pub fn take_weight(&mut self) -> Option<Weight> {
        self.weight.take()
    }

    /// Whether the job in front is among those that have ended.
    pub fn front_ended(&self) -> bool {
        let front = self.front.as_ref().map(|f| &f.job);
        front.is_some_and(|f| self.ended.iter().any(|e| e.job == *f))
    }
}

impl Workspaces {
    /// Read or change what is held of `npc`'s jobs.
    pub fn with<T>(&self, npc: u64, f: impl FnOnce(&mut Held) -> T) -> T {
        f(self
            .held
            .lock()
            .expect("workspace jobs lock")
            .entry(npc)
            .or_default())
    }

    /// Character `npc` is gone.
    pub fn forget(&self, npc: u64) {
        self.held.lock().expect("workspace jobs lock").remove(&npc);
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{from_value, json};

    use super::*;

    fn jobs(names: &[&str]) -> Vec<Job> {
        let job =
            |n: &&str| from_value(json!({"job": n, "command": n, "state": "running"})).unwrap();
        names.iter().map(job).collect()
    }

    fn ended(name: &str) -> Vec<Ended> {
        vec![from_value(json!({"job": name, "how": "done"})).unwrap()]
    }

    /// **Ends that come close together are told at one moment**, the first's.
    #[test]
    fn ends_are_gathered_from_the_first() {
        let mut held = Held {
            jobs: jobs(&["a", "b", "c"]),
            ..Held::default()
        };
        let now = Instant::now();
        held.end(Vec::new(), now);
        assert_eq!(held.tell_at, None);
        held.end(ended("a"), now);
        held.end(ended("b"), now + Duration::from_secs(1));
        held.end(ended("b"), now + Duration::from_secs(1));
        assert_eq!(held.tell_at, Some(now + GATHERED_FOR));
        assert_eq!(held.ended.len(), 2, "one end is told once");
        assert_eq!(held.running(), ["c"]);
        assert!(!held.front_ended());
        held.front = Some(from_value(json!({"job": "b"})).unwrap());
        assert!(held.front_ended());
    }

    /// **A program that breaks as it stands calls twice**, and its character is told the
    /// second time that it will call no more. The third end is told with whatever calls
    /// next, and one that was waited for after a minute.
    #[test]
    fn a_program_that_breaks_a_third_time_calls_nobody() {
        let now = Instant::now();
        let mut held = Held::default();
        let count: Started = from_value(json!({"job": "count"})).unwrap();
        let error = || vec![from_value(json!({"job": "count", "how": "error"})).unwrap()];
        for told in [
            "count ERROR after 0s",
            "no longer calls you when it breaks.",
        ] {
            held.started(&count, "std/count", 0);
            held.end(error(), now);
            assert_eq!(held.tell_at, Some(now + GATHERED_FOR));
            assert!(held.take_ends().unwrap().ends_with(told));
        }
        held.started(&count, "std/count", 0);
        held.end(error(), now);
        assert_eq!((held.tell_at, held.ended.len()), (None, 1));
        assert!(held.take_ends().unwrap().contains("broken 3 times"));

        held.started(&count, "std/count", 0);
        held.front = Some(count);
        held.end(error(), now);
        assert_eq!(held.tell_at, Some(now + APART));
    }

    /// **An end read from the program it waited with is not told again when the world
    /// says it later**, and one that program only named among what runs is. A job started
    /// anew under the same name is another job.
    #[test]
    fn an_end_that_was_read_is_not_told_again() {
        let now = Instant::now();
        let waited = || {
            let mut held = Held {
                jobs: jobs(&["a", "b", "wait"]),
                front: Some(from_value(json!({"job": "wait"})).unwrap()),
                ..Held::default()
            };
            let lines = ["a PANIC after 4m12s", "still running: b"];
            let wait = json!({"job": "wait", "how": "done", "lines": lines});
            held.end(vec![from_value(wait).unwrap()], now);
            let told = held.take_ends().unwrap();
            assert!(told.ends_with("\nstill running: b"), "{told}");
            held
        };
        let mut held = waited();
        held.end(ended("a"), now);
        assert_eq!((held.tell_at, held.take_ends()), (None, None));
        held.end(ended("b"), now);
        assert_eq!(held.take_ends().unwrap(), "b done after 0s");

        let mut held = waited();
        let again: Started = from_value(json!({"job": "a"})).unwrap();
        held.started(&again, "a", 0);
        held.end(ended("a"), now);
        assert_eq!(
            held.take_ends().unwrap(),
            "a done after 0s\nstill running: b"
        );
    }
}
