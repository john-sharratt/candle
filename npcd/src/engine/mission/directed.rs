//! A mission whose work is a task, as its carrier directs it
//! (`docs/drone_hall.md` §4, §5): what it waits on, and when that wait has gone
//! on too long.
//!
//! A carrier waits — rests, taking no turn — while its mission's work is out:
//! the task the engine started for it running, research it started running, or
//! a question it asked on the mission's group unanswered. It is woken by what
//! changes that: news from the task, research's answer, a person's line on the
//! group. And it is woken by a wait passing its deadline, told what to do next,
//! once for that wait.

use super::Mission;
use crate::engine::zen_task::role::RUN_GRANTS;

/// One minute, in milliseconds.
const MINUTE: u64 = 60_000;

/// How long a coder's or a keeper's task may say nothing.
pub const TASK_QUIET: u64 = 60 * MINUTE;

/// How long a researcher may say nothing — the mission's own, or research its
/// carrier started.
pub const RESEARCH_QUIET: u64 = 20 * MINUTE;

/// How long a question on the mission's group may go unanswered.
pub const PERSON_QUIET: u64 = 30 * MINUTE;

/// What a carrier's mission waits on, each with when the wait began — the
/// last news, or the carrier's own last line on the group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Waits {
    /// The task the mission runs, as `role`; `since` is `0` while the engine
    /// has not started it yet, which has no deadline.
    Task { role: String, since: u64 },
    /// Research its carrier started, the longest-waiting first.
    Research { since: u64 },
    /// A question it asked on the mission's group: how many of its own lines
    /// stand there unanswered, the last at `since`.
    Person { since: u64, asked: usize },
}

impl Waits {
    /// When the wait began.
    pub fn since(&self) -> u64 {
        match self {
            Waits::Task { since, .. } | Waits::Research { since } | Waits::Person { since, .. } => {
                *since
            }
        }
    }

    /// How long it may go on before its carrier is told.
    pub fn quiet(&self) -> u64 {
        match self {
            Waits::Task { role, .. } if role == "researcher" => RESEARCH_QUIET,
            Waits::Task { .. } => TASK_QUIET,
            Waits::Research { .. } => RESEARCH_QUIET,
            Waits::Person { .. } => PERSON_QUIET,
        }
    }

    /// What the carrier is told when it has gone on too long.
    pub fn overdue_text(&self) -> String {
        let minutes = self.quiet() / MINUTE;
        match self {
            Waits::Task { .. } => format!(
                "Your mission's task has said nothing for {minutes} minutes. Ask it where it \
                 stands with `task_nudge`; if it has failed and cannot go on, `report_stuck` at \
                 the work terminal with what it last said."
            ),
            Waits::Research { .. } => format!(
                "Research you started has said nothing for {minutes} minutes. Answer your task \
                 with what you know so far, or ask again with `research`, more narrowly."
            ),
            Waits::Person { asked: 1, .. } => format!(
                "Nobody has answered on your mission's group for {minutes} minutes. Ask once \
                 more there, saying what waits on the answer."
            ),
            Waits::Person { .. } => "Nobody has answered on your mission's group. \
                                     `report_stuck` at the work terminal, with the question \
                                     still open."
                .to_string(),
        }
    }
}

impl Mission {
    /// The same mission, running its work as a task in `role`: the engine
    /// starts it, and its carrier is lent the acts that direct it.
    pub fn running(mut self, role: &str) -> Self {
        self.runs = Some(role.to_string());
        for g in RUN_GRANTS {
            if !self.grants.iter().any(|x| x == g) {
                self.grants.push((*g).to_string());
            }
        }
        self
    }

    /// What the mission waits on, if anything: nothing once research came
    /// back or its task could not be started — its carrier has that to act on.
    /// `person` is the carrier's own unanswered lines on the mission's group:
    /// how many, and when the last was said.
    pub fn waits(&self, person: Option<(usize, u64)>) -> Option<Waits> {
        if self.answered || self.start_refused.is_some() {
            return None;
        }
        if let Some(since) = self
            .research
            .iter()
            .filter(|t| t.running)
            .map(|t| t.since_ms)
            .min()
        {
            return Some(Waits::Research { since });
        }
        match (&self.runs, &self.task) {
            (Some(role), None) => {
                return Some(Waits::Task {
                    role: role.clone(),
                    since: 0,
                })
            }
            (role, Some(t)) if t.running => {
                return Some(Waits::Task {
                    role: role.clone().unwrap_or_else(|| "coder".to_string()),
                    since: t.since_ms,
                })
            }
            _ => {}
        }
        person.map(|(asked, since)| Waits::Person { since, asked })
    }

    /// Whether its carrier rests: it waits on something, and has not already
    /// been told that wait went on too long.
    pub fn rests(&self, person: Option<(usize, u64)>) -> bool {
        self.waits(person)
            .is_some_and(|w| w.since() == 0 || w.since() != self.overdue_told)
    }

    /// What its carrier is to be told at `now`, when the wait it is on has gone
    /// past its deadline and it has not been told so: the wait's start, to note
    /// as told, and the words.
    pub fn overdue(&self, person: Option<(usize, u64)>, now: u64) -> Option<(u64, String)> {
        let w = self.waits(person)?;
        let since = w.since();
        (since > 0 && since != self.overdue_told && now.saturating_sub(since) >= w.quiet())
            .then(|| (since, w.overdue_text()))
    }

    /// Its carrier acted on it — answered or steered its task, started
    /// research: what came back is no longer waiting on it, and its task's
    /// clock starts again from `now`.
    pub fn directed(&mut self, now: u64) {
        self.answered = false;
        if let Some(t) = self.task.as_mut() {
            t.since_ms = now;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::mission::{Origin, Todo};
    use crate::engine::zen_task::Task;

    fn coding() -> Mission {
        Mission::new(
            "Fix the door sensor.",
            vec![Todo::new("see the task through")],
            Origin::Lodged { by: "zen".into() },
        )
        .running("coder")
    }

    fn task(running: bool, since_ms: u64) -> Task {
        Task {
            handle: "task:mission-1-0/fix".into(),
            heard: 0,
            running,
            since_ms,
        }
    }

    /// **Running a task lends the acts that direct it**, once each.
    #[test]
    fn running_a_task_lends_the_acts_that_direct_it() {
        let m = coding().running("coder");
        assert_eq!(m.runs.as_deref(), Some("coder"));
        assert_eq!(m.grants, ["task_reply", "task_nudge", "research"]);
    }

    /// **A carrier waits on its task until it asks something**: unstarted it
    /// waits with no deadline, running it waits from its last news, and asking
    /// — with nothing said on the group — it does not wait at all.
    #[test]
    fn a_carrier_waits_on_its_task_until_it_asks() {
        let mut m = coding();
        assert_eq!(
            m.waits(None),
            Some(Waits::Task {
                role: "coder".into(),
                since: 0
            })
        );
        assert!(m.rests(None));
        assert_eq!(m.overdue(None, u64::MAX), None, "unstarted has no deadline");

        m.task = Some(task(true, 1_000));
        assert!(m.rests(None));
        m.task = Some(task(false, 1_000));
        assert_eq!(m.waits(None), None, "asking: the carrier is up");
        assert_eq!(
            m.waits(Some((1, 5_000))),
            Some(Waits::Person {
                since: 5_000,
                asked: 1
            }),
            "asking, and its carrier asked a person: it waits on them"
        );
    }

    /// **Research out holds the carrier, and its answer wakes it**: running
    /// research comes first, and an answer not yet acted on wakes the carrier
    /// whatever else is out.
    #[test]
    fn research_holds_the_carrier_and_its_answer_wakes_it() {
        let mut m = coding();
        m.task = Some(task(false, 1_000));
        m.research = vec![task(true, 9_000), task(true, 7_000)];
        assert_eq!(m.waits(None), Some(Waits::Research { since: 7_000 }));
        m.research = vec![task(false, 7_000)];
        m.answered = true;
        assert_eq!(m.waits(None), None);
        m.directed(20_000);
        assert!(!m.answered);
        assert_eq!(m.task.as_ref().unwrap().since_ms, 20_000);
    }

    /// **A wait past its deadline is told once, with what to do**: a coder's
    /// task at sixty minutes, research at twenty, a person at thirty — asked
    /// once, to ask again; asked twice, to report it stuck. Told, the carrier
    /// is up until the wait changes.
    #[test]
    fn a_wait_past_its_deadline_is_told_once() {
        let mut m = coding();
        m.task = Some(task(true, 1_000));
        assert_eq!(m.overdue(None, 1_000 + TASK_QUIET - 1), None);
        let (since, said) = m.overdue(None, 1_000 + TASK_QUIET).unwrap();
        assert_eq!(since, 1_000);
        assert_eq!(
            said,
            "Your mission's task has said nothing for 60 minutes. Ask it where it stands with \
             `task_nudge`; if it has failed and cannot go on, `report_stuck` at the work terminal \
             with what it last said."
        );
        m.overdue_told = since;
        assert_eq!(m.overdue(None, u64::MAX), None, "told once");
        assert!(!m.rests(None), "told: it is up");

        m.task = Some(task(false, 1_000));
        let asked_once = Some((1, 50_000));
        assert_eq!(
            m.overdue(asked_once, 50_000 + PERSON_QUIET).unwrap().1,
            "Nobody has answered on your mission's group for 30 minutes. Ask once more there, \
             saying what waits on the answer."
        );
        assert_eq!(
            m.overdue(Some((2, 90_000)), 90_000 + PERSON_QUIET)
                .unwrap()
                .1,
            "Nobody has answered on your mission's group. `report_stuck` at the work terminal, \
             with the question still open."
        );
        m.research = vec![task(true, 5_000)];
        assert_eq!(m.overdue(None, 5_000 + RESEARCH_QUIET - 1), None);
        assert!(m.overdue(None, 5_000 + RESEARCH_QUIET).is_some());
    }

    /// **A task that could not be started wakes its carrier** to report it.
    #[test]
    fn a_task_refused_its_start_wakes_its_carrier() {
        let mut m = coding();
        m.start_refused = Some("no such role".into());
        assert_eq!(m.waits(None), None);
    }
}
