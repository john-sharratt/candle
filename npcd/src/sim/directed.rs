//! A carrier directing its mission's work, as the world sees it
//! (`docs/drone_hall.md` §5): whether it rests on what is out, and what it is
//! to be told when a wait has gone on too long — its mission's own state
//! ([`Mission::waits`]) read beside what it said on the mission's group.

use super::Sim;
use crate::engine::mission::Mission;

impl Sim {
    /// `body`'s own lines standing unanswered at the end of its mission's
    /// group: how many, and when the last was said. `None` when its last line
    /// there is somebody else's, or it has said nothing there.
    pub fn asked_on_group(&self, body: &str) -> Option<(usize, u64)> {
        let thread = self.missions.active(body)?.thread.as_ref()?;
        let t = self.threads.get(thread)?;
        let mine: Vec<u64> = t
            .messages
            .iter()
            .rev()
            .take_while(|m| m.from == body)
            .map(|m| m.at_ms)
            .collect();
        Some((mine.len(), *mine.first()?))
    }

    /// Whether `body` rests on its mission's work: what is out is still out,
    /// and it has not been told that the wait went on too long.
    pub fn rests_on_work(&self, body: &str) -> bool {
        self.missions
            .active(body)
            .is_some_and(|m| m.rests(self.asked_on_group(body)))
    }

    /// What `body` is to be told at `now` of a wait past its deadline: the
    /// wait's start and the words — see [`Mission::overdue`].
    pub fn overdue_for(&self, body: &str, now: u64) -> Option<(u64, String)> {
        self.missions
            .active(body)
            .and_then(|m: &Mission| m.overdue(self.asked_on_group(body), now))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::mission::{Origin, Todo};
    use crate::sim::phone::{Said, Who};

    /// **What a carrier asked on its group stands until somebody answers**:
    /// its trailing lines are counted, and a line of anybody else's ends the
    /// wait.
    #[test]
    fn what_a_carrier_asked_stands_until_somebody_answers() {
        let mut s = Sim::new();
        let wick = Who::new("wick", "Wick");
        let john = Who::new("u_john", "John");
        let thread = s
            .threads
            .open_standing("1 Fix the door", &[wick.clone(), john.clone()]);
        let mut m = Mission::new(
            "Fix the door.",
            vec![Todo::new("see the task through")],
            Origin::Lodged { by: "zen".into() },
        )
        .running("coder");
        m.thread = Some(thread.clone());
        s.missions.assign("wick", m);
        assert_eq!(s.asked_on_group("wick"), None);
        assert!(s.rests_on_work("wick"), "its task is not started yet");

        s.threads
            .send_on(
                &thread,
                "wick",
                Said::words("Which door, the front or the back?"),
            )
            .unwrap();
        s.threads
            .send_on(&thread, "wick", Said::words("It waits on which door."))
            .unwrap();
        let (asked, at) = s.asked_on_group("wick").unwrap();
        assert_eq!(asked, 2);
        assert!(at > 0);

        s.threads
            .send_on(&thread, "u_john", Said::words("The front."))
            .unwrap();
        assert_eq!(s.asked_on_group("wick"), None, "answered");
    }
}
