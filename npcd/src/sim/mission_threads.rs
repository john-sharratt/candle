//! Each posted mission's group, kept as its mission stands
//! (`docs/npcd_discord.md` §3.6).
//!
//! A mission posted on the order table is talked about on a group of its own,
//! named for its number and brief. Its members are `everyone` — the household
//! and the characters that take no orders — and the character carrying it
//! now: taken, its carrier comes onto the group at its end; passed on, the
//! last carrier is taken off and the next brought on. A mission finished —
//! reported, rejected or called off — has its group closed: kept, offered to
//! nobody, and its channel archived.

use std::collections::BTreeSet;

use super::phone::Who;
use super::Sim;

/// How many words of a mission's brief its group is named with.
const NAME_WORDS: usize = 6;

/// What posted mission `number`'s group is called: its number, then the
/// first words of its brief.
pub fn group_name(number: u64, brief: &str) -> String {
    let words: Vec<&str> = brief
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .take(NAME_WORDS)
        .collect();
    format!("{number} {}", words.join(" ")).trim().to_string()
}

impl Sim {
    /// Keep every posted mission's group as its mission stands: `everyone` on
    /// it, and its carrier, named as `name_of` calls a body.
    pub fn keep_mission_threads(&mut self, everyone: &[Who], name_of: impl Fn(&str) -> String) {
        let mut open: BTreeSet<String> = BTreeSet::new();
        for p in self.missions.posted_open() {
            let thread = match &p.thread {
                Some(t) => t.clone(),
                None => {
                    let id = self
                        .threads
                        .open_standing(&group_name(p.number, &p.brief), everyone);
                    self.missions.give_thread(p.number, &id);
                    id
                }
            };
            let carrier = p.carrier.as_ref().map(|b| Who::new(b, &name_of(b)));
            let wanted: Vec<&Who> = everyone.iter().chain(carrier.iter()).collect();
            for who in &wanted {
                self.threads.join(&thread, who);
            }
            let on: Vec<String> = self
                .threads
                .get(&thread)
                .map(|t| t.members.iter().map(|m| m.id.clone()).collect())
                .unwrap_or_default();
            for gone in on.iter().filter(|m| !wanted.iter().any(|w| &w.id == *m)) {
                self.threads.take_off(&thread, gone);
            }
            open.insert(thread);
        }
        for finished in self
            .missions
            .mission_threads()
            .into_iter()
            .filter(|t| !open.contains(t))
        {
            self.threads.close(&finished);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::mission::{Mission, Origin, Todo};

    fn mission(brief: &str) -> Mission {
        Mission::new(
            brief,
            vec![Todo::new("do it")],
            Origin::Lodged {
                by: "u_john".into(),
            },
        )
    }

    fn members(s: &Sim, thread: &str) -> Vec<String> {
        s.threads
            .get(thread)
            .unwrap()
            .members
            .iter()
            .map(|m| m.id.clone())
            .collect()
    }

    /// **A group is named for its mission's number and first words.**
    #[test]
    fn a_missions_group_is_named_for_it() {
        assert_eq!(
            group_name(17, "Pair the den television, then turn it on."),
            "17 Pair the den television then turn"
        );
        assert_eq!(group_name(3, "  "), "3");
    }

    /// **A mission's group follows its carrier, and closes with it**: the
    /// household and Zen on it from its posting, the carrier brought on as it
    /// takes it and taken off as it passes it on, and the group closed when
    /// the mission is done.
    #[test]
    fn a_missions_group_follows_its_carrier_and_closes_with_it() {
        let mut s = Sim::new();
        let everyone = [Who::new("u_john", "John"), Who::new("zen", "Zen")];
        let name_of = |b: &str| b.to_uppercase();
        s.missions
            .post(mission("Pair the den television."), Some("wick"));
        s.keep_mission_threads(&everyone, name_of);
        let thread = s.missions.posted_open()[0].thread.clone().unwrap();
        assert_eq!(
            members(&s, &thread),
            ["u_john", "zen"],
            "waiting: no carrier"
        );
        assert_eq!(
            s.threads.get(&thread).unwrap().name,
            "1 Pair the den television"
        );

        let taken = s.missions.take_lodged("wick").unwrap();
        s.missions.assign("wick", taken);
        s.keep_mission_threads(&everyone, name_of);
        assert_eq!(members(&s, &thread), ["u_john", "zen", "wick"]);

        let passed = s.missions.active("wick").unwrap().clone();
        s.missions.cancel("wick");
        s.missions.assign("umbra", passed);
        s.keep_mission_threads(&everyone, name_of);
        assert_eq!(members(&s, &thread), ["u_john", "zen", "umbra"]);

        s.missions.cancel("umbra");
        s.keep_mission_threads(&everyone, name_of);
        assert!(
            !s.threads.get(&thread).unwrap().open,
            "closed with its mission"
        );
        assert!(s.missions.is_mission_thread(&thread));
    }
}
