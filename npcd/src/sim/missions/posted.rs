//! The missions posted on the order table, and those a character that takes
//! no orders put on its own agenda, as their channels see them
//! (`docs/npcd_discord.md` §3.6): each by its number, with its brief — an
//! agenda's mission by its title — who carries it now, and the thread it is
//! talked about on.

use super::Missions;
use crate::engine::mission::Mission;

/// One mission posted on the table and not yet finished.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Posted {
    /// Its number on the table ([`Mission::posted`]).
    pub number: u64,
    pub brief: String,
    /// The body carrying it, once one took it: `None` while it waits.
    pub carrier: Option<String>,
    /// Its thread, once it was given one.
    pub thread: Option<String>,
}

/// `m` as its channel sees it, when it was numbered and is not finished: an
/// agenda's mission by its title, one posted on the table by its brief.
fn posted(m: &Mission, carrier: Option<&str>) -> Option<Posted> {
    (m.posted > 0 && m.report.is_none()).then(|| Posted {
        number: m.posted,
        brief: m
            .agendum
            .as_ref()
            .map_or_else(|| m.prompt.clone(), |a| a.title.clone()),
        carrier: carrier.map(str::to_string),
        thread: m.thread.clone(),
    })
}

impl Missions {
    /// Every posted mission still open, by number: carried, set aside on an
    /// agenda, lodged for a body, or waiting on the table for whoever takes
    /// it.
    pub fn posted_open(&self) -> Vec<Posted> {
        let carried = self
            .active
            .iter()
            .chain(
                self.held
                    .iter()
                    .flat_map(|(b, ms)| ms.iter().map(move |m| (b, m))),
            )
            .filter_map(|(body, m)| posted(m, Some(body)));
        let waiting = self
            .lodged
            .values()
            .flatten()
            .chain(self.pool.iter())
            .filter_map(|m| posted(m, None));
        let mut all: Vec<Posted> = carried.chain(waiting).collect();
        all.sort_by_key(|p| p.number);
        all.dedup_by_key(|p| p.number);
        all
    }

    /// Give posted mission `number` thread `thread`, wherever it is held.
    pub fn give_thread(&mut self, number: u64, thread: &str) {
        self.mission_threads.insert(thread.to_string());
        for m in self
            .active
            .values_mut()
            .chain(self.held.values_mut().flatten())
            .chain(self.lodged.values_mut().flatten())
            .chain(self.pool.iter_mut())
            .filter(|m| m.posted == number)
        {
            m.thread = Some(thread.to_string());
        }
    }

    /// Who carries the open mission whose group is `thread`: what is said
    /// there to nobody in particular is said to them.
    pub fn carrier_on(&self, thread: &str) -> Option<String> {
        self.posted_open()
            .into_iter()
            .find(|p| p.thread.as_deref() == Some(thread))
            .and_then(|p| p.carrier)
    }

    /// Whether `thread` is a posted mission's group, open or closed.
    pub fn is_mission_thread(&self, thread: &str) -> bool {
        self.mission_threads.contains(thread)
    }

    /// Every thread a posted mission was given.
    pub fn mission_threads(&self) -> Vec<String> {
        self.mission_threads.iter().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::mission::{Origin, Todo};
    use crate::sim::agenda::Priority;

    fn mission(brief: &str) -> Mission {
        Mission::new(
            brief,
            vec![Todo::new("do it")],
            Origin::Lodged {
                by: "u_john".into(),
            },
        )
    }

    /// **A posted mission is numbered, and open while it waits or is
    /// carried**; one given a thread keeps it as it moves, and one never
    /// posted is no posted mission.
    #[test]
    fn a_posted_mission_is_numbered_and_followed_to_its_carrier() {
        let mut m = Missions::default();
        m.post(mission("Pair the den television."), None);
        m.post(mission("Fix the door sensor."), Some("wick"));
        m.assign("umbra", mission("A routine nobody posted."));
        let open = m.posted_open();
        assert_eq!(
            open.iter()
                .map(|p| (p.number, p.carrier.clone()))
                .collect::<Vec<_>>(),
            [(1, None), (2, None)]
        );
        m.give_thread(2, "th40");
        assert!(m.is_mission_thread("th40"));
        let taken = m.lodged.get_mut("wick").unwrap().remove(0);
        m.assign("wick", taken);
        let carried = m.posted_open();
        assert_eq!(carried[1].carrier.as_deref(), Some("wick"));
        assert_eq!(carried[1].thread.as_deref(), Some("th40"));
        assert_eq!(m.carrier_on("th40").as_deref(), Some("wick"));
        assert_eq!(m.carrier_on("th41"), None);
        assert_eq!(carried[1].brief, "Fix the door sensor.");
    }

    /// **A mission on an agenda is numbered with the table's**, named by its
    /// title and carried by the character whose agenda it is.
    #[test]
    fn an_agendas_mission_is_numbered_and_carried_by_its_keeper() {
        let mut m = Missions::default();
        m.post(mission("Fix the door sensor."), None);
        let own = Mission::new(
            "Pair the den television, then turn it on.",
            vec![Todo::new("pair it")],
            Origin::Own,
        );
        m.agenda_add("zen", own, "Onboard the den TV", Priority::Now)
            .unwrap();
        let open = m.posted_open();
        assert_eq!(
            open.iter()
                .map(|p| (p.number, p.brief.as_str(), p.carrier.as_deref()))
                .collect::<Vec<_>>(),
            [
                (1, "Fix the door sensor.", None),
                (2, "Onboard the den TV", Some("zen"))
            ]
        );
    }
}
