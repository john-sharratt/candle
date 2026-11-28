//! Every posted mission's group kept as its mission stands, on the world's
//! authority, each moment (`docs/npcd_discord.md` §3.6).
//!
//! Its standing members are everyone on the world's own channel who is not a
//! character taking orders: every person, and every character that takes no
//! orders (Zen). The carrier comes and goes with the mission
//! (`Sim::keep_mission_threads`).

use crate::sim::phone::{Who, CHANNEL};
use crate::world::Hosted;

use super::Runtime;

impl Runtime {
    /// Keep `hosted`'s posted missions' groups as their missions stand.
    pub(crate) fn keep_mission_groups(&self, hosted: &Hosted) {
        if hosted
            .sim(|s| s.missions.posted_open().is_empty() && s.missions.mission_threads().is_empty())
        {
            return;
        }
        let characters: Vec<String> = self
            .bodies
            .in_world(hosted.id())
            .into_iter()
            .map(|(_, body)| body)
            .collect();
        let everyone = standing_members(hosted, &characters);
        let names: Vec<(String, String)> =
            hosted.read(|w| w.actors().map(|a| (a.id.clone(), a.name.clone())).collect());
        let name_of = |body: &str| {
            names
                .iter()
                .find(|(id, _)| id == body)
                .map_or_else(|| body.to_string(), |(_, name)| name.clone())
        };
        hosted.with_sim(|s| s.keep_mission_threads(&everyone, name_of));
    }
}

/// Who stands on every mission's group: each member of `hosted`'s own channel
/// that is a person — no character's body of `characters` — or a character
/// that takes no orders.
fn standing_members(hosted: &Hosted, characters: &[String]) -> Vec<Who> {
    hosted.sim(|s| {
        s.threads
            .iter()
            .find(|t| t.permanent && t.name == CHANNEL)
            .map(|t| {
                t.members
                    .iter()
                    .filter(|m| !m.id.starts_with("visitor:"))
                    .filter(|m| !characters.contains(&m.id) || s.missions.is_unordered(&m.id))
                    .map(|m| Who::new(&m.id, &m.name))
                    .collect()
            })
            .unwrap_or_default()
    })
}
