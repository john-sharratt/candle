//! A wait that has gone on too long, told to the carrier waiting on it
//! (`docs/drone_hall.md` §5): on the world's authority, each moment, before
//! rest is settled — so the carrier told is the one the moment wakes.

use super::*;
use crate::api::now_ms;

impl Runtime {
    /// Tell every carrier of `hosted` whose wait passed its deadline what to
    /// do next, once for that wait.
    pub(crate) fn tell_the_overdue(&self, hosted: &Hosted) {
        let now = now_ms();
        for (npc, body) in self.bodies.in_world(hosted.id()) {
            let Some((since, text)) = hosted.sim(|s| s.overdue_for(&body, now)) else {
                continue;
            };
            hosted.with_sim(|s| s.missions.told_overdue(&body, since));
            tracing::info!(npc, since, "a carrier's wait went on too long: it is told");
            self.tell(
                npc,
                self.world_ms(npc),
                Salience::URGENT,
                EventKind::Nudge { text },
            );
        }
    }
}
