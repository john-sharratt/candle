//! Asking a character's world what stands before it, ahead of its turn
//! (`docs/perception_view.md` §3).
//!
//! A turn of the mind, of a request's fork and of a conversation each ask once, with no
//! lock held, just before they decode.

use super::*;
use crate::engine::view::{Seen, Slot};

impl Runtime {
    /// What stands before `npc_id` in `world` now, in the slots `minds`' schema leaves
    /// it. `None` for a world that fills none.
    pub async fn look(&self, minds: &Minds, npc_id: u64, world: &str) -> Option<Seen> {
        self.views.look(npc_id, world, &minds.view_slots()).await
    }

    /// Leave out of `events` what `world` says in `slots`: the situation of a character
    /// whose world fills its view, which it reads there.
    pub(super) fn leave_out_the_viewed(
        &self,
        slots: &[Slot],
        world: &str,
        events: &mut Vec<Event>,
    ) {
        if self.views.fills(world, slots) {
            events.retain(|e| !matches!(e.kind, EventKind::Situation { .. }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests_support::tests::rt;
    use super::*;

    /// **A character whose world fills its view reads no situation, and every other
    /// reads it as ever**; what happened is told to both.
    #[test]
    fn a_viewed_world_has_no_situation() {
        let rt = rt();
        let attached = json!({"attached": "http://127.0.0.1:8095"});
        rt.views.follow([("game", &attached), ("moon", &json!({}))]);
        let slots = [Slot {
            name: "now".into(),
            from: "http://local/perceive".into(),
            spots: 1,
        }];
        let left = |world: &str, slots: &[Slot]| {
            let mut events: Vec<Event> = [
                EventKind::Situation {
                    text: "You stand in the hall.".into(),
                },
                EventKind::Nudge {
                    text: "The bell rings.".into(),
                },
            ]
            .into_iter()
            .map(|kind| Event::new(1, 0, Salience::IDLE, kind))
            .collect();
            rt.leave_out_the_viewed(slots, world, &mut events);
            events.len()
        };
        assert_eq!(left("game", &slots), 1);
        assert_eq!(left("moon", &slots), 2);
        assert_eq!(left("game", &[]), 2, "a mind with no slot to fill");
    }
}
