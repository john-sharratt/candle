//! Asking a character's world what stands before it, ahead of its turn
//! (`docs/perception_view.md` §3).
//!
//! A turn of the mind, of a request's fork and of a conversation each ask once, with no
//! lock held, just before they decode.

use super::*;
use crate::api::now_ms;
use crate::engine::view::news::News;
use crate::engine::view::{Seen, Slot, Spot, JOBS};

impl Runtime {
    /// What stands before `npc_id` in `world` now, in the slots `minds`' schema leaves
    /// it. `None` for a world that fills none.
    ///
    /// A slot filled from the world's list of jobs ([`JOBS`]) is npcd's to write, from
    /// what it was last told of them.
    pub async fn look(&self, minds: &Minds, npc_id: u64, world: &str) -> Option<Seen> {
        let (jobs, asked) = slots_of(minds);
        let seen = self.views.look(npc_id, world, &asked).await;
        self.with_jobs(npc_id, seen, jobs)
    }

    /// [`Self::look`], and hear what `world` tells once, for the mind's own turn. It
    /// reaches the mind by [`Self::tell_news`].
    pub(super) async fn listen(&self, minds: &Minds, npc_id: u64, world: &str) -> Option<Seen> {
        let (jobs, asked) = slots_of(minds);
        let seen = self.views.listen(npc_id, world, &asked).await;
        self.with_jobs(npc_id, seen, jobs)
    }

    /// Put what a turn is told of its world's `news` into its `events`, and say what of
    /// them that is: for [`Self::news_told`], once the turn has read them. What happened
    /// is told at once. A chapter's end asks for a note, so it waits for a turn that is
    /// `quiet` and in which nothing presses (`docs/keeper_in_the_game.md` §6).
    pub(super) fn tell_news(
        &self,
        mut news: News,
        quiet: bool,
        world_ms: u64,
        events: &mut Vec<Event>,
    ) -> News {
        if !quiet || news.presses() {
            news.ended.clear();
        }
        let happened = news.happened(now_ms()).map(|text| EventKind::Description { text });
        let chapters = news.chapters().map(|text| EventKind::Nudge { text });
        for kind in happened.into_iter().chain(chapters) {
            let seq = self.scheduler.next_seq();
            events.push(Event::new(seq, world_ms, Salience::NORMAL, kind));
        }
        news
    }

    /// `npc_id` has read `news` of `world`'s. A chapter that ended is written up in its
    /// journal next.
    pub(super) fn news_told(&self, npc_id: u64, world: &str, news: &News) {
        self.views.was_told(npc_id, world, news);
        if !news.ended.is_empty() {
            self.scheduler.journal_chapter_ended(npc_id);
        }
    }

    /// What `npc_id` sees, with its jobs in the slots that are npcd's to fill.
    fn with_jobs(&self, npc_id: u64, seen: Option<Seen>, jobs: Vec<Slot>) -> Option<Seen> {
        if jobs.is_empty() || !self.is_working(npc_id) {
            return seen;
        }
        let mut seen = seen.unwrap_or_default();
        let listed = self.jobs_listed(npc_id).map(|text| Spot {
            hash: String::new(),
            knot: None,
            text,
            names: Vec::new(),
        });
        let filled = jobs.into_iter().map(|s| (s.name, vec![listed.clone()]));
        seen.slots.extend(filled);
        Some(seen)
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

/// The slots npcd fills from a character's jobs, and those its world is asked for.
fn slots_of(minds: &Minds) -> (Vec<Slot>, Vec<Slot>) {
    minds.view_slots().into_iter().partition(|s| s.from == JOBS)
}

#[cfg(test)]
mod tests {
    use super::super::tests_support::tests::rt;
    use super::*;
    use crate::engine::view::news::{Chapter, Happened, Heard};

    /// **What happened is told at once, and a chapter's end in a quiet turn.** Kept back,
    /// it is no news that was told, and the world repeats it.
    #[test]
    fn a_chapter_ends_in_a_quiet_turn() {
        let rt = rt();
        let at_ms = now_ms();
        let news = |pressing: bool| News {
            ended: vec![Chapter {
                name: "The wall".into(),
                how: "finished".into(),
            }],
            heard: Some(Heard {
                news: vec![Happened {
                    at_ms,
                    text: "A wall fell".into(),
                    pressing,
                }],
                newest: 3,
                missed: false,
            }),
        };
        let told = |quiet: bool, pressing: bool| {
            let mut events = Vec::new();
            let told = rt.tell_news(news(pressing), quiet, 0, &mut events);
            assert_eq!(told.heard, news(pressing).heard);
            assert_eq!(events.len(), 1 + told.ended.len());
            told.ended.len()
        };
        assert_eq!(told(true, false), 1);
        assert_eq!(told(false, false), 0);
        assert_eq!(told(true, true), 0);
    }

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
