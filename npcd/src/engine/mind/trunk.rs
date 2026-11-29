//! A character's trunk: the one conversation it lives in
//! (`docs/fork_and_merge.md` §11.3).
//!
//! A trunk does not roll with the day or the chapter, and keeps every turn: its
//! window moves on, and what falls out of it stays in the substrate, found by
//! recall. The one thing that starts a new trunk is a change to the frame it is
//! written under — a new prompt, a new act catalogue — because a history in a
//! shape the character can no longer produce is not one to keep writing. The
//! new trunk is the next **generation**, and continues the one before it by
//! lineage from that one's last sealed turn, so the history carries over.
//!
//! A character that has never had a trunk continues the newest of the
//! conversations it held per day and chapter before trunks existed.

use candle_conversation::projection::TimelineId;

/// A generation of a character's trunk, by name.
pub fn trunk_id(npc_id: u64, generation: u32) -> String {
    format!("{}{generation}", trunks_of(npc_id))
}

/// The prefix every generation of `npc_id`'s trunk is named under.
pub fn trunks_of(npc_id: u64) -> String {
    format!("npc-{npc_id}-trunk-")
}

/// The generation `id` names, when it names one of `npc_id`'s trunks.
pub fn generation_of(npc_id: u64, id: &str) -> Option<u32> {
    id.strip_prefix(&trunks_of(npc_id))?.parse().ok()
}

/// The prefix the conversations a character held per day and chapter were
/// named under, before it had a trunk.
pub fn days_of(npc_id: u64) -> String {
    format!("npc-{npc_id}-day-")
}

/// The day and chapter `id` names, when it names one of `npc_id`'s day
/// conversations (`npc-<id>-day-<day>-chapter-<chapter>`).
pub fn day_of(npc_id: u64, id: &str) -> Option<(u64, u64)> {
    let rest = id.strip_prefix(&days_of(npc_id))?;
    let (day, chapter) = rest.split_once("-chapter-")?;
    Some((day.parse().ok()?, chapter.parse().ok()?))
}

/// One of a character's conversations, as the log holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Held {
    pub timeline: TimelineId,
    pub kind: HeldKind,
    /// The frame it was written under, when it was tagged with one.
    pub frame: Option<String>,
}

/// Which of a character's conversations it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeldKind {
    /// A generation of its trunk.
    Trunk(u32),
    /// A conversation it held for a day and a chapter.
    Day { day: u64, chapter: u64 },
}

/// How a character's trunk is opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Opening {
    /// Its newest generation, written under this frame.
    Rejoin {
        timeline: TimelineId,
        generation: u32,
    },
    /// A new generation, continuing `continues` when there is a conversation
    /// to continue.
    Mint {
        generation: u32,
        continues: Option<TimelineId>,
    },
}

/// How the character holding `held` opens its trunk under `frame`.
///
/// The newest generation is rejoined when it was written under `frame`, and
/// continued by the next one when it was not. With no trunk at all, the first
/// generation continues the newest day conversation — the latest day, and of
/// that day the latest chapter.
pub fn opening(held: &[Held], frame: &str) -> Opening {
    let newest = held
        .iter()
        .filter_map(|h| match h.kind {
            HeldKind::Trunk(g) => Some((g, h)),
            HeldKind::Day { .. } => None,
        })
        .max_by_key(|(g, _)| *g);
    match newest {
        Some((generation, h)) if h.frame.as_deref() == Some(frame) => Opening::Rejoin {
            timeline: h.timeline,
            generation,
        },
        Some((generation, h)) => Opening::Mint {
            generation: generation + 1,
            continues: Some(h.timeline),
        },
        None => Opening::Mint {
            generation: 0,
            continues: held
                .iter()
                .filter_map(|h| match h.kind {
                    HeldKind::Day { day, chapter } => Some(((day, chapter), h.timeline)),
                    HeldKind::Trunk(_) => None,
                })
                .max_by_key(|(at, _)| *at)
                .map(|(_, tl)| tl),
        },
    }
}

/// The day conversations a trunk opened by `opening` leaves behind: every one
/// but the one it continues. A trunk's own generations are never among them —
/// each continues the one before, so the oldest still carries the start of the
/// character's history.
pub fn left_behind(held: &[Held], opening: &Opening) -> Vec<TimelineId> {
    let continued = match opening {
        Opening::Mint { continues, .. } => *continues,
        Opening::Rejoin { .. } => None,
    };
    held.iter()
        .filter(|h| matches!(h.kind, HeldKind::Day { .. }))
        .map(|h| h.timeline)
        .filter(|tl| Some(*tl) != continued)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tl(n: u64) -> TimelineId {
        TimelineId::from_raw(n).unwrap()
    }

    fn trunk(n: u64, generation: u32, frame: &str) -> Held {
        Held {
            timeline: tl(n),
            kind: HeldKind::Trunk(generation),
            frame: Some(frame.into()),
        }
    }

    fn day(n: u64, day: u64, chapter: u64) -> Held {
        Held {
            timeline: tl(n),
            kind: HeldKind::Day { day, chapter },
            frame: Some("old".into()),
        }
    }

    #[test]
    fn names_are_derived_and_read_back() {
        assert_eq!(trunk_id(7, 0), "npc-7-trunk-0");
        assert_eq!(trunk_id(7, 12), "npc-7-trunk-12");
        assert_eq!(generation_of(7, "npc-7-trunk-12"), Some(12));
        assert_eq!(generation_of(7, "npc-17-trunk-1"), None);
        assert_eq!(generation_of(7, "npc-7-trunk-x"), None);
        assert_eq!(day_of(7, "npc-7-day-20785-chapter-3"), Some((20785, 3)));
        assert_eq!(day_of(7, "npc-7-day-20785"), None);
        assert_eq!(day_of(7, "npc-8-day-1-chapter-0"), None);
    }

    /// **The trunk does not roll**: under the frame it was written in, the
    /// newest generation is the one rejoined, whatever day it is.
    #[test]
    fn the_newest_generation_is_rejoined_under_its_own_frame() {
        let held = [trunk(1, 0, "a"), trunk(2, 1, "b"), day(3, 9, 0)];
        assert_eq!(
            opening(&held, "b"),
            Opening::Rejoin {
                timeline: tl(2),
                generation: 1
            }
        );
        assert!(left_behind(&held, &opening(&held, "b")) == [tl(3)]);
    }

    /// **A frame change starts the next generation, continuing the last.**
    #[test]
    fn a_new_frame_continues_the_newest_generation() {
        let held = [trunk(1, 0, "a"), trunk(2, 1, "b")];
        assert_eq!(
            opening(&held, "c"),
            Opening::Mint {
                generation: 2,
                continues: Some(tl(2))
            }
        );
    }

    /// **A character's first trunk continues its newest day conversation**,
    /// and the others are left behind.
    #[test]
    fn the_first_trunk_continues_the_latest_day_and_chapter() {
        let held = [day(1, 9, 3), day(2, 10, 0), day(3, 10, 1), day(4, 8, 7)];
        let first = opening(&held, "a");
        assert_eq!(
            first,
            Opening::Mint {
                generation: 0,
                continues: Some(tl(3))
            }
        );
        assert_eq!(left_behind(&held, &first), [tl(1), tl(2), tl(4)]);
        assert_eq!(
            opening(&[], "a"),
            Opening::Mint {
                generation: 0,
                continues: None
            }
        );
    }

    /// A generation that was never tagged with a frame is continued, never
    /// rejoined.
    #[test]
    fn an_untagged_generation_is_continued() {
        let mut held = trunk(5, 3, "a");
        held.frame = None;
        assert_eq!(
            opening(&[held], "a"),
            Opening::Mint {
                generation: 4,
                continues: Some(tl(5))
            }
        );
    }
}
