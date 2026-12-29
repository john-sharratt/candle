//! What the decks' tracks sound like, for whatever draws them: each looked up
//! once, when a deck loads it, by a thread of its own, since rekordbox's
//! analysis is read from the disk and no frame waits on that. A track is known
//! before it is brought in, so a blend is drawn from its first beat.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};

use super::moment::Feel;
use super::picked::{Picked, Picks};
use crate::deck::{Known, Snapshot};
use crate::music::sound::Sound;
use crate::music::{Profile, TrackId};

/// How often the decks are looked at for a new track.
const LOOK: Duration = Duration::from_millis(100);

/// A track on a deck, what it sounds like and how it feels all through.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Playing {
    pub track: TrackId,
    pub sound: Sound,
    pub feel: Feel,
    /// The scenes picked for it; none while nobody has.
    pub picked: Option<Picked>,
}

impl Playing {
    pub fn of(p: Profile) -> Playing {
        Playing {
            feel: Feel::of(&p),
            track: p.id,
            sound: p.sound,
            picked: None,
        }
    }

    /// `p` with what `picks` has for it.
    pub fn with(p: Profile, picks: &Picks) -> Playing {
        let picked = picks.of(&p);
        Playing {
            picked,
            ..Playing::of(p)
        }
    }
}

/// The tracks on the decks in `snap` that are named, each once.
pub fn on_decks(snap: &Snapshot) -> Vec<TrackId> {
    let mut out: Vec<TrackId> = Vec::new();
    for t in snap.decks.iter().filter_map(|d| d.track.as_ref()) {
        if !out.contains(t) {
            out.push(t.clone());
        }
    }
    out
}

/// What `held` becomes with `now` on the decks: a track still there as it was,
/// a new one as it is `known`, one that is not left out.
pub fn turned(
    held: &[Arc<Playing>],
    now: &[TrackId],
    known: impl Fn(&TrackId) -> Option<Playing>,
) -> Vec<Arc<Playing>> {
    now.iter()
        .filter_map(|track| {
            if let Some(h) = held.iter().find(|h| h.track == *track) {
                return Some(h.clone());
            }
            known(track).map(Arc::new)
        })
        .collect()
}

/// `playing` kept the decks' tracks, with what `picks` has for each, until
/// `stop`.
pub fn follow(
    snapshot: impl Fn() -> Arc<Snapshot>,
    known: &Known,
    picks: &Picks,
    playing: &ArcSwap<Vec<Arc<Playing>>>,
    stop: &AtomicBool,
) {
    let mut last = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        let now = on_decks(&snapshot());
        // A track nobody knows is asked after once, not at every look.
        if now != last {
            let look = |id: &TrackId| Some(Playing::with(known.profile(id)?, picks));
            // Looked up before the turn, which another's change may take again.
            let new = turned(&playing.load(), &now, look);
            let found = |id: &TrackId| {
                let p = new.iter().find(|p| p.track == *id);
                p.map(|p| Playing::clone(p))
            };
            playing.rcu(|held| turned(held, &now, found));
            last = now;
        }
        thread::sleep(LOOK);
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::music::track::fixture::club;

    /// **A track is looked up once**, kept while a deck holds it, and let go
    /// with it; one nobody knows is left out.
    #[test]
    fn a_track_is_looked_up_when_a_deck_loads_it() {
        let asked = Cell::new(0);
        let look = |id: &TrackId| {
            asked.set(asked.get() + 1);
            (id.0 != "none").then(|| {
                let mut p = club("x", 128.0, "8A", 0.8);
                p.id = id.clone();
                Playing::of(p)
            })
        };
        let id = |s: &str| TrackId(s.into());
        let a = turned(&[], &[id("a")], look);
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].feel.sections.len(), 6);
        let both = turned(&a, &[id("a"), id("b"), id("none")], look);
        assert!(Arc::ptr_eq(&a[0], &both[0]));
        assert_eq!(both.len(), 2);
        assert_eq!(asked.get(), 3);
        assert!(turned(&both, &[], look).is_empty());
    }
}
