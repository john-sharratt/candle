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
}

impl Playing {
    pub fn of(p: Profile) -> Playing {
        Playing {
            feel: Feel::of(&p),
            track: p.id,
            sound: p.sound,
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
/// a new one from its `profile`, one with none left out.
pub fn turned(
    held: &[Arc<Playing>],
    now: &[TrackId],
    profile: impl Fn(&TrackId) -> Option<Profile>,
) -> Vec<Arc<Playing>> {
    now.iter()
        .filter_map(|track| {
            if let Some(h) = held.iter().find(|h| h.track == *track) {
                return Some(h.clone());
            }
            profile(track).map(|p| Arc::new(Playing::of(p)))
        })
        .collect()
}

/// `playing` kept the decks' tracks until `stop`.
pub fn follow(
    snapshot: impl Fn() -> Arc<Snapshot>,
    known: &Known,
    playing: &ArcSwap<Vec<Arc<Playing>>>,
    stop: &AtomicBool,
) {
    let mut last = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        let now = on_decks(&snapshot());
        // A track nobody knows is asked after once, not at every look.
        if now != last {
            let profile = |id: &TrackId| known.profile(id);
            playing.store(Arc::new(turned(&playing.load(), &now, profile)));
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
                p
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
