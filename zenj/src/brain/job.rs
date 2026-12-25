//! A long piece of work on rekordbox that a person may stop, and that gives
//! way to whoever plays: a study (`studying`) or a mirroring (`mirroring`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::sleep;
use std::time::Duration;

use arc_swap::ArcSwap;

use crate::deck::Snapshot;
use crate::events::{Events, Kind};
use crate::next::Source;

/// The decks looked at for one that plays.
const DECKS: u8 = 2;

pub struct Job {
    /// The service worked on.
    pub source: Source,
    /// The decks, as the reader sees them.
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    pub events: Arc<Events>,
    /// Set to stop it.
    pub stop: Arc<AtomicBool>,
}

impl Job {
    /// Whether no deck plays.
    pub fn idle(&self) -> bool {
        let snap = self.snapshot.load();
        !(1..=DECKS).any(|d| snap.deck(d).is_some_and(|d| d.playing))
    }

    /// `s` seconds passed; false once it was told to stop.
    pub fn wait(&self, s: u64) -> bool {
        for _ in 0..s {
            if self.stop.load(Ordering::SeqCst) {
                return false;
            }
            sleep(Duration::from_secs(1));
        }
        !self.stop.load(Ordering::SeqCst)
    }

    pub fn say(&self, line: String) {
        self.events.push(Kind::Rekordbox, line);
    }
}
