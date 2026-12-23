//! The study of a playlist (`rekordbox::study`) on the real rekordbox: its
//! songs loaded to deck [`DECK`] by the browse keys, their analysis found
//! among rekordbox's files. It holds rekordbox's hands only while it loads
//! and waits while a deck plays, so a person may use the decks beside it.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::sleep;
use std::time::Duration;

use arc_swap::ArcSwap;

use super::effects::Worker;
use crate::deck::browser::Row;
use crate::deck::Snapshot;
use crate::events::{Events, Kind};
use crate::library::streams::found;
use crate::next::Source;
use crate::rekordbox::analysis::{analyse, file};
use crate::rekordbox::scenario::target::Target;
use crate::rekordbox::study::{Ground, Streams};

/// The deck a study loads its songs to.
const DECK: u8 = 2;

/// What a study was asked for.
pub struct Studied {
    pub source: Source,
    pub playlist: String,
    /// The decks, as the reader sees them.
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    pub events: Arc<Events>,
    /// Set to stop it.
    pub stop: Arc<AtomicBool>,
}

/// A study's ground: the browse keys, rekordbox's `share` folder, and the
/// file its streams are kept in.
pub struct Desk {
    pub what: Studied,
    pub worker: Worker,
    pub share: PathBuf,
    pub streams: PathBuf,
    /// Each analysed stream's file, as last looked for.
    pub files: HashMap<String, String>,
}

impl Ground for Desk {
    fn rows(&mut self) -> Result<Vec<Row>, String> {
        let (source, playlist) = (self.what.source, self.what.playlist.clone());
        self.worker.run("a study", move |h| {
            h.every_row(source, &playlist).map_err(|f| f.to_string())
        })
    }

    fn idle(&mut self) -> bool {
        let snap = self.what.snapshot.load();
        !(1..=DECK).any(|d| snap.deck(d).is_some_and(|d| d.playing))
    }

    fn load(&mut self, n: usize) -> Result<(), String> {
        let target = Target {
            source: self.what.source,
            playlist: self.what.playlist.clone(),
            song: format!("#{n}"),
        };
        self.worker.run("a study", move |h| {
            h.load_target(&target, DECK)
                .map(|_| ())
                .map_err(|f| f.to_string())
        })
    }

    fn analysed(&mut self) -> HashSet<String> {
        self.files = found(&self.share).into_iter().collect();
        self.files.keys().cloned().collect()
    }

    fn whole(&mut self, id: &str) -> bool {
        self.files
            .get(id)
            .and_then(|dat| analyse(&file(&self.share, dat)).ok())
            .is_some_and(|a| !a.phrases.is_empty() && !a.sound.beats.is_empty())
    }

    fn wait(&mut self, s: u64) -> bool {
        for _ in 0..s {
            if self.what.stop.load(Ordering::SeqCst) {
                return false;
            }
            sleep(Duration::from_secs(1));
        }
        !self.what.stop.load(Ordering::SeqCst)
    }

    fn say(&mut self, line: String) {
        self.what.events.push(Kind::Rekordbox, line);
    }

    fn keep(&mut self, streams: &Streams) -> Result<(), String> {
        streams.save(&self.streams)
    }
}
