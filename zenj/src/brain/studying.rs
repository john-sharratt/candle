//! The study of a playlist, or of songs named (`rekordbox::study`), on the
//! real rekordbox: loaded to deck [`DECK`] from the playlist by the browse
//! keys, or from rekordbox's own search (`scenario::search`), their analysis
//! found among rekordbox's files. It holds rekordbox's hands only while it loads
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
use crate::library::matching::normal;
use crate::library::streams::{found, stream_id};
use crate::next::Source;
use crate::rekordbox::analysis::{analyse, file};
use crate::rekordbox::scenario::midi_hands::{ABSENT, NOTHING};
use crate::rekordbox::scenario::search::load_found;
use crate::rekordbox::scenario::target::Target;
use crate::rekordbox::screen::drive::ui::Screen;
use crate::rekordbox::screen::drive::Drive;
use crate::rekordbox::study::{Ground, Streams};

/// The deck a study loads its songs to.
const DECK: u8 = 2;

/// The songs a study is of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Of {
    /// A playlist's, by its name.
    Playlist(String),
    /// These, each by its stream's path, whatever playlist holds it.
    Songs(Vec<Row>),
}

/// The words `song` is searched for by, in turn: its artists and title as
/// given, then its first artist and its title bare of its mix.
fn searches(song: &Row) -> Vec<String> {
    let first = song.artist.split(',').next().unwrap_or("");
    let mut out = vec![
        format!("{} {}", song.artist.replace(',', ""), song.title),
        format!("{} {}", first.trim(), normal(&song.title)),
    ];
    out.dedup();
    out
}

/// What a study was asked for.
pub struct Studied {
    pub source: Source,
    pub of: Of,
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

impl Desk {
    /// `song` loaded from rekordbox's search, by each of its [`searches`]
    /// until one brings it.
    fn find(&self, song: &Row) -> Result<(), String> {
        let id = stream_id(&song.path).ok_or("a song with no stream")?;
        let mut came = Err(ABSENT.to_string());
        for words in searches(song) {
            came = self.worker.run("a study", |h| {
                let mut screen = Drive::new(Screen::new(self.worker.exe.clone()));
                load_found(h, &mut screen, &words, id, DECK)
                    .map(|_| ())
                    .map_err(|f| f.to_string())
            });
            // Other words may bring it; any other fault is no matter of words.
            if !matches!(&came, Err(e) if e.contains(ABSENT) || e.contains(NOTHING)) {
                break;
            }
        }
        came
    }
}

impl Ground for Desk {
    fn rows(&mut self) -> Result<Vec<Row>, String> {
        let (source, playlist) = match &self.what.of {
            Of::Playlist(name) => (self.what.source, name.clone()),
            Of::Songs(songs) => return Ok(songs.clone()),
        };
        self.worker.run("a study", move |h| {
            h.every_row(source, &playlist).map_err(|f| f.to_string())
        })
    }

    fn idle(&mut self) -> bool {
        let snap = self.what.snapshot.load();
        !(1..=DECK).any(|d| snap.deck(d).is_some_and(|d| d.playing))
    }

    fn load(&mut self, n: usize) -> Result<(), String> {
        let playlist = match &self.what.of {
            Of::Playlist(name) => name.clone(),
            Of::Songs(songs) => return self.find(&songs[n]),
        };
        let target = Target {
            source: self.what.source,
            playlist,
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

#[cfg(test)]
mod tests {
    use super::*;

    /// **A song is searched for as named, then by its bare title.**
    #[test]
    fn a_song_is_searched_for_twice() {
        let song = |artist: &str, title: &str| Row {
            title: title.into(),
            artist: artist.into(),
            path: "spotify:track:a".into(),
        };
        assert_eq!(
            searches(&song("Supermode, Axwell", "Tell Me Why - Original Mix")),
            [
                "Supermode Axwell Tell Me Why - Original Mix",
                "Supermode tell me why"
            ]
        );
        assert_eq!(searches(&song("rank 1", "airwave")), ["rank 1 airwave"]);
    }
}
