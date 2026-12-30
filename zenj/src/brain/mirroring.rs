//! A playlist of Spotify's mirrored on another service (`rekordbox::mirror`)
//! on the real rekordbox: the songs as its browser lists them, each with the
//! length and tempo studied of it; the other service searched and added to by
//! the screen (`scenario::search`). It holds rekordbox's hands only for one
//! search or one add at a time, and waits while a deck plays.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use super::effects::Worker;
use super::job::Job;
use crate::ascent::studied;
use crate::deck::listed::Listed;
use crate::library::streams::stream_id;
use crate::library::versions::Cut;
use crate::next::Source;
use crate::rekordbox::mirror::{Ground, Mirror};
use crate::rekordbox::scenario::search::{add_found, look_for, show_found};
use crate::rekordbox::screen::drive::ui::Screen;
use crate::rekordbox::screen::drive::{Drive, Fault};

/// Who the hands are held by.
const WHO: &str = "a mirroring";

/// A mirroring's ground.
pub struct MirrorDesk {
    pub job: Job,
    /// The playlist's name, on Spotify and on the service mirrored on.
    pub playlist: String,
    pub worker: Worker,
    /// The knowledge base's folder, for its `studied.json`.
    pub kb: PathBuf,
    /// The deck the next track added is analysed on.
    pub deck: u8,
    /// Where what each song became is kept.
    pub kept: PathBuf,
}

/// A row as a track; none when its length does not show.
fn cut(l: Listed) -> Option<Cut> {
    (l.length_ms > 0).then_some(Cut {
        title: l.row.title,
        artist: l.row.artist,
        path: l.row.path,
        length_ms: l.length_ms,
        bpm: l.bpm,
    })
}

/// `studied`'s length and tempo of each song, by its Spotify id: the tempo
/// measured, else the one listed.
fn known(studied: Vec<studied::Studied>) -> HashMap<String, (u64, Option<f32>)> {
    let of = |s: studied::Studied| {
        let bpm = s.analysis.as_ref().map(|a| a.bpm).or(s.listed_bpm);
        Some((s.id?, (s.length_ms?, bpm)))
    };
    studied.into_iter().filter_map(of).collect()
}

impl MirrorDesk {
    fn screen(&self) -> Drive<Screen> {
        Drive::new(Screen::new(self.worker.exe.clone()))
    }
}

impl Ground for MirrorDesk {
    fn ours(&mut self) -> Result<Vec<Cut>, String> {
        let known = known(studied::load(&self.kb)?);
        // Read whole now: the inventory's may be a part of it, kept as a load
        // from it found its song among the first pages.
        let (rows, kept) = self.worker.run(WHO, |h| {
            h.rows_known(Source::Spotify, &self.playlist)
                .map_err(|f| f.to_string())
        })?;
        if kept.is_some() {
            self.say(format!(
                "{} is not in the tree on Spotify, so its {} songs are as last read",
                self.playlist,
                rows.len()
            ));
        }
        let mut unknown = Vec::new();
        let mut seen = HashSet::new();
        let mut ours = Vec::new();
        for r in rows.into_iter().filter(|r| seen.insert(r.path.clone())) {
            match stream_id(&r.path).and_then(|id| known.get(id)) {
                Some(&(length_ms, bpm)) => ours.push(Cut {
                    title: r.title,
                    artist: r.artist,
                    path: r.path,
                    length_ms,
                    bpm,
                }),
                None => unknown.push(format!("{} — {}", r.artist, r.title)),
            }
        }
        if !unknown.is_empty() {
            self.say(format!(
                "not mirrored, their lengths not known: {}",
                unknown.join("; ")
            ));
        }
        Ok(ours)
    }

    fn there(&mut self) -> Result<Option<HashSet<String>>, String> {
        // By the screen first, which knows the folders it is in: the keys know
        // the way to a playlist only once its folders have been open.
        let rows = self.worker.run(WHO, |h| {
            let source = self.job.source;
            // A rekordbox just opened reads its services first.
            let mut screen = self.screen();
            screen.dismiss().map_err(|f| f.to_string())?;
            let rows = (screen.open_playlist(source, &self.playlist))
                .and_then(|_| h.every_row(source, &self.playlist));
            match rows {
                // TIDAL may list no playlists while its search and its songs
                // are as ever (BlackWorld, 2026-12-25), and rekordbox 7.3.0
                // holds no tree to enter one from (2026-12-31).
                Err(f @ Fault::NotFound(_)) => Ok(Err(f.to_string())),
                Err(f) => Err(f.to_string()),
                Ok(rows) => Ok(Ok(rows)),
            }
        })?;
        Ok(match rows {
            Ok(rows) => Some(rows.into_iter().map(|r| r.path).collect()),
            Err(f) => {
                self.say(format!(
                    "{} does not show, so songs are matched now and added later: {f}",
                    self.playlist
                ));
                None
            }
        })
    }

    fn search(&mut self, words: &str) -> Result<Vec<Cut>, String> {
        let found = self.worker.run(WHO, |h| {
            self.screen()
                .past_dialogs(|s| look_for(h, s, self.job.source, words))
                .map_err(|f| f.to_string())
        })?;
        let all = found.len();
        let cuts: Vec<Cut> = found.into_iter().filter_map(cut).collect();
        if cuts.len() < all {
            let without = all - cuts.len();
            self.say(format!(
                "{without} of {all} results for \"{words}\" show no length"
            ));
        }
        Ok(cuts)
    }

    fn add(&mut self, words: &str, path: &str) -> Result<(), String> {
        let list = (self.job.source, self.playlist.as_str());
        self.worker.run(WHO, |h| {
            self.screen()
                .past_dialogs(|s| add_found(h, s, list, words, path))
                .map_err(|f| f.to_string())
        })
    }

    fn show(&mut self, words: &str, path: &str) -> Result<(), String> {
        let source = self.job.source;
        self.worker.run(WHO, |h| {
            self.screen()
                .past_dialogs(|s| show_found(h, s, source, words, path))
                .map_err(|f| f.to_string())
        })
    }

    fn analyse(&mut self, path: &str) -> Result<(), String> {
        // In turn, so each has the time of two songs.
        let deck = self.deck;
        self.deck = 3 - deck;
        self.worker
            .run(WHO, |h| h.begin_load(deck, path).map_err(|f| f.to_string()))
    }

    fn idle(&mut self) -> bool {
        self.job.idle()
    }

    fn wait(&mut self, s: u64) -> bool {
        self.job.wait(s)
    }

    fn say(&mut self, line: String) {
        self.job.say(line);
    }

    fn keep(&mut self, mirror: &Mirror) -> Result<(), String> {
        mirror.save(&self.kept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::browser::Row;

    /// **A row is a track with its length, and none without.**
    #[test]
    fn a_row_is_a_track_with_its_length() {
        let row = Row {
            title: "T".into(),
            artist: "A".into(),
            path: "p".into(),
        };
        let listed = |length_ms| Listed {
            row: row.clone(),
            length_ms,
            bpm: Some(138.0),
        };
        assert_eq!(cut(listed(0)), None);
        let c = cut(listed(498_000)).unwrap();
        assert_eq!(
            (c.path.as_str(), c.length_ms, c.bpm),
            ("p", 498_000, Some(138.0))
        );
    }

    /// **A song's length is known by its id, with the tempo listed until one
    /// is measured**; one with no length is not known.
    #[test]
    fn a_length_is_known_by_the_id() {
        let song = |id: &str, length_ms| studied::Studied {
            song: id.into(),
            id: Some(id.into()),
            length_ms,
            listed_bpm: Some(128.0),
            ..studied::Studied::default()
        };
        let k = known(vec![song("a", Some(200_000)), song("b", None)]);
        assert_eq!(k, HashMap::from([("a".into(), (200_000, Some(128.0)))]));
    }
}
