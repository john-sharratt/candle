//! rekordbox's own collection, as the decks name it (§4.2): any track loaded
//! on a deck, whether or not ZenJ's library holds it, resolved from the two
//! things rekordbox keeps for it — its analysis files under `share`, for the
//! grid, the phrases and the cues, and its row in `master.db`, for the title,
//! the artist and the key.
//!
//! A track is read once and kept. The library's rows are read on a thread of
//! their own (decrypting `master.db` takes seconds) and read again every
//! [`REREAD`], so a track added to rekordbox tonight is named by its title
//! within minutes; until its row is read it is named by its file. A Spotify
//! stream's row keeps its title and artist sealed, so it is named by the song
//! rekordbox's player shows ([`Collection::shown`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use super::analysis::{analyse, file, Analysis};
use super::masterdb::{contents, decrypt_to, Content};
use crate::deck::anlz_key;
use crate::deck::players::Song;
use crate::library::energy::estimate;
use crate::music::{Camelot, Profile, TrackId};

/// How often rekordbox's library rows are read again.
pub const REREAD: Duration = Duration::from_secs(5 * 60);
/// How long a track whose analysis could not be read waits to be tried again:
/// rekordbox may be analysing it now.
pub const RETRY: Duration = Duration::from_secs(20);

/// The id a track of rekordbox's collection goes by: its row's, else its
/// analysis file's.
pub fn track_id(key: &str, row: Option<&Content>) -> TrackId {
    match row {
        Some(r) => TrackId(format!("rekordbox:{}", r.id)),
        None => TrackId(format!("rekordbox:{key}")),
    }
}

/// An audio file's path as rekordbox's library and its memory both name it:
/// forward slashes, lower case.
pub fn path_key(path: &str) -> String {
    path.trim().replace('\\', "/").to_lowercase()
}

/// The name of the audio file at `path`, without its folder or extension.
fn file_name(path: &str) -> String {
    let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    match name.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem.to_string(),
        _ => name.to_string(),
    }
}

/// The profile of the track analysed in `analysis` under `key`, named by its
/// library `row` when there is one.
pub fn profile_of(key: &str, analysis: Analysis, row: Option<&Content>) -> Profile {
    let title = row
        .map(|r| r.title.clone())
        .filter(|t| !t.is_empty())
        .or_else(|| analysis.path.as_deref().map(file_name))
        .unwrap_or_else(|| key.to_string());
    let artists = row
        .map(|r| r.artist.clone())
        .filter(|a| !a.is_empty())
        .into_iter()
        .collect();
    let duration_ms = row
        .map(|r| u64::from(r.length_s) * 1000)
        .filter(|ms| *ms > 0)
        .unwrap_or(u64::from(analysis.last_beat_ms));
    Profile {
        id: track_id(key, row),
        title,
        artists,
        isrc: row.and_then(|r| r.isrc.clone()),
        tidal_id: row.and_then(Content::tidal_id),
        spotify_id: None,
        duration_ms,
        key: row.and_then(|r| r.key.as_deref()).and_then(Camelot::parse),
        energy: estimate(analysis.grid.bpm, analysis.mood, &analysis.phrases),
        grid: analysis.grid,
        phrases: analysis.phrases,
        cues: analysis.cues,
        year: row.and_then(|r| r.year),
        tags: Vec::new(),
        liked: Vec::new(),
        crate_name: None,
        anlz: Some(key.to_string()),
        sound: analysis.sound,
    }
}

/// What is kept of one analysis file.
#[derive(Debug, Clone)]
enum Kept {
    Read(Box<Profile>),
    /// It could not be read, at this instant.
    Failed(Instant),
}

#[derive(Debug, Default)]
struct State {
    /// rekordbox's rows, by their analysis file's key ([`anlz_key`]).
    rows: HashMap<String, Content>,
    /// Each row's analysis file's key, by its audio file's path
    /// ([`path_key`]).
    by_path: HashMap<String, String>,
    kept: HashMap<String, Kept>,
    by_id: HashMap<TrackId, String>,
}

/// rekordbox's collection, read as the decks ask for it.
#[derive(Debug)]
pub struct Collection {
    share: PathBuf,
    master: PathBuf,
    /// Where `master.db` is decrypted to, in ZenJ's own folder.
    copy: PathBuf,
    state: Mutex<State>,
}

impl Collection {
    /// rekordbox's collection in its folder `dir`, its library decrypted into
    /// ZenJ's folder `state`.
    pub fn new(dir: &Path, state: &Path) -> Collection {
        Collection {
            share: dir.join("share"),
            master: dir.join("master.db"),
            copy: state.join("rekordbox-master.db"),
            state: Mutex::new(State::default()),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Take rekordbox's library rows in; every track read before its row was
    /// is read again, now under its row's id and name. One its row does not
    /// name either is kept as it is.
    pub fn take_rows(&self, rows: Vec<Content>) {
        let mut s = self.state();
        s.rows = rows
            .into_iter()
            .filter_map(|c| Some((anlz_key(c.anlz.as_deref()?)?, c)))
            .collect();
        s.by_path = s
            .rows
            .iter()
            .map(|(key, c)| (path_key(&c.folder_path), key.clone()))
            .collect();
        let unnamed: Vec<String> = s
            .kept
            .iter()
            .filter(|(k, v)| match (v, s.rows.get(*k)) {
                (Kept::Read(p), Some(row)) => {
                    p.artists.is_empty()
                        && (p.id != track_id(k, Some(row)) || !row.artist.is_empty())
                }
                _ => false,
            })
            .map(|(k, _)| k.clone())
            .collect();
        for k in unnamed {
            s.kept.remove(&k);
        }
    }

    /// Read rekordbox's library rows: `master.db` decrypted into ZenJ's folder
    /// and read. How many rows there are.
    pub fn read_rows(&self) -> Result<usize, String> {
        decrypt_to(&self.master, &self.copy)?;
        let rows = contents(&self.copy)?;
        let n = rows.len();
        self.take_rows(rows);
        Ok(n)
    }

    /// Read the library's rows now and every [`REREAD`], on a thread of its
    /// own.
    pub fn keep_reading(self: &Arc<Self>) {
        let me = Arc::downgrade(self);
        let spawned = thread::Builder::new()
            .name("zenj-collection".into())
            .spawn(move || loop {
                let Some(c) = me.upgrade() else { return };
                match c.read_rows() {
                    Ok(n) => tracing::info!(rows = n, "rekordbox's library read"),
                    Err(e) => tracing::warn!("rekordbox's library could not be read: {e}"),
                }
                drop(c);
                thread::sleep(REREAD);
            });
        if let Err(e) = spawned {
            tracing::warn!("rekordbox's library is not read: {e}");
        }
    }

    /// The track whose analysis file is `key`, read on first asking; `None`
    /// while its analysis cannot be read.
    pub fn profile(&self, key: &str) -> Option<Profile> {
        {
            let s = self.state();
            match s.kept.get(key) {
                Some(Kept::Read(p)) => return Some((**p).clone()),
                Some(Kept::Failed(at)) if at.elapsed() < RETRY => return None,
                _ => {}
            }
        }
        let read = analyse(&file(&self.share, key));
        let mut s = self.state();
        match read {
            Ok(a) => {
                let p = profile_of(key, a, s.rows.get(key));
                s.by_id.insert(p.id.clone(), key.to_string());
                s.kept
                    .insert(key.to_string(), Kept::Read(Box::new(p.clone())));
                Some(p)
            }
            Err(e) => {
                tracing::debug!("rekordbox's analysis of {key} could not be read: {e}");
                s.kept.insert(key.to_string(), Kept::Failed(Instant::now()));
                None
            }
        }
    }

    /// The track whose analysis file is `key`, a deck's player showing it as
    /// `song`: named by that when its row gives no artist, and kept so.
    pub fn shown(&self, key: &str, song: Option<&Song>) -> Option<Profile> {
        let mut p = self.profile(key)?;
        let Some(song) = song.filter(|s| p.artists.is_empty() && !s.title.is_empty()) else {
            return Some(p);
        };
        p.title = song.title.clone();
        if !song.artist.is_empty() {
            p.artists = vec![song.artist.clone()];
        }
        self.state()
            .kept
            .insert(key.to_string(), Kept::Read(Box::new(p.clone())));
        Some(p)
    }

    /// The analysis file's key of the track whose audio file is `path`, once
    /// rekordbox's library rows are read.
    pub fn anlz_of(&self, path: &str) -> Option<String> {
        self.state().by_path.get(&path_key(path)).cloned()
    }

    /// The track read before under `id`.
    pub fn by_id(&self, id: &TrackId) -> Option<Profile> {
        let s = self.state();
        match s.kept.get(s.by_id.get(id)?)? {
            Kept::Read(p) => Some((**p).clone()),
            Kept::Failed(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::rekordbox::anlz::build;

    const REL: &str = "/PIONEER/USBANLZ/a1b/2c3d/ANLZ0000.DAT";

    fn row(anlz: &str) -> Content {
        Content {
            id: "77".into(),
            title: "One More Time".into(),
            artist: "Daft Punk".into(),
            bpm: 122.0,
            key: Some("Fm".into()),
            length_s: 320,
            isrc: Some("GBDUW0000059".into()),
            folder_path: "C:/music/one more time.mp3".into(),
            anlz: Some(anlz.into()),
            year: Some(2000),
        }
    }

    /// A share folder holding one track's analysis: a grid at 120 BPM from
    /// 500 ms, its audio file named.
    fn share() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let dat = file(&dir.path().join("share"), REL);
        fs::create_dir_all(dat.parent().unwrap()).unwrap();
        fs::write(
            &dat,
            build::file(&[
                build::path("C:/music/Some Artist - A Song.flac"),
                build::grid(&[(1, 12000, 500), (2, 12000, 1000), (3, 12000, 1500)]),
            ]),
        )
        .unwrap();
        dir
    }

    /// **A track no library holds is read from its analysis**, named by its
    /// file until rekordbox's row names it — then by its title, artist and
    /// key, under its row's id.
    #[test]
    fn a_decks_track_is_read_from_rekordbox() {
        let dir = share();
        let c = Collection::new(dir.path(), dir.path());
        let key = anlz_key(REL).unwrap();
        let p = c.profile(&key).unwrap();
        assert_eq!(p.title, "Some Artist - A Song");
        assert!(p.artists.is_empty());
        assert_eq!(p.grid.bpm, 120.0);
        assert_eq!(p.grid.first_beat_ms, 500.0);
        assert_eq!(p.duration_ms, 1500);
        assert_eq!(p.id, TrackId(format!("rekordbox:{key}")));
        assert_eq!(c.by_id(&p.id), Some(p.clone()));

        c.take_rows(vec![row(REL)]);
        assert_eq!(
            c.anlz_of("C:\\Music\\One More Time.mp3").as_deref(),
            Some(key.as_str()),
            "found by its audio file, whichever way its path is written"
        );
        assert_eq!(c.anlz_of("C:/music/another.mp3"), None);
        let named = c.profile(&key).unwrap();
        assert_eq!(named.title, "One More Time");
        assert_eq!(named.artists, ["Daft Punk"]);
        assert_eq!(named.key.map(|k| k.to_string()).as_deref(), Some("4A"));
        assert_eq!(named.duration_ms, 320_000);
        assert_eq!(named.id, TrackId("rekordbox:77".into()));
        assert_eq!(named.year, Some(2000));
    }

    /// **A stream its row does not name is named by the song its deck
    /// shows**, and stays so when the library is read again.
    #[test]
    fn a_stream_is_named_by_what_its_deck_shows() {
        let dir = share();
        let c = Collection::new(dir.path(), dir.path());
        let key = anlz_key(REL).unwrap();
        let sealed = Content {
            title: String::new(),
            artist: String::new(),
            ..row(REL)
        };
        c.take_rows(vec![sealed.clone()]);
        assert!(c.shown(&key, None).unwrap().artists.is_empty());
        let song = Song {
            title: "Another Chance".into(),
            artist: "Roger Sanchez".into(),
            album: "First Contact".into(),
            artwork: String::new(),
        };
        let p = c.shown(&key, Some(&song)).unwrap();
        assert_eq!(p.title, "Another Chance");
        assert_eq!(p.artists, ["Roger Sanchez"]);
        c.take_rows(vec![sealed]);
        assert_eq!(c.by_id(&TrackId("rekordbox:77".into())), Some(p));
    }

    /// **A row's own name stands** over what the deck shows.
    #[test]
    fn a_named_row_keeps_its_name() {
        let dir = share();
        let c = Collection::new(dir.path(), dir.path());
        c.take_rows(vec![row(REL)]);
        let song = Song {
            title: "Another".into(),
            artist: "Someone".into(),
            album: String::new(),
            artwork: String::new(),
        };
        let p = c.shown(&anlz_key(REL).unwrap(), Some(&song)).unwrap();
        assert_eq!(p.title, "One More Time");
        assert_eq!(p.artists, ["Daft Punk"]);
    }

    /// **An analysis that cannot be read is not asked again at once**: a
    /// missing file is `None`, and stays so for the retry's wait.
    #[test]
    fn an_unreadable_analysis_waits_to_be_tried_again() {
        let dir = tempfile::tempdir().unwrap();
        let c = Collection::new(dir.path(), dir.path());
        let key = anlz_key("/PIONEER/USBANLZ/fff/0000/ANLZ0000.DAT").unwrap();
        assert_eq!(c.profile(&key), None);
        assert!(matches!(c.state().kept.get(&key), Some(Kept::Failed(_))));
        assert_eq!(c.profile(&key), None);
    }

    #[test]
    fn a_file_is_named_by_its_stem() {
        assert_eq!(file_name("C:\\music\\A - B.mp3"), "A - B");
        assert_eq!(file_name("/x/y/track"), "track");
        assert_eq!(file_name(".hidden"), ".hidden");
    }
}
