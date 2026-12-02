//! The tracks the decks can name (§4.2): ZenJ's own library first, for what it
//! knows of a track beyond rekordbox — the people who like it, its crate, what
//! Zen has said of it — and rekordbox's whole collection after it
//! ([`crate::rekordbox::collection`]), so whatever a person loads is a track
//! the reader, the lights and the tools can name.

use std::sync::Arc;

use super::players::Song;
use super::state::Tracks;
use crate::library::Library;
use crate::music::{Grid, Profile, TrackId};
use crate::rekordbox::collection::Collection;

/// ZenJ's library, then rekordbox's collection.
#[derive(Debug)]
pub struct Known {
    pub library: Library,
    pub collection: Arc<Collection>,
}

impl Known {
    pub fn new(library: Library, collection: Arc<Collection>) -> Known {
        Known {
            library,
            collection,
        }
    }

    /// The track `id`, from whichever knows it; a library track with its
    /// sound from rekordbox's analysis of it.
    pub fn profile(&self, id: &TrackId) -> Option<Profile> {
        let Some(mut p) = self.library.get(id).cloned() else {
            return self.collection.by_id(id);
        };
        if let Some(read) = p.anlz.as_deref().and_then(|k| self.collection.profile(k)) {
            p.sound = read.sound;
        }
        Some(p)
    }
}

/// What rekordbox names a track streamed from Spotify by, before its id.
const SPOTIFY: &str = "spotify:track:";

impl Tracks for Known {
    /// The track whose audio file is `path`: a Spotify stream's by its id in
    /// ZenJ's library; otherwise by its analysis file, which rekordbox's
    /// library names — ZenJ's library's track holding that analysis, else the
    /// one that is the same song by title and artist (a stream rekordbox
    /// knows by another id), with rekordbox's grid, else rekordbox's own
    /// track.
    fn by_path(&self, path: &str) -> Option<(TrackId, Grid)> {
        if let Some(id) = path.strip_prefix(SPOTIFY) {
            if let Some(t) = self.library.by_spotify(id) {
                return Some(t);
            }
        }
        let key = self.collection.anlz_of(path)?;
        if let Some(t) = self.library.by_anlz(&key) {
            return Some(t);
        }
        // rekordbox's own row of the stream, named by title and artist
        // until the library's analysis pass has recorded its analysis file.
        let theirs = self.collection.profile(&key)?;
        self.library
            .named(&theirs.title, &theirs.artist_line())
            .map(|(id, _)| (id, theirs.grid))
            .or(Some((theirs.id, theirs.grid)))
    }

    /// The library's one track that is `song` by title and artist.
    fn by_song(&self, song: &Song) -> Option<(TrackId, Grid)> {
        self.library.named(&song.title, &song.artist)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::music::track::fixture::club;
    use crate::rekordbox::analysis::file;
    use crate::rekordbox::anlz::build;
    use crate::rekordbox::Content;

    /// **A deck's audio file names its track**: rekordbox's library gives its
    /// analysis file, ZenJ's library names it first and rekordbox's
    /// collection after — a track only rekordbox holds is still a track the
    /// decks can name.
    #[test]
    fn the_library_first_then_rekordbox() {
        let dir = tempfile::tempdir().unwrap();
        let ours = "/PIONEER/USBANLZ/aaa/0001/ANLZ0000.DAT";
        let theirs = "/PIONEER/USBANLZ/bbb/0002/ANLZ0000.DAT";
        for rel in [ours, theirs] {
            let dat = file(&dir.path().join("share"), rel);
            fs::create_dir_all(dat.parent().unwrap()).unwrap();
            fs::write(
                &dat,
                build::file(&[build::grid(&[(1, 12800, 0), (2, 12800, 469)])]),
            )
            .unwrap();
        }
        let mut mine = club("mine", 124.0, "8A", 0.7);
        mine.anlz = Some(ours.into());
        mine.spotify_id = Some("43r2SAjisIVS2gcTwwWD8N".into());
        let collection = Arc::new(Collection::new(dir.path(), dir.path()));
        let row = |id: &str, anlz: &str| Content {
            id: id.into(),
            title: String::new(),
            artist: String::new(),
            bpm: 0.0,
            key: None,
            length_s: 0,
            isrc: None,
            folder_path: format!("C:/music/{id}.mp3"),
            anlz: Some(anlz.into()),
            year: None,
        };
        collection.take_rows(vec![row("1", ours), row("2", theirs)]);
        let known = Known::new(Library::new(vec![mine.clone()]), collection);
        let (id, grid) = known.by_path("C:/music/1.mp3").unwrap();
        assert_eq!(id, mine.id, "the library's own");
        assert_eq!(grid, mine.grid);
        assert_eq!(known.by_path("C:/music/3.mp3"), None);
        assert_eq!(
            known.by_path("spotify:track:43r2SAjisIVS2gcTwwWD8N"),
            Some((mine.id.clone(), mine.grid)),
            "a Spotify stream by its id"
        );
        assert_eq!(known.by_path("spotify:track:unknown"), None);
        let (theirs_id, theirs_grid) = known.by_path("C:\\Music\\2.mp3").unwrap();
        assert!(theirs_id.0.starts_with("rekordbox:"));
        assert_eq!(theirs_grid.bpm, 128.0);
        assert_eq!(known.profile(&theirs_id).unwrap().grid.bpm, 128.0);
        assert_eq!(known.profile(&mine.id).unwrap().title, mine.title);
        assert_eq!(known.profile(&TrackId("nobody".into())), None);
    }
}
