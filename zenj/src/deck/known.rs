//! The tracks the decks can name (§4.2): ZenJ's own library first, for what it
//! knows of a track beyond rekordbox — the people who like it, its crate, what
//! Zen has said of it — and rekordbox's whole collection after it
//! ([`crate::rekordbox::collection`]), so whatever a person loads is a track
//! the reader, the lights and the tools can name.

use std::sync::Arc;

use arc_swap::ArcSwap;

use super::players::Song;
use super::state::Tracks;
use crate::library::matching::LENGTH_SLACK_MS;
use crate::library::streams::stream_id;
use crate::library::Library;
use crate::music::{Grid, Profile, TrackId};
use crate::rekordbox::collection::Collection;

/// ZenJ's library, then rekordbox's collection.
#[derive(Debug)]
pub struct Known {
    /// As the service the decks play from has its songs.
    pub library: ArcSwap<Library>,
    pub collection: Arc<Collection>,
}

impl Known {
    pub fn new(library: Library, collection: Arc<Collection>) -> Known {
        Known {
            library: ArcSwap::from_pointee(library),
            collection,
        }
    }

    /// The track `id`, from whichever knows it; a library track with its
    /// sound from rekordbox's analysis of it.
    pub fn profile(&self, id: &TrackId) -> Option<Profile> {
        let Some(mut p) = self.library.load().get(id).cloned() else {
            return self.collection.by_id(id);
        };
        if let Some(read) = p.anlz.as_deref().and_then(|k| self.collection.profile(k)) {
            p.sound = read.sound;
        }
        Some(p)
    }

    /// The library's track that is the recording `theirs`: the same song by
    /// title and artist, and as long — an extended mix is not the radio edit
    /// it shares its title with.
    fn same_recording(&self, theirs: &Profile) -> Option<TrackId> {
        let library = self.library.load();
        let (id, _) = library.named(&theirs.title, &theirs.artist_line())?;
        let ours = library.get(&id)?;
        (ours.duration_ms.abs_diff(theirs.duration_ms) <= LENGTH_SLACK_MS).then_some(id)
    }
}

impl Tracks for Known {
    /// The track whose audio file is `path`: a stream's by its id in
    /// ZenJ's library; otherwise by its analysis file, which rekordbox's
    /// library names — ZenJ's library's track holding that analysis, else the
    /// one that is the same recording (a stream rekordbox knows by another
    /// id), with rekordbox's grid, else rekordbox's own track. One rekordbox
    /// holds no analysis of is the library's one track that is `song` by title
    /// and artist.
    fn loaded(&self, path: &str, song: Option<&Song>) -> Option<(TrackId, Grid)> {
        if let Some(id) = stream_id(path) {
            if let Some(t) = self.library.load().by_spotify(id) {
                return Some(t);
            }
        }
        let key = self.collection.anlz_of(path);
        if let Some(t) = key.as_deref().and_then(|k| self.library.load().by_anlz(k)) {
            return Some(t);
        }
        // rekordbox's own row of the stream, named by title and artist
        // until the library's analysis pass has recorded its analysis file.
        if let Some(theirs) = key.and_then(|k| self.collection.shown(&k, song)) {
            let id = self.same_recording(&theirs).unwrap_or(theirs.id);
            return Some((id, theirs.grid));
        }
        let song = song?;
        self.library.load().named(&song.title, &song.artist)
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
        let (id, grid) = known.loaded("C:/music/1.mp3", None).unwrap();
        assert_eq!(id, mine.id, "the library's own");
        assert_eq!(grid, mine.grid);
        assert_eq!(known.loaded("C:/music/3.mp3", None), None);
        assert_eq!(
            known.loaded("spotify:track:43r2SAjisIVS2gcTwwWD8N", None),
            Some((mine.id.clone(), mine.grid)),
            "a Spotify stream by its id"
        );
        assert_eq!(known.loaded("spotify:track:unknown", None), None);
        let (theirs_id, theirs_grid) = known.loaded("C:\\Music\\2.mp3", None).unwrap();
        assert!(theirs_id.0.starts_with("rekordbox:"));
        assert_eq!(theirs_grid.bpm, 128.0);
        assert_eq!(known.profile(&theirs_id).unwrap().grid.bpm, 128.0);
        assert_eq!(known.profile(&mine.id).unwrap().title, mine.title);
        assert_eq!(known.profile(&TrackId("nobody".into())), None);
    }

    /// **A stream is the library's track of its title only when it is as
    /// long**: the extended mix is rekordbox's own track, under the name its
    /// deck shows; the same recording under another id is the library's.
    #[test]
    fn an_extended_mix_is_not_the_radio_edit() {
        let dir = tempfile::tempdir().unwrap();
        let rel = "/PIONEER/USBANLZ/ccc/0003/ANLZ0000.DAT";
        let dat = file(&dir.path().join("share"), rel);
        fs::create_dir_all(dat.parent().unwrap()).unwrap();
        fs::write(
            &dat,
            build::file(&[build::grid(&[(1, 12800, 0), (2, 12800, 469)])]),
        )
        .unwrap();
        let path = "spotify:track:extended";
        let song = Song {
            title: "Another Chance".into(),
            artist: "Roger Sanchez".into(),
            album: String::new(),
            artwork: String::new(),
        };
        let held_as = |duration_ms: u64| {
            let mut ours = club("radio", 128.0, "6A", 0.7);
            ours.title = song.title.clone();
            ours.artists = vec![song.artist.clone()];
            ours.duration_ms = duration_ms;
            let collection = Arc::new(Collection::new(dir.path(), dir.path()));
            collection.take_rows(vec![Content {
                id: "9".into(),
                title: String::new(),
                artist: String::new(),
                bpm: 128.0,
                key: None,
                length_s: 452,
                isrc: None,
                folder_path: path.into(),
                anlz: Some(rel.into()),
                year: None,
            }]);
            let known = Known::new(Library::new(vec![ours]), collection);
            let (id, _) = known.loaded(path, Some(&song)).unwrap();
            let p = known.profile(&id).unwrap();
            (id.0, p.title.clone(), p.artist_line())
        };
        let named = |id: &str| {
            (
                id.to_string(),
                "Another Chance".to_string(),
                "Roger Sanchez".to_string(),
            )
        };
        assert_eq!(held_as(235_000), named("rekordbox:9"));
        assert_eq!(
            held_as(451_200),
            named(&club("radio", 128.0, "6A", 0.7).id.0)
        );
    }
}
