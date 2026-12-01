//! The tracks the decks can name (§4.2): ZenJ's own library first, for what it
//! knows of a track beyond rekordbox — the people who like it, its crate, what
//! Zen has said of it — and rekordbox's whole collection after it
//! ([`crate::rekordbox::collection`]), so whatever a person loads is a track
//! the reader, the lights and the tools can name.

use std::sync::Arc;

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

    /// The track `id`, from whichever knows it.
    pub fn profile(&self, id: &TrackId) -> Option<Profile> {
        self.library
            .get(id)
            .cloned()
            .or_else(|| self.collection.by_id(id))
    }
}

impl Tracks for Known {
    fn by_anlz(&self, key: &str) -> Option<(TrackId, Grid)> {
        self.library
            .by_anlz(key)
            .or_else(|| self.collection.profile(key).map(|p| (p.id, p.grid)))
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::deck::anlz_key;
    use crate::music::track::fixture::club;
    use crate::rekordbox::analysis::file;
    use crate::rekordbox::anlz::build;

    /// **The library names a track first, rekordbox's collection after**: a
    /// track only rekordbox holds is still a track the decks can name.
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
        let known = Known::new(
            Library::new(vec![mine.clone()]),
            Arc::new(Collection::new(dir.path(), dir.path())),
        );
        let (id, grid) = known.by_anlz(&anlz_key(ours).unwrap()).unwrap();
        assert_eq!(id, mine.id, "the library's own");
        assert_eq!(grid, mine.grid);
        let (theirs_id, theirs_grid) = known.by_anlz(&anlz_key(theirs).unwrap()).unwrap();
        assert!(theirs_id.0.starts_with("rekordbox:"));
        assert_eq!(theirs_grid.bpm, 128.0);
        assert_eq!(known.profile(&theirs_id).unwrap().grid.bpm, 128.0);
        assert_eq!(known.profile(&mine.id).unwrap().title, mine.title);
        assert_eq!(known.profile(&TrackId("nobody".into())), None);
    }
}
