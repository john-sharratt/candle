//! The library ZenJ plays from: every matched track's profile, kept as one
//! JSON file in its data folder (`library.json`) and read whole at start. It
//! is built ahead of the night (`library::sync`) and never computed live.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::matching::{normal, same_song};
use crate::deck::anlz_key;
use crate::music::{Grid, Profile, TrackId};

/// A track that could not be matched, kept so it is listed, not lost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Unmatched {
    pub title: String,
    pub artist: String,
    pub why: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Library {
    pub tracks: Vec<Profile>,
    #[serde(default)]
    pub unmatched: Vec<Unmatched>,
    /// Each crate's TIDAL playlist id, by crate name.
    #[serde(default)]
    pub playlists: HashMap<String, String>,
    /// The library track each Spotify id rekordbox streams by is, where it
    /// is not the track's own: rekordbox and Spotify's Web API can give one
    /// recording different ids (`library::streams`).
    #[serde(default)]
    pub aliases: HashMap<String, TrackId>,
    #[serde(skip)]
    by_id: HashMap<TrackId, usize>,
    #[serde(skip)]
    by_anlz: HashMap<String, usize>,
    #[serde(skip)]
    by_spotify: HashMap<String, usize>,
}

impl Library {
    pub fn new(tracks: Vec<Profile>) -> Library {
        let mut l = Library {
            tracks,
            ..Library::default()
        };
        l.index();
        l
    }

    /// The indexes made again, after `tracks` was changed in place.
    pub fn reindex(&mut self) {
        self.index();
    }

    fn index(&mut self) {
        self.by_id = self
            .tracks
            .iter()
            .enumerate()
            .map(|(i, t)| (t.id.clone(), i))
            .collect();
        self.by_anlz = self
            .tracks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| Some((anlz_key(t.anlz.as_deref()?)?, i)))
            .collect();
        self.by_spotify = self
            .tracks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| Some((t.spotify_id.clone()?, i)))
            .collect();
    }

    pub fn load(path: &Path) -> Result<Library, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut l: Library =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        l.index();
        Ok(l)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let tmp = path.with_extension("tmp");
        let text = serde_json::to_string_pretty(self).expect("a library serializes");
        fs::write(&tmp, text).map_err(|e| format!("{}: {e}", tmp.display()))?;
        fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn get(&self, id: &TrackId) -> Option<&Profile> {
        self.by_id.get(id).map(|&i| &self.tracks[i])
    }

    pub fn get_mut(&mut self, id: &TrackId) -> Option<&mut Profile> {
        let i = *self.by_id.get(id)?;
        Some(&mut self.tracks[i])
    }

    /// Add or replace `t`.
    pub fn put(&mut self, t: Profile) {
        match self.by_id.get(&t.id) {
            Some(&i) => self.tracks[i] = t,
            None => self.tracks.push(t),
        }
        self.index();
    }

    /// The tracks whose artist and title hold every word of `query`, best
    /// first: those whose title is the query's rest.
    pub fn search(&self, query: &str) -> Vec<&Profile> {
        let words: Vec<String> = normal(query)
            .split(' ')
            .filter(|w| !w.is_empty())
            .map(String::from)
            .collect();
        if words.is_empty() {
            return Vec::new();
        }
        let mut hits: Vec<(&Profile, usize)> = self
            .tracks
            .iter()
            .filter_map(|t| {
                let hay = normal(&format!("{} {}", t.artist_line(), t.title));
                let hay_words: Vec<&str> = hay.split(' ').collect();
                words
                    .iter()
                    .all(|w| hay_words.contains(&w.as_str()))
                    .then(|| (t, hay_words.len() - words.len()))
            })
            .collect();
        hits.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.id.cmp(&b.0.id)));
        hits.into_iter().map(|(t, _)| t).collect()
    }

    /// Up to `most` songs ready to mix that `query` may mean as it is typed:
    /// every word of it begins a word of the artist or the title, those with
    /// the least else first, a song listed twice once. A track's own id is
    /// that track.
    pub fn suggest(&self, query: &str, most: usize) -> Vec<&Profile> {
        if let Some(t) = self.get(&TrackId(query.trim().to_string())) {
            return Vec::from_iter(t.anlz.is_some().then_some(t));
        }
        let query = normal(query);
        let words: Vec<&str> = query.split_whitespace().collect();
        if words.is_empty() {
            return Vec::new();
        }
        let mut hits: Vec<(usize, String, &Profile)> = self
            .tracks
            .iter()
            .filter(|t| t.anlz.is_some())
            .filter_map(|t| {
                let song = format!("{} {}", normal(&t.artist_line()), normal(&t.title));
                let begun = |w: &&str| song.split_whitespace().any(|s| s.starts_with(*w));
                let fits = words.iter().all(begun);
                fits.then_some((song.len(), song, t))
            })
            .collect();
        hits.sort_by(|a, b| (a.0, &a.1, &a.2.id).cmp(&(b.0, &b.1, &b.2.id)));
        hits.dedup_by(|b, a| a.1 == b.1);
        hits.into_iter().take(most).map(|(_, _, t)| t).collect()
    }

    /// The track `query` names: an id, an ISRC, a TIDAL or Spotify id, or
    /// words of its artist and title — of those that fit, one ready to mix
    /// before one that is not.
    pub fn find(&self, query: &str) -> Option<&Profile> {
        let q = query.trim();
        let known = |t: &&Profile| {
            let ids = [&t.isrc, &t.tidal_id, &t.spotify_id];
            ids.into_iter().any(|id| id.as_deref() == Some(q))
        };
        self.get(&TrackId(q.to_string()))
            .or_else(|| self.tracks.iter().find(known))
            .or_else(|| {
                let hits = self.search(q);
                let ready = hits.iter().find(|t| t.anlz.is_some());
                ready.or(hits.first()).copied()
            })
    }

    /// The tracks ready to mix: analysed, so their grid and phrases are
    /// rekordbox's.
    pub fn playable(&self) -> Vec<Profile> {
        self.tracks
            .iter()
            .filter(|t| t.anlz.is_some())
            .cloned()
            .collect()
    }

    /// The track whose analysis file is `key` ([`anlz_key`]), and its grid.
    pub fn by_anlz(&self, key: &str) -> Option<(TrackId, Grid)> {
        let t = &self.tracks[*self.by_anlz.get(key)?];
        Some((t.id.clone(), t.grid))
    }

    /// The one track that is the song `title` by the artists named in
    /// `artist` (`matching::same_song`), and its grid; none when no track,
    /// or more than one, is.
    pub fn named(&self, title: &str, artist: &str) -> Option<(TrackId, Grid)> {
        let mut hits = self
            .tracks
            .iter()
            .filter(|t| same_song(title, artist, &t.title, &t.artists));
        let t = hits.next()?;
        hits.next().is_none().then(|| (t.id.clone(), t.grid))
    }

    /// The track whose Spotify id is `id` — its own, or an alias rekordbox
    /// streams it by — and its grid.
    pub fn by_spotify(&self, id: &str) -> Option<(TrackId, Grid)> {
        let t = match self.by_spotify.get(id) {
            Some(&i) => &self.tracks[i],
            None => self.get(self.aliases.get(id)?)?,
        };
        Some((t.id.clone(), t.grid))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;

    fn lib() -> Library {
        let mut a = club("a", 128.0, "8A", 0.6);
        a.title = "Dancing Queen".into();
        a.artists = vec!["ABBA".into()];
        a.anlz = Some("/PIONEER/USBANLZ/x/ANLZ0000.DAT".into());
        let mut b = club("b", 128.0, "8A", 0.6);
        b.title = "Dancing Queen (Live)".into();
        b.artists = vec!["ABBA".into()];
        let mut c = club("c", 128.0, "8A", 0.6);
        c.title = "Waterloo".into();
        c.artists = vec!["ABBA".into()];
        c.spotify_id = Some("43r2SAjisIVS2gcTwwWD8N".into());
        Library::new(vec![a, b, c])
    }

    /// **A song is suggested from the first letters typed**, once however
    /// often it is listed, and only when it is ready to mix.
    #[test]
    fn a_song_is_suggested_as_it_is_typed() {
        let mut l = lib();
        let ids = |l: &Library, q: &str| -> Vec<String> {
            let hits = l.suggest(q, 5);
            hits.iter().map(|t| t.id.0.clone()).collect()
        };
        assert_eq!(ids(&l, "dan que"), ["a"]);
        assert_eq!(ids(&l, "queen ab"), ["a"]);
        assert!(ids(&l, "waterloo").is_empty(), "not analysed");
        assert!(ids(&l, " ").is_empty());
        for t in &mut l.tracks {
            t.anlz = Some("/x".into());
        }
        assert_eq!(ids(&l, "abba"), ["c", "a"], "the live one is the song");
        assert_eq!(ids(&l, "b"), ["b"], "its own id");
        assert_eq!(l.suggest("abba", 1).len(), 1);
    }

    #[test]
    fn a_library_finds_tracks_by_id_words_and_analysis() {
        let l = lib();
        assert_eq!(l.get(&TrackId("c".into())).unwrap().title, "Waterloo");
        let hits: Vec<&str> = l
            .search("abba dancing queen")
            .iter()
            .map(|t| t.id.as_str())
            .collect();
        assert_eq!(hits, ["a", "b"]);
        assert!(l.search("queen waterloo").is_empty());
        let (id, grid) = l.by_anlz("pioneer/usbanlz/x/anlz0000.dat").unwrap();
        assert_eq!((id.as_str(), grid.bpm), ("a", 128.0));
        assert_eq!(l.playable().len(), 1);
        let (id, _) = l.by_spotify("43r2SAjisIVS2gcTwwWD8N").unwrap();
        assert_eq!(id.as_str(), "c");
        assert_eq!(l.by_spotify("nobody"), None);
        let mut l = l;
        l.aliases.insert("05y9EY".into(), TrackId("a".into()));
        assert_eq!(l.by_spotify("05y9EY").map(|(id, _)| id.0), Some("a".into()));
        assert_eq!(
            l.named("Waterloo", "ABBA").map(|(id, _)| id.0),
            Some("c".into())
        );
        assert_eq!(
            l.named("Dancing Queen", "ABBA"),
            None,
            "two versions: not one"
        );
        assert_eq!(l.named("Waterloo", "Someone"), None);
    }

    /// **A song asked for by its words is the one ready to mix**, though
    /// another entry of it fits as well; by an id it is that very one.
    #[test]
    fn a_song_asked_for_is_one_ready_to_mix() {
        let mut l = lib();
        let mut twin = l.get(&TrackId("a".into())).unwrap().clone();
        twin.id = TrackId("0".into());
        twin.anlz = None;
        l.put(twin);
        let found = |q: &str| l.find(q).map(|t| t.id.as_str());
        assert_eq!(l.search("abba dancing queen")[0].id.as_str(), "0");
        assert_eq!(found("ABBA Dancing Queen"), Some("a"));
        assert_eq!(found("0"), Some("0"));
        assert_eq!(found(" 43r2SAjisIVS2gcTwwWD8N "), Some("c"));
        assert_eq!(found("abba waterloo"), Some("c"), "none is ready");
        assert_eq!(found("nobody"), None);
    }

    #[test]
    fn a_library_is_kept_and_read_back_with_its_index() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("library.json");
        let mut l = lib();
        l.unmatched.push(Unmatched {
            title: "x".into(),
            artist: "y".into(),
            why: "z".into(),
        });
        l.save(&path).unwrap();
        let back = Library::load(&path).unwrap();
        assert_eq!(back.tracks, l.tracks);
        assert_eq!(back.unmatched, l.unmatched);
        assert!(back.by_anlz("pioneer/usbanlz/x/anlz0000.dat").is_some());
        let mut back = back;
        let mut a = back.get(&TrackId("a".into())).unwrap().clone();
        a.energy = 0.9;
        back.put(a);
        assert_eq!(back.tracks.len(), 3);
        assert_eq!(back.get(&TrackId("a".into())).unwrap().energy, 0.9);
    }
}
