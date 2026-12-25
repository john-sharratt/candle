//! The library played from another service than Spotify (§4.1, step 8): each
//! of its songs as the track it was mirrored as (`rekordbox::mirror`) — that
//! track's title, artists and length, and rekordbox's analysis of it, as a
//! longer cut has its own beats and phrases, and the same recording begins
//! some milliseconds off in another service's file. The song keeps its id,
//! so its rank, its card, whose it is and what was asked for of it stand.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use super::streams::stream_id;
use super::sync::{land, Analysed};
use super::Library;
use crate::music::TrackId;
use crate::rekordbox::mirror::Mirror;

/// Every song of `lib` in `mirror` made the track it was mirrored as, from
/// its analysis among `files` (`library::streams::found`) under `share`. A
/// song without one is not to be played from there and loses its own.
pub fn stand_in(
    lib: &mut Library,
    mirror: &Mirror,
    files: &[(String, String)],
    share: &Path,
    people: &[String],
) -> Analysed {
    let files: HashMap<&str, &str> = files
        .iter()
        .map(|(id, rel)| (id.as_str(), rel.as_str()))
        .collect();
    let mut out = Analysed::default();
    let mut stood: HashSet<TrackId> = HashSet::new();
    for (path, placed) in &mirror.0 {
        let song = stream_id(path).and_then(|id| lib.by_spotify(id));
        let theirs = stream_id(&placed.cut.path);
        let (Some((track, _)), Some(theirs)) = (song, theirs) else {
            continue;
        };
        lib.aliases.insert(theirs.to_string(), track.clone());
        if stood.contains(&track) {
            continue;
        }
        let name = || format!("{} — {}", placed.cut.artist, placed.cut.title);
        let Some(rel) = files.get(theirs) else {
            out.waiting.push(name());
            continue;
        };
        let Some(mut p) = lib.get(&track).cloned() else {
            continue;
        };
        p.title = placed.cut.title.clone();
        p.artists = placed.cut.artist.split(", ").map(str::to_string).collect();
        p.duration_ms = placed.cut.length_ms;
        p.tidal_id = Some(theirs.to_string());
        lib.put(p);
        match land(lib, &track, rel, None, None, share, people) {
            Ok(()) => {
                out.analysed += 1;
                stood.insert(track);
            }
            Err(e) => out.failed.push(format!("{}: {e}", name())),
        }
    }
    for t in &mut lib.tracks {
        if !stood.contains(&t.id) {
            t.anlz = None;
        }
    }
    lib.reindex();
    out
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::library::versions::{Cut, Why};
    use crate::music::track::fixture::club;
    use crate::rekordbox::analysis::file;
    use crate::rekordbox::anlz::build;
    use crate::rekordbox::mirror::Placed;

    fn cut(title: &str, path: &str, length_ms: u64) -> Cut {
        Cut {
            title: title.into(),
            artist: "Cosmic Gate, Someone".into(),
            path: path.into(),
            length_ms,
            bpm: None,
        }
    }

    /// **A song is played as what it was mirrored as**: named, as long and
    /// as analysed as that is, under its own id; one whose stand-in is not
    /// analysed, or that has none, is not played.
    #[test]
    fn a_song_is_played_as_its_stand_in() {
        let dir = tempfile::tempdir().unwrap();
        let rel = "/PIONEER/USBANLZ/ttt/0001/ANLZ0000.DAT";
        let dat = file(dir.path(), rel);
        fs::create_dir_all(dat.parent().unwrap()).unwrap();
        let grid = build::grid(&[(1, 13800, 25), (2, 13800, 460)]);
        fs::write(&dat, build::file(&[grid])).unwrap();
        let song = |id: &str| {
            let mut p = club(id, 120.0, "8A", 0.7);
            p.spotify_id = Some(format!("s{id}"));
            p.anlz = Some(format!("/PIONEER/USBANLZ/{id}/ANLZ0000.DAT"));
            p
        };
        let mut lib = Library::new(["a", "b", "c"].map(song).to_vec());
        let mirror = Mirror(
            [("sa", "11"), ("sb", "12")]
                .into_iter()
                .map(|(ours, theirs)| {
                    let theirs = format!("tidal:tracks:{theirs}");
                    let placed = Placed {
                        ours: cut("Ours", ours, 200_000),
                        cut: cut("Ours (Extended Mix)", &theirs, 498_000),
                        why: Why::Longer,
                        same: None,
                        words: String::new(),
                    };
                    (format!("spotify:track:{ours}"), placed)
                })
                .collect(),
        );
        let files = [("11".to_string(), rel.to_string())];

        let done = stand_in(&mut lib, &mirror, &files, dir.path(), &[]);
        assert_eq!((done.analysed, done.waiting.len()), (1, 1));
        let a = lib.get(&TrackId("a".into())).unwrap();
        assert_eq!(a.title, "Ours (Extended Mix)");
        assert_eq!(a.artists, ["Cosmic Gate", "Someone"]);
        assert_eq!((a.duration_ms, a.grid.bpm), (498_000, 138.0));
        assert_eq!(a.anlz.as_deref(), Some(rel));
        let ids: Vec<String> = lib.playable().into_iter().map(|p| p.id.0).collect();
        assert_eq!(ids, ["a"]);
        assert_eq!(lib.by_spotify("12").unwrap().0, TrackId("b".into()));
    }
}
