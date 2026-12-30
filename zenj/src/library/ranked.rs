//! The night's ranked songs filed in the library, from what is already at
//! hand: each one's Spotify id and length from the knowledge base
//! (`ascent::studied`), its title and artists as rekordbox lists them, its
//! grid, phrases and cues from rekordbox's analysis of the stream. A sync
//! builds the library from people's taste and asks Spotify for every track of
//! it; a ranked song need be on nobody's list to be played, and Spotify is
//! asked nothing here.

use std::collections::HashMap;
use std::path::Path;

use super::crates::crates_of;
use super::streams::stream_id;
use super::sync::{land, Analysed};
use super::Library;
use crate::ascent::studied::Studied;
use crate::ascent::{Ranked, Ranking};
use crate::deck::listed::Listed;
use crate::music::{Camelot, Grid, Liked, Phrase, PhraseKind, Profile, Sound, TrackId};
use crate::rekordbox::study::Streams;

/// How much a person likes a song `songs.yaml` says is theirs.
const THEIRS: f32 = 1.0;
/// The tempo of a track until its analysis is landed on it.
const UNANALYSED_BPM: f32 = 120.0;

/// Where rekordbox's analyses are, and which stream each is of.
pub struct Analyses<'a> {
    pub share: &'a Path,
    /// Each stream's id and its analysis file (`library::streams::found`).
    pub files: &'a [(String, String)],
    pub streams: &'a Streams,
}

/// Every one of `studied`, `ranking`'s songs, filed in `lib` with its
/// analysis: on the track the library has under its Spotify id, else on a new
/// one. `rows` are the playlist's as rekordbox lists them. What was filed, a
/// song ranked twice once, and what waits for an id or an analysis.
pub fn file_ranked(
    lib: &mut Library,
    studied: &[Studied],
    ranking: &Ranking,
    rows: &[Listed],
    analyses: &Analyses<'_>,
    people: &[String],
) -> Analysed {
    let listed: HashMap<&str, &Listed> = rows
        .iter()
        .filter_map(|l| Some((stream_id(&l.row.path)?, l)))
        .collect();
    let files: HashMap<&str, &str> = analyses
        .files
        .iter()
        .map(|(id, rel)| (id.as_str(), rel.as_str()))
        .collect();
    let mut out = Analysed::default();
    let mut filed: Vec<&str> = Vec::new();
    for (s, r) in studied.iter().zip(ranking.tracks()) {
        let (Some(id), Some(length_ms)) = (s.id.as_deref(), s.length_ms) else {
            out.waiting.push(format!("{}: no Spotify track", s.song));
            continue;
        };
        if filed.contains(&id) {
            continue;
        }
        filed.push(id);
        let stream = analyses.streams.of(id);
        let Some(rel) = files.get(stream) else {
            out.waiting.push(format!("{}: not analysed", s.song));
            continue;
        };
        let known = lib.by_spotify(id).and_then(|(t, _)| lib.get(&t).cloned());
        let mut p = known.unwrap_or_else(|| new(id));
        name(&mut p, &s.song, listed.get(id).copied());
        p.duration_ms = length_ms;
        want(&mut p, r);
        let track = p.id.clone();
        lib.put(p);
        for other in [id, stream] {
            let own = lib.get(&track).and_then(|p| p.spotify_id.as_deref()) == Some(other);
            if !own {
                lib.aliases.insert(other.to_string(), track.clone());
            }
        }
        let key = s.analysis.as_ref().and_then(|m| m.key.as_deref());
        match land(lib, &track, rel, key, None, analyses.share, people) {
            Ok(()) => {
                out.analysed += 1;
                settle(lib, &track, r, people);
            }
            Err(e) => out.failed.push(format!("{}: {e}", s.song)),
        }
    }
    out
}

/// A track of the library for the Spotify track `id`.
fn new(id: &str) -> Profile {
    Profile {
        id: TrackId(format!("spotify:{id}")),
        title: String::new(),
        artists: Vec::new(),
        isrc: None,
        tidal_id: None,
        spotify_id: Some(id.to_string()),
        duration_ms: 0,
        grid: Grid {
            bpm: UNANALYSED_BPM,
            first_beat_ms: 0.0,
        },
        key: None,
        energy: 0.0,
        phrases: Vec::new(),
        cues: Vec::new(),
        year: None,
        tags: Vec::new(),
        liked: Vec::new(),
        crate_name: None,
        anlz: None,
        sound: Sound::default(),
    }
}

/// The track `s` is, ranked `r`, from the knowledge base alone — its phrases,
/// its levels bar by bar and when it is sung — for a plan made with no
/// rekordbox at hand; `None` for a song not analysed.
pub fn studied_profile(s: &Studied, r: &Ranked) -> Option<Profile> {
    let m = s.analysis.as_ref()?;
    let mut p = new(s.id.as_deref()?);
    name(&mut p, &s.song, None);
    want(&mut p, r);
    p.grid = Grid {
        bpm: m.bpm,
        first_beat_ms: m.first_beat_ms,
    };
    p.duration_ms = s.length_ms.unwrap_or(u64::from(m.last_beat_ms));
    p.key = m.key.as_deref().and_then(Camelot::parse);
    p.energy = r.energy.unwrap_or(m.energy);
    let phrase = |&(kind, start, end): &(PhraseKind, u32, u32)| Phrase { kind, start, end };
    p.phrases = m.phrases.iter().map(phrase).collect();
    let sung = m.sung.as_ref().or(s.vocals.as_ref().map(|v| &v.sung));
    p.sound = m
        .levels
        .sound()
        .sung(sung.map_or(&[], Vec::as_slice), &p.grid);
    Some(p)
}

/// `p` named as rekordbox lists it, `row`, which is what a load looks for;
/// one not listed keeps its name, or has the ranking's, `song`.
fn name(p: &mut Profile, song: &str, row: Option<&Listed>) {
    let (artists, title) = match row {
        Some(l) => (l.row.artist.as_str(), l.row.title.as_str()),
        None if !p.title.is_empty() => return,
        None => song.split_once(" – ").unwrap_or(("", song)),
    };
    p.title = title.to_string();
    p.artists = artists.split(", ").map(str::to_string).collect();
}

/// What the ranking wants of `p`: tagged with its stage's names, which the
/// afternoon is chosen by, and liked by those whose song it is.
fn want(p: &mut Profile, r: &Ranked) {
    for tag in r.stage.split(" / ") {
        if !p.tags.iter().any(|t| t == tag) {
            p.tags.push(tag.to_string());
        }
    }
    for person in &r.people {
        if p.liked_by(person) <= 0.0 {
            p.liked.retain(|l| l.person != *person);
            p.liked.push(Liked {
                person: person.clone(),
                weight: THEIRS,
            });
        }
    }
}

/// The energy its card gives it over the estimate from its analysis, and its
/// crate by it.
fn settle(lib: &mut Library, track: &TrackId, r: &Ranked, people: &[String]) {
    let Some(energy) = r.energy else { return };
    if let Some(p) = lib.get_mut(track) {
        p.energy = energy;
        p.crate_name = crates_of(p, people).first().map(|c| c.to_string());
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;

    use super::*;
    use crate::ascent::ranking::fixture::nye;
    use crate::ascent::studied::ranked;
    use crate::deck::browser::Row;
    use crate::music::track::fixture::club;
    use crate::rekordbox::analysis::file;
    use crate::rekordbox::anlz::build;

    const REL: &str = "/PIONEER/USBANLZ/aaa/0001/ANLZ0000.DAT";

    /// **A ranked song is filed as the track it is played as**: named by
    /// rekordbox's row, its grid the analysis's, its energy its card's,
    /// tagged with its stage; found by the id it is listed under and the one
    /// it streams by; filed again, it is the same track.
    #[test]
    fn a_ranked_song_is_filed_with_its_analysis() {
        let dir = tempfile::tempdir().unwrap();
        let dat = file(dir.path(), REL);
        fs::create_dir_all(dat.parent().unwrap()).unwrap();
        let grid = build::grid(&[(1, 12_600, 100), (2, 12_600, 576)]);
        fs::write(&dat, build::file(&[grid])).unwrap();
        let r = nye();
        let mut all = ranked(&r, Vec::new());
        let at = r.tracks().iter().position(|t| t.rank == 378).unwrap();
        all[at].id = Some("listed".into());
        all[at].length_ms = Some(300_000);
        let rows = [Listed {
            row: Row {
                title: "Shivers - Extended Mix".into(),
                artist: "Armin van Buuren, Susana".into(),
                path: "spotify:track:listed".into(),
            },
            length_ms: 0,
            bpm: None,
        }];
        let files = [("stream".to_string(), REL.to_string())];
        let streams = Streams(BTreeMap::from([("listed".into(), "stream".into())]));
        let analyses = Analyses {
            share: dir.path(),
            files: &files,
            streams: &streams,
        };
        let mut lib = Library::new(vec![club("other", 128.0, "8A", 0.5)]);
        for _ in 0..2 {
            let done = file_ranked(&mut lib, &all, &r, &rows, &analyses, &[]);
            assert_eq!((done.analysed, done.failed.len()), (1, 0));
            assert_eq!(done.waiting.len(), all.len() - 1);
            assert_eq!(lib.tracks.len(), 2);
        }
        let (id, grid) = lib.by_spotify("stream").unwrap();
        assert_eq!(id.0, "spotify:listed");
        assert_eq!(lib.by_spotify("listed").unwrap().0, id);
        assert_eq!(grid.bpm, 126.0);
        let p = lib.get(&id).unwrap();
        assert_eq!(p.title, "Shivers - Extended Mix");
        assert_eq!(p.artists, ["Armin van Buuren", "Susana"]);
        assert_eq!((p.energy, p.duration_ms), (0.8, 300_000));
        assert_eq!(p.tags, ["trance", "techno"]);
        assert_eq!(lib.playable().len(), 1);
    }
}
