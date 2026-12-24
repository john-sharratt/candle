//! What is measured of every song of the ranking, as the knowledge base's
//! `studied.json` holds it: its Spotify id and length, what rekordbox's
//! analysis says ([`Measured`]), and when it is sung ([`Vocals`]), from its
//! timed words. `zenj library lyrics` and `zenj library studied` write it;
//! nothing in it is written by hand — that is `songs.yaml`. The words
//! themselves are their writers', so they are not in it: they stay in ZenJ's
//! data folder (`lyrics::store`).

use std::collections::HashMap;
use std::fs;
use std::io::ErrorKind;
use std::mem::take;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::measured::{Analysed, Measured};
use super::ranking::Ranking;
use super::songs::Song;
use crate::lyrics::lrc::{hook, parse as lines_of, starts, sung};
use crate::lyrics::store::Found;
use crate::rekordbox::study::Streams;
use crate::spotify::api::Track;

/// The file's name in the knowledge base.
pub const FILE: &str = "studied.json";

/// What is known of when a song is sung.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Words {
    /// Its words are timed: `vocals` says when.
    Timed,
    /// Its words are known, not when.
    Untimed,
    /// Only another edit's times are known, which would be wrong here.
    OtherLength,
    /// It has none.
    Instrumental,
    /// None found.
    Missing,
}

/// When a song is sung, in milliseconds from its start.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vocals {
    /// The stretches sung, from and to.
    pub sung: Vec<(u32, u32)>,
    /// When each line begins.
    pub lines: Vec<u32>,
    /// When the line it comes back to most is sung, each time.
    pub hook: Vec<u32>,
}

impl Vocals {
    fn of(lrc: &str) -> Vocals {
        let lines = lines_of(lrc);
        Vocals {
            sung: sung(&lines),
            lines: starts(&lines),
            hook: hook(&lines),
        }
    }
}

/// How far apart, in milliseconds, the lengths of two tracks of one recording
/// can be.
const SAME_RECORDING_MS: u64 = 1000;

/// One song; what is not known yet is none.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Studied {
    /// `Artist, Artist – Title`, as the ranking writes it.
    pub song: String,
    /// The Spotify track it is.
    pub id: Option<String>,
    pub length_ms: Option<u64>,
    /// The tempo rekordbox's list of the playlist shows for it, which it has
    /// before any analysis: that of the `analysis` is the measured one.
    pub listed_bpm: Option<f32>,
    pub words: Option<Words>,
    pub vocals: Option<Vocals>,
    pub analysis: Option<Measured>,
}

impl Studied {
    /// Its words as `found`: what it says of them, and when they are sung.
    pub fn hear(&mut self, found: &Found) {
        let (words, vocals) = match found {
            Found::Timed { lrc, .. } => (Words::Timed, Some(Vocals::of(lrc))),
            Found::Untimed { .. } => (Words::Untimed, None),
            Found::OtherLength { .. } => (Words::OtherLength, None),
            Found::Instrumental => (Words::Instrumental, None),
            Found::Missing => (Words::Missing, None),
        };
        (self.words, self.vocals) = (Some(words), vocals);
    }

    /// The track it is played as: `t`. What was known of a track of another
    /// length is of another recording and is let go; Spotify's two ids for
    /// one recording give the same length, and what is known stays — its id
    /// too once it is analysed, as that is the one rekordbox streams it by.
    fn play(&mut self, t: &Track) {
        let other = self.id != t.id
            && self
                .length_ms
                .is_some_and(|ms| ms.abs_diff(t.duration_ms) > SAME_RECORDING_MS);
        if other {
            *self = Studied {
                song: take(&mut self.song),
                ..Studied::default()
            };
        }
        if self.analysis.is_none() {
            self.id = t.id.clone();
        }
        self.length_ms = Some(t.duration_ms);
    }
}

/// The songs of `ranking` in its order, each as `was` has it; a song the
/// ranking no longer names is let go.
pub fn ranked(ranking: &Ranking, was: Vec<Studied>) -> Vec<Studied> {
    let mut held: HashMap<String, Studied> = HashMap::new();
    for s in was {
        held.entry(s.song.clone()).or_insert(s);
    }
    ranking
        .tracks()
        .iter()
        .map(|t| {
            held.get(&t.song).cloned().unwrap_or_else(|| Studied {
                song: t.song.clone(),
                ..Studied::default()
            })
        })
        .collect()
}

/// Each of `studied`, `ranking`'s songs, given its id and length from
/// `tracks`: the track `songs.yaml` names by its id, else the one the ranking
/// finds under its name. The songs still without one.
pub fn identify(
    studied: &mut [Studied],
    ranking: &Ranking,
    songs: &[Song],
    tracks: &[Track],
) -> Vec<String> {
    let by_id: HashMap<&str, &Track> = tracks
        .iter()
        .filter_map(|t| Some((t.id.as_deref()?, t)))
        .collect();
    let mut by_song: HashMap<&str, &Track> = HashMap::new();
    for t in tracks {
        let rank = t
            .artists
            .iter()
            .find_map(|a| ranking.rank_named(&a.name, &t.name));
        if let Some(r) = rank.and_then(|r| ranking.get(r)) {
            by_song.entry(r.song.as_str()).or_insert(t);
        }
    }
    for s in songs {
        if let Some(t) = s.id.as_deref().and_then(|id| by_id.get(id)) {
            by_song.insert(s.song.as_str(), t);
        }
    }
    let mut without = Vec::new();
    for s in studied {
        match by_song.get(s.song.as_str()) {
            Some(t) => s.play(t),
            None if s.id.is_none() => without.push(s.song.clone()),
            None => {}
        }
    }
    without
}

/// Each of `studied` given what rekordbox measured of it, by the id
/// rekordbox streams it by (`streams`); an analysis without phrases is not
/// whole and is not taken. Those whose files could not be read, and why.
pub fn take_in(studied: &mut [Studied], analysed: &Analysed<'_>, streams: &Streams) -> Vec<String> {
    let mut failed = Vec::new();
    for s in studied {
        let Some(id) = s.id.as_deref().map(|id| streams.of(id)) else {
            continue;
        };
        if !analysed.has(id) {
            continue;
        }
        match analysed.measured(id) {
            Ok(m) if !m.phrases.is_empty() => s.analysis = Some(m),
            Ok(_) => {}
            Err(e) => failed.push(format!("{}: {e}", s.song)),
        }
    }
    failed
}

/// How many of `studied` have what, said in a line.
pub fn said(studied: &[Studied]) -> String {
    let n = |f: fn(&Studied) -> bool| studied.iter().filter(|s| f(s)).count();
    format!(
        "{} songs: {} analysed, {} with a tempo listed, {} with timed words, {} instrumental, {} with an id",
        studied.len(),
        n(|s| s.analysis.is_some()),
        n(|s| s.listed_bpm.is_some()),
        n(|s| s.words == Some(Words::Timed)),
        n(|s| s.words == Some(Words::Instrumental)),
        n(|s| s.id.is_some()),
    )
}

/// Each song of `studied` rekordbox has not analysed, once however often it
/// is ranked, and whether its list of the playlist shows it: one it does not
/// show cannot be studied from there.
pub fn unanalysed(studied: &[Studied]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in studied.iter().filter(|s| s.analysis.is_none()) {
        let why = match s.listed_bpm {
            Some(_) => "listed, and not analysed",
            None => "not listed",
        };
        let line = format!("{}: {why}", s.song);
        if !out.contains(&line) {
            out.push(line);
        }
    }
    out
}

/// `studied` as the file has it: an array, each song's vocals and each part
/// of its analysis on lines of their own.
fn written(studied: &[Studied]) -> String {
    let each: Vec<String> = studied
        .iter()
        .map(|s| {
            let mut line = serde_json::to_string(s).unwrap_or_default();
            for field in ["vocals", "analysis", "phrases", "levels"] {
                let field = format!("\"{field}\":");
                line = line.replacen(&format!(",{field}"), &format!(",\n  {field}"), 1);
            }
            line
        })
        .collect();
    format!("[\n{}\n]\n", each.join(",\n"))
}

/// The songs studied, of the knowledge base at `dir`; none when there is no
/// file yet.
pub fn load(dir: &Path) -> Result<Vec<Studied>, String> {
    let path = dir.join(FILE);
    match fs::read_to_string(&path) {
        Ok(t) => serde_json::from_str(&t).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// `studied` kept in the knowledge base at `dir`, whole or not at all.
pub fn save(dir: &Path, studied: &[Studied]) -> Result<(), String> {
    let path = dir.join(FILE);
    let part = path.with_extension("part");
    fs::write(&part, written(studied))
        .and_then(|()| fs::rename(&part, &path))
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::ranking::fixture::nye;
    use crate::spotify::api::Artist;

    fn track(id: &str, artists: &[&str], name: &str, duration_ms: u64) -> Track {
        Track {
            id: Some(id.into()),
            name: name.into(),
            artists: artists
                .iter()
                .map(|a| Artist {
                    name: a.to_string(),
                })
                .collect(),
            duration_ms,
            external_ids: Default::default(),
            album: Default::default(),
        }
    }

    /// **Timed words become times alone**: no word of them is written.
    #[test]
    fn words_become_times_alone() {
        let mut s = Studied {
            song: "A – B".into(),
            ..Studied::default()
        };
        s.hear(&Found::Timed {
            entry: 1,
            lrc: "[00:01.00] secret line\n[00:03.00] \n[00:09.00] secret line\n[00:10.50] secret line\n"
                .into(),
        });
        assert_eq!(
            written(&[s.clone()]),
            "[\n{\"song\":\"A – B\",\"id\":null,\"length_ms\":null,\"listed_bpm\":null,\"words\":\"timed\",\n  \
             \"vocals\":{\"sung\":[[1000,3000],[9000,13000]],\"lines\":[1000,9000,10500],\
             \"hook\":[1000,9000,10500]},\n  \"analysis\":null}\n]\n"
        );
        s.hear(&Found::Instrumental);
        assert_eq!((s.words, s.vocals), (Some(Words::Instrumental), None));
    }

    /// **What is written reads back, in the ranking's order**, a song it no
    /// longer names let go.
    #[test]
    fn what_is_written_reads_back_in_order() {
        let r = nye();
        let gone = Studied {
            song: "No One – Gone".into(),
            ..Studied::default()
        };
        let kept = Studied {
            song: r.get(2).unwrap().song.clone(),
            id: Some("x".into()),
            ..Studied::default()
        };
        let all = ranked(&r, vec![gone, kept.clone()]);
        assert_eq!((all.len(), &all[1]), (443, &kept));
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(load(dir.path()), Ok(Vec::new()));
        save(dir.path(), &all).unwrap();
        assert_eq!(load(dir.path()), Ok(all));
    }

    /// **A song the ranking holds at two ranks is studied at both.**
    #[test]
    fn a_song_ranked_twice_keeps_what_is_known_at_both() {
        let song = "Regard – Ride It";
        let known = Studied {
            song: song.into(),
            id: Some("ride".into()),
            ..Studied::default()
        };
        let all = ranked(&nye(), vec![known.clone()]);
        let held: Vec<&Studied> = all.iter().filter(|s| s.song == song).collect();
        assert_eq!(held, [&known, &known]);
    }

    /// **A song not analysed is named once**, and whether it is listed.
    #[test]
    fn songs_not_analysed_are_named() {
        let song = |name: &str, listed_bpm: Option<f32>| Studied {
            song: name.into(),
            listed_bpm,
            ..Studied::default()
        };
        let all = [
            song("A – B", None),
            song("C – D", Some(120.0)),
            song("A – B", None),
        ];
        assert_eq!(
            unanalysed(&all),
            ["A – B: not listed", "C – D: listed, and not analysed"]
        );
    }

    /// **A song's track is the one `songs.yaml` names, else the one of its
    /// name**; one with neither is said.
    #[test]
    fn a_song_is_given_its_track() {
        let r = nye();
        let mut all = ranked(&r, Vec::new());
        let songs = [Song {
            song: "Tracy Chapman – Fast Car".into(),
            id: Some("mine".into()),
            ..Song::default()
        }];
        let tracks = [
            track("other", &["Tracy Chapman"], "Fast Car", 1),
            track("mine", &["Tracy Chapman"], "Fast Car (Live)", 2),
            track("shiver", &["Armin van Buuren"], "Shivers", 3),
        ];
        let without = identify(&mut all, &r, &songs, &tracks);
        let of = |song: &str| {
            let s = all.iter().find(|s| s.song == song).unwrap();
            (s.id.clone(), s.length_ms)
        };
        assert_eq!(
            of("Tracy Chapman – Fast Car"),
            (Some("mine".into()), Some(2))
        );
        assert_eq!(
            of("Armin van Buuren – Shivers"),
            (Some("shiver".into()), Some(3))
        );
        assert_eq!(without.len(), 441);
    }

    /// **A song given another recording lets go of what was known of the
    /// last one**; the same recording under another id keeps it.
    #[test]
    fn another_recording_starts_unstudied() {
        let known = Studied {
            song: "A – B".into(),
            id: Some("edit".into()),
            length_ms: Some(180_000),
            listed_bpm: Some(128.0),
            words: Some(Words::Timed),
            vocals: Some(Vocals::default()),
            analysis: None,
        };
        let mut s = known.clone();
        s.play(&track("relinked", &["A"], "B", 180_400));
        assert_eq!(
            s,
            Studied {
                id: Some("relinked".into()),
                length_ms: Some(180_400),
                ..known.clone()
            }
        );
        let mut s = known;
        s.play(&track("extended", &["A"], "B (Extended)", 360_000));
        assert_eq!(
            s,
            Studied {
                song: "A – B".into(),
                id: Some("extended".into()),
                length_ms: Some(360_000),
                ..Studied::default()
            }
        );
    }
}
