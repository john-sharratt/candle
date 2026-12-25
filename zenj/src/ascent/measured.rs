//! What rekordbox measured of a song, as `studied.json` keeps it
//! ([`super::studied`]): its grid, how far its tempo wanders, its key, its
//! phrases, its cues and its three bands bar by bar. The key is read from
//! rekordbox's library and the rest from its analysis files; `zenj library
//! measured <id>` prints one song's.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::library::energy::estimate;
use crate::library::streams::found;
use crate::music::sound::BeatSound;
use crate::music::{Camelot, PhraseKind, Sound};
use crate::rekordbox::analysis::{analyse, file, Analysis};
use crate::rekordbox::masterdb::Content;

/// Beats in a bar of the levels.
pub const BAR: usize = 4;

/// The phrase analysis's mood: which of its three sets of phrases it used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mood {
    High,
    Mid,
    Low,
}

impl Mood {
    fn of(mood: u16) -> Option<Mood> {
        match mood {
            1 => Some(Mood::High),
            2 => Some(Mood::Mid),
            3 => Some(Mood::Low),
            _ => None,
        }
    }
}

/// The three bands bar by bar from beat 0, two hex digits a bar, `00` to
/// `ff`; `held` is the mids a voice or an instrument holds, where drums only
/// strike them.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Levels {
    pub low: String,
    pub mid: String,
    pub high: String,
    pub held: String,
}

impl Levels {
    /// Each bar's low, mid, high and held.
    pub fn bars(&self) -> Vec<[u8; 4]> {
        let read = |band: &str| -> Vec<u8> {
            band.as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|two| {
                    let digit = |c: u8| (c as char).to_digit(16).unwrap_or(0) as u8;
                    digit(two[0]) << 4 | digit(two[1])
                })
                .collect()
        };
        let bands = [&self.low, &self.mid, &self.high, &self.held].map(|b| read(b));
        let bars = bands.iter().map(Vec::len).min().unwrap_or(0);
        (0..bars)
            .map(|i| [bands[0][i], bands[1][i], bands[2][i], bands[3][i]])
            .collect()
    }

    /// The sound they are of, every beat of a bar at the bar's levels.
    pub fn sound(&self) -> Sound {
        let bar = |[low, mid, high, held]: [u8; 4]| {
            [BeatSound {
                low,
                mid,
                high,
                held,
            }; BAR]
        };
        Sound::from_beats(self.bars().into_iter().flat_map(bar).collect())
    }

    fn of(beats: &[BeatSound]) -> Levels {
        let band = |f: fn(&BeatSound) -> u8| {
            beats
                .chunks(BAR)
                .map(|bar| {
                    let sum: usize = bar.iter().map(|b| usize::from(f(b))).sum();
                    format!("{:02x}", sum / bar.len())
                })
                .collect::<String>()
        };
        Levels {
            low: band(|b| b.low),
            mid: band(|b| b.mid),
            high: band(|b| b.high),
            held: band(|b| b.held),
        }
    }
}

/// One song's measurements. Beats count from 0, the grid's first downbeat.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Measured {
    pub bpm: f32,
    /// The slowest and the fastest tempo on its grid: apart when the song
    /// was not played to a click.
    pub bpm_range: (f32, f32),
    /// Its key on the Camelot wheel, `8A`, as rekordbox hears it: the `key`
    /// of `songs.yaml` is the published one, and the two may differ.
    pub key: Option<String>,
    pub first_beat_ms: f64,
    /// When its last beat falls.
    pub last_beat_ms: u32,
    pub mood: Option<Mood>,
    /// ZenJ's estimate from the mood, the phrases and the tempo.
    pub energy: f32,
    /// Each phrase: its kind, the beat it starts on, the beat it ends before.
    pub phrases: Vec<(PhraseKind, u32, u32)>,
    /// Each hot cue: its pad and its beat.
    pub cues: Vec<(u8, f64)>,
    /// The first beat of the first bar whose every beat holds its mids: where
    /// its voice or its melody comes in.
    pub arrives: Option<u32>,
    /// The stretches a voice is in front, in milliseconds from its start, as
    /// rekordbox's vocal detection hears it; none when that was off.
    pub sung: Option<Vec<(u32, u32)>>,
    pub levels: Levels,
}

impl Measured {
    fn of(a: &Analysis, key: Option<Camelot>) -> Measured {
        Measured {
            bpm: a.grid.bpm,
            bpm_range: a.bpm_range,
            key: key.map(|k| k.to_string()),
            first_beat_ms: a.grid.first_beat_ms,
            last_beat_ms: a.last_beat_ms,
            mood: a.mood.and_then(Mood::of),
            energy: (estimate(a.grid.bpm, a.mood, &a.phrases) * 100.0).round() / 100.0,
            phrases: a.phrases.iter().map(|p| (p.kind, p.start, p.end)).collect(),
            cues: a.cues.iter().map(|c| (c.pad, c.beat)).collect(),
            arrives: a.sound.arrives(0),
            sung: a.sung.clone(),
            levels: Levels::of(&a.sound.beats),
        }
    }

    /// It as JSON, the phrases, the cues and each band on lines of their own.
    pub fn written(&self) -> String {
        let mut out = serde_json::to_string(self).unwrap_or_default();
        for field in ["phrases", "cues", "sung", "levels", "mid", "high", "held"] {
            let field = format!("\"{field}\":");
            out = out.replacen(&format!(",{field}"), &format!(",\n    {field}"), 1);
        }
        out
    }
}

/// The Spotify streams rekordbox has analysed: its files under `share`, and
/// the rows of its library, which hold their keys.
pub struct Analysed<'a> {
    share: &'a Path,
    rows: &'a [Content],
    files: Vec<(String, String)>,
}

impl<'a> Analysed<'a> {
    pub fn of(share: &'a Path, rows: &'a [Content]) -> Analysed<'a> {
        Analysed {
            share,
            rows,
            files: found(share),
        }
    }

    pub fn has(&self, id: &str) -> bool {
        self.files.iter().any(|(stream, _)| stream == id)
    }

    /// The analysis file of the stream `id`, its `.DAT`; when it has none,
    /// the streams it does have.
    pub fn file(&self, id: &str) -> Result<PathBuf, String> {
        match self.files.iter().find(|(stream, _)| stream == id) {
            Some((_, dat)) => Ok(file(self.share, dat)),
            None => {
                let ids: Vec<&str> = self.files.iter().map(|(s, _)| s.as_str()).collect();
                Err(format!(
                    "rekordbox has not analysed {id}; it has {} streams: {}",
                    ids.len(),
                    ids.join(" ")
                ))
            }
        }
    }

    /// What rekordbox measured of the stream `id` ([`Analysed::file`]).
    pub fn measured(&self, id: &str) -> Result<Measured, String> {
        let analysis = analyse(&self.file(id)?)?;
        Ok(Measured::of(&analysis, key(self.rows, id)))
    }
}

/// The key the row of stream `id` has, when rekordbox has one for it.
fn key(rows: &[Content], id: &str) -> Option<Camelot> {
    let row = rows.iter().find(|r| r.spotify_id() == Some(id))?;
    Camelot::parse(row.key.as_deref()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::{Grid, HotCue, Phrase, Sound};

    fn beat(low: u8, mid: u8, high: u8, held: u8) -> BeatSound {
        BeatSound {
            low,
            mid,
            high,
            held,
        }
    }

    /// **A song's analysis is written over a few lines that read back as
    /// itself**: four quiet beats, then a full bar at beat 4.
    #[test]
    fn an_analysis_reads_back_as_written() {
        let mut beats = vec![beat(16, 32, 8, 0); 4];
        beats.extend([beat(255, 200, 100, 160); 4]);
        let a = Analysis {
            grid: Grid {
                bpm: 120.0,
                first_beat_ms: 25.0,
            },
            bpm_range: (119.5, 120.5),
            phrases: vec![
                Phrase {
                    kind: PhraseKind::Intro,
                    start: 0,
                    end: 4,
                },
                Phrase {
                    kind: PhraseKind::Chorus,
                    start: 4,
                    end: 8,
                },
            ],
            cues: vec![HotCue { pad: 2, beat: 4.0 }],
            mood: Some(1),
            path: None,
            last_beat_ms: 3525,
            sound: Sound::from_beats(beats),
            sung: Some(vec![(2_025, 4_000)]),
        };
        let m = Measured::of(&a, Camelot::parse("Dm"));
        let written = m.written();
        assert_eq!(
            written,
            r#"{"bpm":120.0,"bpm_range":[119.5,120.5],"key":"7A","first_beat_ms":25.0,"last_beat_ms":3525,"mood":"high","energy":0.74,
    "phrases":[["intro",0,4],["chorus",4,8]],
    "cues":[[2,4.0]],"arrives":4,
    "sung":[[2025,4000]],
    "levels":{"low":"10ff",
    "mid":"20c8",
    "high":"0864",
    "held":"00a0"}}"#
        );
        assert_eq!(serde_json::from_str::<Measured>(&written).unwrap(), m);
    }

    /// **A stream's key is its row's**, found by its id: the row's title may
    /// be encrypted. A stream with no row, or none heard, has none.
    #[test]
    fn a_streams_key_is_its_rows() {
        let row = |path: &str, key: Option<&str>| Content {
            id: "1".into(),
            title: "$A7:v1:x".into(),
            artist: "$A7:v1:y".into(),
            bpm: 128.0,
            key: key.map(str::to_string),
            length_s: 146,
            isrc: None,
            folder_path: path.into(),
            anlz: None,
            year: None,
        };
        let rows = [
            row("spotify:track:a1", None),
            row("spotify:track:b2", Some("Dm")),
        ];
        assert_eq!(key(&rows, "b2"), Camelot::parse("7A"));
        assert_eq!(key(&rows, "a1"), None);
        assert_eq!(key(&rows, "c3"), None);
    }

    /// **A song rekordbox has not analysed is said so.**
    #[test]
    fn a_song_not_analysed_is_said() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            Analysed::of(dir.path(), &[]).measured("x1").unwrap_err(),
            "rekordbox has not analysed x1; it has 0 streams: "
        );
    }
}
