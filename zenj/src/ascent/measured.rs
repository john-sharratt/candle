//! What rekordbox measured of a song, as `songs.yaml` keeps it: its grid, how
//! far its tempo wanders, its phrases, its cues and its three bands bar by
//! bar. `zenj library measured <id>` reads it from rekordbox's analysis files
//! and prints it as one line of JSON, which YAML reads as it stands, for the
//! song's `analysis`.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::library::energy::estimate;
use crate::library::streams::found;
use crate::music::sound::BeatSound;
use crate::music::PhraseKind;
use crate::rekordbox::analysis::{analyse, file, Analysis};

/// Beats in a bar of the levels.
const BAR: usize = 4;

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
    pub levels: Levels,
}

impl From<&Analysis> for Measured {
    fn from(a: &Analysis) -> Measured {
        Measured {
            bpm: a.grid.bpm,
            bpm_range: a.bpm_range,
            first_beat_ms: a.grid.first_beat_ms,
            last_beat_ms: a.last_beat_ms,
            mood: a.mood.and_then(Mood::of),
            energy: (estimate(a.grid.bpm, a.mood, &a.phrases) * 100.0).round() / 100.0,
            phrases: a.phrases.iter().map(|p| (p.kind, p.start, p.end)).collect(),
            cues: a.cues.iter().map(|c| (c.pad, c.beat)).collect(),
            arrives: a.sound.arrives(0),
            levels: Levels::of(&a.sound.beats),
        }
    }
}

/// What rekordbox measured of the Spotify stream `id`, from its analysis
/// files under `share`; when it has none, the streams it does have.
pub fn measured(share: &Path, id: &str) -> Result<Measured, String> {
    let all = found(share);
    let Some((_, dat)) = all.iter().find(|(stream, _)| stream == id) else {
        let ids: Vec<&str> = all.iter().map(|(stream, _)| stream.as_str()).collect();
        return Err(format!(
            "rekordbox has not analysed {id}; it has {} streams: {}",
            ids.len(),
            ids.join(" ")
        ));
    };
    Ok(Measured::from(&analyse(&file(share, dat))?))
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

    /// **A song's analysis is one line that reads back as itself**: four
    /// quiet beats, then a full bar at beat 4.
    #[test]
    fn an_analysis_is_one_line() {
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
        };
        let m = Measured::from(&a);
        let line = serde_json::to_string(&m).unwrap();
        assert_eq!(
            line,
            "{\"bpm\":120.0,\"bpm_range\":[119.5,120.5],\"first_beat_ms\":25.0,\
             \"last_beat_ms\":3525,\"mood\":\"high\",\"energy\":0.74,\
             \"phrases\":[[\"intro\",0,4],[\"chorus\",4,8]],\"cues\":[[2,4.0]],\"arrives\":4,\
             \"levels\":{\"low\":\"10ff\",\"mid\":\"20c8\",\"high\":\"0864\",\"held\":\"00a0\"}}"
        );
        assert_eq!(serde_yaml::from_str::<Measured>(&line).unwrap(), m);
    }

    /// **A song rekordbox has not analysed is said so.**
    #[test]
    fn a_song_not_analysed_is_said() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            measured(dir.path(), "x1").unwrap_err(),
            "rekordbox has not analysed x1; it has 0 streams: "
        );
    }
}
