//! What a track sounds like beat by beat (§5.3), from rekordbox's three-band
//! waveform: each beat's low, mid and high, and how much of its mids are
//! held. What an entry point is chosen by.
//!
//! Voices and instruments hold the mids; drums only strike them — a clap or a
//! snare is a few columns of a beat. So a beat's held mids, the median of its
//! columns' mids, carry what plays over the drums, and its mean bands carry
//! whether it sounds at all. A beat is clean when it sounds and holds its mids
//! well under the track's fullest; a track arrives — its voice or its melody
//! comes in — at the first bar whose every beat holds them, or the first that
//! is sung in: a voice alone, or over a bass, holds the mids too little to
//! tell, so when it is known where a track is sung ([`Sound::voice`]) that
//! decides.
//!
//! Levels are judged against the track's own: a quiet master and a loud one
//! have the same clean intro.

use serde::{Deserialize, Serialize};

use super::Grid;

/// Columns of the waveform a second.
pub const COLUMNS_PER_SECOND: f64 = 150.0;
/// A beat this far under the track's typical loudness is silence.
const SILENT: f32 = 0.25;
/// How long a track is silent for its music to be over, in beats, and the
/// share of its typical loudness it never reaches again.
const OVER: usize = 8;
const FAINT: f32 = 0.6;
/// The share of the track's typical loudness a hushed beat is under.
const HUSH: f32 = 0.5;
/// A beat holding this share of the track's fullest mids carries voice or
/// instruments.
const FULL: f32 = 0.6;

/// One beat: its bands' means, `0..=255`, and its mids held — their median.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BeatSound {
    pub low: u8,
    pub mid: u8,
    pub high: u8,
    pub held: u8,
}

/// How strong each band is at a moment, `0..=1` of the track's fullest.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Bands {
    pub low: f32,
    pub mid: f32,
    pub high: f32,
}

/// One column of the waveform: each band's height.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Column {
    pub low: u8,
    pub mid: u8,
    pub high: u8,
}

/// A track's sound, beat by beat from its first beat.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Sound {
    pub beats: Vec<BeatSound>,
    /// The beats it is sung on, each stretch from and to, in order; none
    /// when that is not known.
    #[serde(default)]
    pub voice: Vec<(u32, u32)>,
    /// The track's typical loudness: its beats' median of the bands' sum.
    loud: f32,
    /// The track's fullest held mids: the 90th percentile of its beats'.
    fullest: f32,
    /// The track's fullest bass: the 90th percentile of its beats'.
    #[serde(default)]
    deepest: f32,
    /// Each band's fullest: the 90th percentile of its beats'.
    #[serde(default)]
    most: BeatSound,
}

fn percentile(mut v: Vec<f32>, p: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    v[((v.len() - 1) as f32 * p).round() as usize]
}

impl Sound {
    /// The sound of a track on `grid` from its waveform `columns`.
    pub fn of(columns: &[Column], grid: &Grid) -> Sound {
        let column = |beat: f64| {
            (grid.ms_at(beat) / 1000.0 * COLUMNS_PER_SECOND)
                .max(0.0)
                .round() as usize
        };
        let mut beats = Vec::new();
        for b in 0.. {
            let (from, to) = (column(b as f64), column(b as f64 + 1.0));
            let Some(cols) = columns.get(from..to.min(columns.len())) else {
                break;
            };
            if cols.is_empty() {
                break;
            }
            let n = cols.len() as u32;
            let mean = |f: fn(&Column) -> u8| {
                (cols.iter().map(|c| u32::from(f(c))).sum::<u32>() / n) as u8
            };
            let mut mids: Vec<u8> = cols.iter().map(|c| c.mid).collect();
            mids.sort_unstable();
            beats.push(BeatSound {
                low: mean(|c| c.low),
                mid: mean(|c| c.mid),
                high: mean(|c| c.high),
                held: mids[mids.len() / 2],
            });
        }
        Sound::from_beats(beats)
    }

    /// The sound of `beats`, judged against their own levels.
    pub fn from_beats(beats: Vec<BeatSound>) -> Sound {
        let loud = percentile(
            beats
                .iter()
                .map(|b| f32::from(b.low) + f32::from(b.mid) + f32::from(b.high))
                .collect(),
            0.5,
        );
        let fullest = percentile(beats.iter().map(|b| f32::from(b.held)).collect(), 0.9);
        let deepest = percentile(beats.iter().map(|b| f32::from(b.low)).collect(), 0.9);
        let most = |f: fn(&BeatSound) -> u8| {
            percentile(beats.iter().map(|b| f32::from(f(b))).collect(), 0.9) as u8
        };
        let most = BeatSound {
            low: most(|b| b.low),
            mid: most(|b| b.mid),
            high: most(|b| b.high),
            held: most(|b| b.held),
        };
        Sound {
            beats,
            voice: Vec::new(),
            loud,
            fullest,
            deepest,
            most,
        }
    }

    /// How strong each band is on `beat`, each against the fullest beats of its
    /// own band; nothing before the track or after it.
    pub fn bands(&self, beat: f64) -> Bands {
        let b = match beat >= 0.0 {
            true => self.beats.get(beat as usize).copied().unwrap_or_default(),
            false => BeatSound::default(),
        };
        let of = |v: u8, most: u8| (f32::from(v) / f32::from(most.max(1))).min(1.0);
        let most = self.most;
        Bands {
            low: of(b.low, most.low),
            mid: of(b.mid, most.mid),
            high: of(b.high, most.high),
        }
    }

    /// How strong the beats from `from` to `to` are together, `0..=1` of the
    /// track's loudest; none when none of them were read.
    pub fn strength(&self, from: u32, to: u32) -> Option<f32> {
        let of = |b: &BeatSound| f32::from(b.low) + f32::from(b.mid) + f32::from(b.high);
        let to = (to as usize).min(self.beats.len());
        let these = self
            .beats
            .get(from as usize..to)
            .filter(|b| !b.is_empty())?;
        let mean = these.iter().map(of).sum::<f32>() / these.len() as f32;
        let loudest = percentile(self.beats.iter().map(of).collect(), 0.9);
        Some((mean / loudest.max(1.0)).min(1.0))
    }

    /// How much is held over the drums from `from` to `to`, `0..=1` of the
    /// track's fullest: little for a beat alone, much for voices and riffs;
    /// none when none of it was read.
    pub fn carried(&self, from: u32, to: u32) -> Option<f32> {
        let to = (to as usize).min(self.beats.len());
        let these = self
            .beats
            .get(from as usize..to)
            .filter(|b| !b.is_empty())?;
        let mean = these.iter().map(|b| f32::from(b.held)).sum::<f32>() / these.len() as f32;
        Some((mean / self.fullest.max(1.0)).min(1.0))
    }

    /// How many beats before `to`, in whole bars and no further back than
    /// `from`, are all hushed: under half the track's typical loudness.
    pub fn hush(&self, from: u32, to: u32) -> u32 {
        let of = |b: &BeatSound| f32::from(b.low) + f32::from(b.mid) + f32::from(b.high);
        let hushed = |bar: u32| {
            let beats = self.beats.get(bar as usize..bar as usize + 4);
            beats.is_some_and(|b| b.iter().all(|b| of(b) < HUSH * self.loud))
        };
        let bars = (1..=to.saturating_sub(from) / 4).take_while(|n| hushed(to - 4 * n));
        4 * bars.count() as u32
    }

    /// The track's fullest bass, `0..=255`.
    pub fn deepest(&self) -> f32 {
        self.deepest
    }

    /// This sound, sung over `stretches`, in milliseconds, of a track on
    /// `grid`: every beat a voice is on.
    pub fn sung(self, stretches: &[(u32, u32)], grid: &Grid) -> Sound {
        let beat = |ms: u32| grid.beat_at(f64::from(ms)).max(0.0);
        let voice = stretches
            .iter()
            .map(|&(from, to)| (beat(from).floor() as u32, beat(to).ceil() as u32))
            .filter(|(from, to)| from < to)
            .collect();
        Sound { voice, ..self }
    }

    /// Whether beat `b` is sung on.
    pub fn sings(&self, b: u32) -> bool {
        self.voice.iter().any(|&(from, to)| (from..to).contains(&b))
    }

    pub fn is_empty(&self) -> bool {
        self.beats.is_empty()
    }

    /// Whether beat `b` is near silence; past the track's end, it is.
    pub fn silent(&self, b: u32) -> bool {
        self.beats.get(b as usize).is_none_or(|s| {
            f32::from(s.low) + f32::from(s.mid) + f32::from(s.high) < SILENT * self.loud
        })
    }

    /// The beat the track's music is over on, though its file goes on: silent
    /// from there for eight beats, and never more than faint after, as before
    /// a hidden track or a studio's last words. None for one that plays, or
    /// fades, to its end.
    pub fn over(&self) -> Option<u32> {
        let of = |b: &BeatSound| f32::from(b.low) + f32::from(b.mid) + f32::from(b.high);
        let back = self
            .beats
            .iter()
            .rposition(|b| of(b) >= FAINT * self.loud)?;
        let rest = &self.beats[back + 1..];
        let hushed = |w: &[BeatSound]| w.iter().all(|b| of(b) < SILENT * self.loud);
        let at = rest.windows(OVER).position(hushed)?;
        (at + OVER < rest.len()).then_some((back + 1 + at) as u32)
    }

    /// Whether beat `b` holds its mids: voice or instruments over the drums.
    pub fn full(&self, b: u32) -> bool {
        self.beats
            .get(b as usize)
            .is_some_and(|s| f32::from(s.held) >= FULL * self.fullest)
    }

    /// Whether the `beats` from `at` are all clean: sounding, mids not held,
    /// nobody singing.
    pub fn clean(&self, at: u32, beats: u32) -> bool {
        (at..at + beats).all(|b| !self.silent(b) && !self.full(b) && !self.sings(b))
    }

    /// Where the track arrives at or after `from`: the first beat of the
    /// first bar on the grid whose every beat holds its mids, or that a voice
    /// is in.
    pub fn arrives(&self, from: u32) -> Option<u32> {
        let first_bar = from.div_ceil(4) * 4;
        let sung_to = self.voice.last().map_or(0, |v| v.1);
        (first_bar..sung_to.max(self.beats.len() as u32))
            .step_by(4)
            .find(|&b| (b..b + 4).all(|x| self.full(x)) || (b..b + 4).any(|x| self.sings(x)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn beat(low: u8, mid: u8, high: u8, held: u8) -> BeatSound {
        BeatSound {
            low,
            mid,
            high,
            held,
        }
    }

    /// **Each beat is judged against the track**: silence under a quarter
    /// of its typical loudness, full from 60% of its fullest held mids;
    /// clean is neither, and a clap's struck mids are not held.
    #[test]
    fn each_beat_is_judged_against_the_track() {
        let mut beats = vec![beat(30, 70, 30, 70); 10];
        beats.extend([beat(2, 2, 2, 2), beat(30, 60, 40, 15), beat(30, 50, 30, 45)]);
        let s = Sound::from_beats(beats);
        assert!(s.silent(10) && !s.silent(11));
        assert!(s.full(12) && !s.full(11), "45 against 70's 60%: 42");
        assert!(s.clean(11, 1), "a clap's mean is high, its held mids low");
        assert!(!s.clean(10, 2), "a silent beat in it");
        assert!(!s.clean(11, 2), "a full beat in it");
        assert!(s.silent(99) && !s.clean(99, 1), "past the end is silence");
    }

    /// **What is held over a beat, and the hush before a drop, are heard**:
    /// drums alone carry little, and only the whole bars just before are it.
    #[test]
    fn a_beat_alone_and_a_hush_are_heard() {
        let (drums, riff, hush) = (
            beat(90, 40, 60, 10),
            beat(90, 80, 60, 80),
            beat(5, 30, 10, 20),
        );
        let of = |runs: &[(BeatSound, usize)]| {
            Sound::from_beats(runs.iter().flat_map(|&(b, n)| vec![b; n]).collect())
        };
        let s = of(&[(drums, 32), (riff, 26), (hush, 6), (riff, 32)]);
        assert_eq!(
            (s.carried(0, 32), s.carried(32, 48)),
            (Some(0.125), Some(1.0))
        );
        assert_eq!([s.hush(32, 64), s.hush(0, 32), s.hush(60, 64)], [4, 0, 4]);
        assert_eq!(
            (Sound::default().carried(0, 4), Sound::default().hush(0, 4)),
            (None, 0)
        );
    }

    /// **A track's music is over where it falls silent and stays faint**: not
    /// at a silence it comes back from, nor in a fade that ends with the file.
    #[test]
    fn a_tracks_music_is_over_before_a_faint_tail() {
        let (loud, still, faint) = (beat(30, 40, 30, 40), beat(0, 1, 0, 1), beat(0, 20, 10, 20));
        let of = |runs: &[(BeatSound, usize)]| {
            let beats = runs.iter().flat_map(|&(b, n)| vec![b; n]).collect();
            Sound::from_beats(beats).over()
        };
        assert_eq!(
            of(&[(loud, 40), (faint, 4), (still, 12), (faint, 16)]),
            Some(44)
        );
        assert_eq!(
            of(&[(loud, 40), (still, 12), (loud, 16)]),
            None,
            "it comes back"
        );
        assert_eq!(
            of(&[(loud, 40), (faint, 8), (still, 8)]),
            None,
            "its own fade"
        );
        assert_eq!(of(&[(loud, 40), (still, 6), (faint, 8)]), None, "a breath");
        assert_eq!(Sound::default().over(), None);
    }

    /// **A track arrives on its first full bar**: one full beat is not an
    /// arrival; four on a bar are; and only from the bar on or after `from`.
    #[test]
    fn a_track_arrives_on_its_first_full_bar() {
        let drums = beat(30, 20, 30, 10);
        let full = beat(30, 70, 30, 70);
        let mut beats = vec![drums; 16];
        beats[6] = full;
        beats.extend(vec![full; 8]);
        beats.extend(vec![drums; 4]);
        beats.extend(vec![full; 4]);
        let s = Sound::from_beats(beats);
        assert_eq!(s.arrives(0), Some(16));
        assert_eq!(s.arrives(17), Some(20), "from the next bar on");
        assert_eq!(s.arrives(25), Some(28));
        assert_eq!(s.arrives(29), None);
    }

    /// **A voice is an arrival however thin**: over drums alone the track
    /// arrives on the bar it comes in on, and no beat sung on is clean; with
    /// no waveform read, the voice still tells.
    #[test]
    fn a_track_arrives_with_its_voice() {
        let grid = Grid {
            bpm: 120.0,
            first_beat_ms: 1_000.0,
        };
        let mut beats = vec![beat(30, 20, 30, 10); 28];
        beats.extend(vec![beat(30, 70, 30, 70); 4]);
        let drums = Sound::from_beats(beats);
        assert_eq!(drums.arrives(0), Some(28));
        let s = drums.sung(&[(0, 900), (5_900, 7_200)], &grid);
        assert_eq!(s.voice, [(9, 13)]);
        assert_eq!((s.arrives(0), s.arrives(13)), (Some(8), Some(28)));
        assert!(s.clean(0, 8) && !s.clean(8, 4) && s.clean(16, 8));
        let bare = Sound::default().sung(&[(5_900, 7_200)], &grid);
        assert!(bare.is_empty() && bare.arrives(0) == Some(8));
    }

    /// **A beat's held mids are its columns' median**: two claps' columns in
    /// a beat of quiet mids leave it quiet; its mean is moved by them.
    #[test]
    fn held_mids_are_the_columns_median() {
        let grid = Grid {
            bpm: 120.0,
            first_beat_ms: 0.0,
        };
        let mut cols = vec![
            Column {
                low: 40,
                mid: 10,
                high: 30
            };
            75
        ];
        for c in cols.iter_mut().take(12) {
            c.mid = 200;
        }
        let s = Sound::of(&cols, &grid);
        assert_eq!(s.beats, vec![beat(40, 40, 30, 10)]);
    }
}
