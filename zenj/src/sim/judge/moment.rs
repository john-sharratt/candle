//! What the judge sees of the simulated rekordbox at one step: each deck's
//! track, how loud it is in the master and its bass, its tempo and beat, how
//! far through its track; and which decks came in on this step.

use std::collections::HashMap;

use chrono::{DateTime, Local};

use super::phase::Phase;
use crate::music::{Camelot, Profile, TrackId};
use crate::sim::rekordbox::Rekordbox;

/// A deck's level in the master over which it is heard.
pub const HEARD: f32 = 0.05;
/// The mid EQ under which a deck's melody is not heard.
pub const MIDS_OUT: f32 = 0.05;
/// How far a band of the EQ may stand from its middle and be at rest.
pub const OFF_REST: f32 = 0.05;

/// One deck as the judge sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct Seen {
    pub number: u8,
    pub track: Option<TrackId>,
    /// Loads onto the deck so far: a track loaded again is another load.
    pub loads: u32,
    pub playing: bool,
    /// Its level in the master: 1 is the deck at full, its channel flat.
    pub level: f32,
    /// Its bass in the master, on the same scale.
    pub low: f32,
    pub bpm: f32,
    /// The track's own tempo.
    pub own_bpm: f32,
    /// The key it is heard in: its track's, shifted as the deck is.
    pub key: Option<Camelot>,
    pub beat: f64,
    pub position_ms: f64,
    pub duration_ms: f64,
    pub looping: bool,
    /// The beats of the loop it plays.
    pub round: Option<f64>,
    /// Whether its mids are out, which leaves its drums and no key.
    pub drums: bool,
    /// Whether any band of its EQ is off its rest.
    pub thin: bool,
}

impl Seen {
    pub fn heard(&self) -> bool {
        self.level > HEARD
    }

    /// Wall time to the track's end at its tempo.
    pub fn left_ms(&self) -> f64 {
        let rate = f64::from(self.bpm.max(1.0)) / f64::from(self.own_bpm.max(1.0));
        (self.duration_ms - self.position_ms).max(0.0) / rate
    }

    /// One beat at its tempo, in wall time.
    pub fn ms_per_beat(&self) -> f64 {
        60_000.0 / f64::from(self.bpm.max(1.0))
    }

    /// At its track's end.
    pub fn at_end(&self) -> bool {
        self.track.is_some() && self.position_ms >= self.duration_ms - 1.0
    }
}

/// The night at one step.
#[derive(Debug, Clone)]
pub struct Moment<'a> {
    pub at: DateTime<Local>,
    pub phase: Phase,
    pub step_ms: f64,
    /// The energy the curve asks for now.
    pub target: f32,
    pub decks: Vec<Seen>,
    pub library: &'a HashMap<TrackId, Profile>,
    /// Decks first heard with their track on this step.
    pub entered: Vec<u8>,
    /// Decks that started playing on this step.
    pub started: Vec<u8>,
}

impl<'a> Moment<'a> {
    /// The simulated rekordbox at `at`.
    pub fn of(
        rb: &'a Rekordbox,
        at: DateTime<Local>,
        phase: Phase,
        step_ms: f64,
        target: f32,
    ) -> Moment<'a> {
        let decks = rb
            .decks
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let n = i as u8 + 1;
                Seen {
                    number: n,
                    track: d.track.clone(),
                    loads: d.loads,
                    playing: d.playing,
                    level: rb.level(n),
                    low: rb.low(n),
                    bpm: d.bpm,
                    own_bpm: d.grid.bpm,
                    key: d
                        .track
                        .as_ref()
                        .and_then(|t| rb.library.get(t)?.key)
                        .map(|k| k.shifted(d.shift)),
                    beat: d.beat(),
                    position_ms: d.position_ms,
                    duration_ms: d.duration_ms,
                    looping: d.looping.is_some(),
                    round: d.looping.map(|l| l.len_ms / d.grid.ms_per_beat()),
                    drums: d.eq[1] < MIDS_OUT,
                    thin: d.eq.iter().any(|b| (b - 0.5).abs() > OFF_REST),
                }
            })
            .collect();
        Moment {
            at,
            phase,
            step_ms,
            target,
            decks,
            library: &rb.library,
            entered: Vec::new(),
            started: Vec::new(),
        }
    }

    pub fn deck(&self, n: u8) -> &Seen {
        &self.decks[usize::from(n) - 1]
    }

    /// The master's level: every deck's, summed.
    pub fn level(&self) -> f32 {
        self.decks.iter().map(|d| d.level).sum()
    }

    pub fn heard(&self) -> impl Iterator<Item = &Seen> {
        self.decks.iter().filter(|d| d.heard())
    }

    /// The loudest deck heard.
    pub fn loudest(&self) -> Option<&Seen> {
        self.heard().max_by(|a, b| a.level.total_cmp(&b.level))
    }

    /// The two loudest decks heard, loudest first.
    pub fn pair(&self) -> Option<(&Seen, &Seen)> {
        let mut h: Vec<&Seen> = self.heard().collect();
        h.sort_by(|a, b| b.level.total_cmp(&a.level));
        match h[..] {
            [a, b, ..] => Some((a, b)),
            _ => None,
        }
    }

    pub fn profile(&self, d: &Seen) -> Option<&'a Profile> {
        self.library.get(d.track.as_ref()?)
    }

    /// A beat of the music on air, in wall time.
    pub fn beat_ms(&self) -> f64 {
        self.loudest().map_or(500.0, Seen::ms_per_beat)
    }
}

/// How far apart two beats' phases are, as a share of a beat, `0..=0.5`.
pub fn phase_apart(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(1.0);
    d.min(1.0 - d)
}

/// The octave `b` plays in against `a`: 2 for double time, ½ for half, 1
/// for the same.
pub fn octave(a: &Seen, b: &Seen) -> f64 {
    let r = f64::from(b.bpm) / f64::from(a.bpm.max(1.0));
    [0.5, 1.0, 2.0]
        .into_iter()
        .min_by(|x, y| (r / x).ln().abs().total_cmp(&(r / y).ln().abs()))
        .unwrap_or(1.0)
}

/// How far two decks stand apart in time, their octave allowed for: the
/// tempo gap in BPM of `b`'s, and the beats' phase gap in `b`'s beats.
pub fn in_time(a: &Seen, b: &Seen) -> (f32, f64) {
    let o = octave(a, b);
    let bpm = (f64::from(b.bpm) - f64::from(a.bpm) * o).abs() as f32;
    (bpm, phase_apart(a.beat * o, b.beat))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;
    use chrono::TimeZone;

    #[test]
    fn a_moment_sees_each_decks_level_and_track() {
        let mut rb = Rekordbox::new([club("a", 120.0, "8A", 0.5)]);
        rb.load(1, &TrackId("a".into()));
        rb.decks[0].playing = true;
        rb.decks[0].fader = 1.0;
        rb.decks[0].position_ms = 1_500.0;
        let t = Local.timestamp_opt(1_000_000, 0).unwrap();
        let m = Moment::of(&rb, t, Phase::DuringParty, 5.0, 0.5);
        let d = m.deck(1);
        assert_eq!((d.level, d.low, d.beat), (1.0, 1.0, 3.0));
        assert_eq!(m.level(), 1.0);
        assert_eq!(m.loudest().unwrap().number, 1);
        assert!(m.pair().is_none());
        assert_eq!(m.beat_ms(), 500.0);
        assert!((phase_apart(3.1, 7.9) - 0.2).abs() < 1e-9);
        assert!((phase_apart(2.25, 2.75) - 0.5).abs() < 1e-9);
    }

    /// **Half and double time are in time**: a deck at 124 on beat 41 is
    /// with one at 62 on beat 20.5; a quarter beat off is not.
    #[test]
    fn half_and_double_time_are_in_time() {
        let deck = |bpm, beat| Seen {
            number: 1,
            track: None,
            loads: 0,
            playing: true,
            level: 1.0,
            low: 1.0,
            bpm,
            own_bpm: bpm,
            key: None,
            beat,
            position_ms: 0.0,
            duration_ms: 0.0,
            looping: false,
            round: None,
            drums: false,
            thin: false,
        };
        let (slow, fast) = (deck(62.0, 20.5), deck(124.0, 41.0));
        assert_eq!(octave(&slow, &fast), 2.0);
        assert_eq!(octave(&fast, &slow), 0.5);
        assert_eq!(in_time(&slow, &fast), (0.0, 0.0));
        assert_eq!(in_time(&fast, &slow), (0.0, 0.0));
        assert_eq!(in_time(&slow, &deck(125.0, 41.25)), (1.0, 0.25));
        assert_eq!(in_time(&fast, &deck(124.0, 41.0)), (0.0, 0.0));
    }
}
