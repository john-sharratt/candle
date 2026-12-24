//! One deck of the simulated rekordbox (`docs/zenj_simulation.md` §3): its
//! track, its position advancing at its tempo while it plays, its loop, its
//! tempo — the fader's, a step's at a time from the tempo buttons, or the
//! master's while synced — and its channel on the mixer.

use crate::music::{Grid, Profile, TrackId};

/// The tempo fader's range each way: rekordbox's ±10 %.
pub const TEMPO_RANGE: f32 = 0.10;
/// One press of a tempo button, as a share of the track's own tempo.
pub const TEMPO_STEP: f32 = 0.0005;
/// The beats of a beat jump and of an auto loop.
pub const JUMP_BEATS: f64 = 4.0;

/// A loop: from `start_ms`, `len_ms` long, in milliseconds of the track.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loop {
    pub start_ms: f64,
    pub len_ms: f64,
}

/// One deck.
#[derive(Debug, Clone)]
pub struct Deck {
    pub track: Option<TrackId>,
    /// Loads so far.
    pub loads: u32,
    pub grid: Grid,
    pub duration_ms: f64,
    pub position_ms: f64,
    pub playing: bool,
    /// The tempo it plays at.
    pub bpm: f32,
    pub sync: bool,
    /// While synced, the master's tempo times this: half, the same or double
    /// time, as beat sync chose it when it took hold.
    pub octave: f64,
    pub key_lock: bool,
    /// Semitones its key is shifted from its track's own.
    pub shift: i8,
    pub looping: Option<Loop>,
    /// The last loop left, for reloop.
    pub last_loop: Option<Loop>,
    /// The channel: fader, EQ (high, mid, low) and filter, `0..=1`.
    pub fader: f32,
    pub eq: [f32; 3],
    pub filter: f32,
}

impl Default for Deck {
    fn default() -> Deck {
        Deck {
            track: None,
            loads: 0,
            grid: Grid {
                bpm: 120.0,
                first_beat_ms: 0.0,
            },
            duration_ms: 0.0,
            position_ms: 0.0,
            playing: false,
            bpm: 0.0,
            sync: false,
            octave: 1.0,
            key_lock: false,
            shift: 0,
            looping: None,
            last_loop: None,
            fader: 0.0,
            eq: [0.5; 3],
            filter: 0.5,
        }
    }
}

impl Deck {
    /// `p` loaded, cued at its first beat, at its own tempo; still playing
    /// when it was, as rekordbox goes on through a load.
    pub fn load(&mut self, p: &Profile) {
        self.loads += 1;
        self.track = Some(p.id.clone());
        self.grid = p.grid;
        self.duration_ms = p.duration_ms as f64;
        self.position_ms = p.grid.first_beat_ms;
        self.bpm = p.grid.bpm;
        self.shift = 0;
        self.looping = None;
        self.last_loop = None;
    }

    pub fn beat(&self) -> f64 {
        self.grid.beat_at(self.position_ms)
    }

    /// `ms` of wall time played: the position moves at the tempo's share of
    /// the track's own, round its loop; the track's end stops it.
    pub fn advance(&mut self, ms: f64) {
        if !self.playing || self.track.is_none() {
            return;
        }
        self.position_ms += ms * f64::from(self.bpm) / f64::from(self.grid.bpm);
        if let Some(l) = self.looping {
            while self.position_ms >= l.start_ms + l.len_ms {
                self.position_ms -= l.len_ms;
            }
        }
        if self.position_ms >= self.duration_ms {
            self.position_ms = self.duration_ms;
            self.playing = false;
        }
    }

    /// How much its filter lets through: all of it in the middle, nothing at
    /// either end.
    pub fn filter_open(&self) -> f32 {
        1.0 - ((self.filter - 0.5).abs() * 2.0).min(1.0)
    }

    /// The tempo fader at `at`, `0..=1`, the middle its own tempo.
    pub fn tempo_fader(&mut self, at: f32) {
        self.bpm = self.grid.bpm * (1.0 + (at - 0.5) * 2.0 * TEMPO_RANGE);
    }

    /// A tempo button: a step up or down.
    pub fn tempo_step(&mut self, up: bool) {
        let step = self.grid.bpm * TEMPO_STEP;
        self.bpm += if up { step } else { -step };
    }

    /// A beat jump forward or back.
    pub fn jump(&mut self, forward: bool) {
        let by = JUMP_BEATS * self.grid.ms_per_beat();
        self.position_ms += if forward { by } else { -by };
        self.position_ms = self.position_ms.clamp(0.0, self.duration_ms);
    }

    /// The auto loop: four beats from the beat it stands on, or out of the
    /// loop it plays.
    pub fn auto_loop(&mut self) {
        match self.looping.take() {
            Some(l) => self.last_loop = Some(l),
            None => {
                let start = self.grid.ms_at(self.beat().floor());
                self.looping = Some(Loop {
                    start_ms: start,
                    len_ms: JUMP_BEATS * self.grid.ms_per_beat(),
                });
            }
        }
    }

    pub fn loop_double(&mut self) {
        if let Some(l) = self.looping.as_mut() {
            l.len_ms *= 2.0;
        }
    }

    pub fn loop_half(&mut self) {
        if let Some(l) = self.looping.as_mut() {
            l.len_ms /= 2.0;
        }
    }

    /// Reloop: out of the loop it plays, or back into the last one.
    pub fn reloop(&mut self) {
        match self.looping.take() {
            Some(l) => self.last_loop = Some(l),
            None => {
                if let Some(l) = self.last_loop {
                    self.position_ms = l.start_ms;
                    self.looping = Some(l);
                }
            }
        }
    }

    /// Its beat brought into phase with `beat`, keeping its own whole beats:
    /// what beat sync does as a synced deck starts.
    pub fn phase_to(&mut self, beat: f64) {
        let mine = self.beat();
        let mut shift = beat.fract() - mine.rem_euclid(1.0);
        if shift > 0.5 {
            shift -= 1.0;
        } else if shift < -0.5 {
            shift += 1.0;
        }
        self.position_ms += shift * self.grid.ms_per_beat();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;

    fn loaded() -> Deck {
        let mut d = Deck::default();
        d.load(&club("a", 120.0, "8A", 0.5));
        d
    }

    /// **A playing deck moves at its tempo's share of its track's, round its
    /// loop, and stops at the track's end.**
    #[test]
    fn a_deck_plays_at_its_tempo() {
        let mut d = loaded();
        d.advance(1000.0);
        assert_eq!(d.position_ms, 0.0, "stopped");
        d.playing = true;
        d.bpm = 126.0;
        d.advance(1000.0);
        assert!((d.position_ms - 1050.0).abs() < 1e-9);
        d.position_ms = 0.0;
        d.auto_loop();
        d.advance(3000.0);
        assert!(
            d.position_ms < 2000.0,
            "round the 4-beat loop: {}",
            d.position_ms
        );
        d.auto_loop();
        d.position_ms = d.duration_ms - 10.0;
        d.advance(1000.0);
        assert!(!d.playing);
    }

    /// **The tempo fader spans ±10 %, a button a step; a jump is four
    /// beats; a loop doubles, is left, and is gone back into.**
    #[test]
    fn the_decks_controls() {
        let mut d = loaded();
        d.tempo_fader(1.0);
        assert!((d.bpm - 132.0).abs() < 1e-4);
        d.tempo_fader(0.5);
        d.tempo_step(true);
        assert!((d.bpm - 120.06).abs() < 1e-4);
        d.position_ms = 10_000.0;
        d.jump(true);
        assert_eq!(d.position_ms, 12_000.0);
        d.auto_loop();
        d.loop_double();
        assert_eq!(d.looping.unwrap().len_ms, 4_000.0);
        d.reloop();
        assert!(d.looping.is_none());
        d.position_ms = 20_000.0;
        d.reloop();
        assert_eq!(d.position_ms, 12_000.0);
    }

    /// **A synced deck's start puts its beat in phase with the master's.**
    #[test]
    fn beat_sync_puts_it_in_phase() {
        let mut d = loaded();
        d.position_ms = 1_100.0; // beat 2.2
        d.phase_to(17.9);
        assert!((d.beat() - 1.9).abs() < 1e-9 || (d.beat() - 2.9).abs() < 1e-9);
        assert!((d.beat().rem_euclid(1.0) - 0.9).abs() < 1e-9);
    }
}
