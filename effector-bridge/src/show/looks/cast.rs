//! What one song is lit with: chosen once, from its genre, its sound and its
//! name, and kept to its end, so a phase that comes back looks as it did.
//!
//! **A song has two colours at most**, beside white and the dark: a pair John
//! matched by eye (`pulse`). Its pulse trades the two, and its waves and its
//! flood are each one of them, or white.

use std::hash::{DefaultHasher, Hash, Hasher};

use super::look::Look;
use super::phases::{Part, Phase};
use super::pulse::{Pair, ANGER, GENERAL, INTENSE};
use super::speed::{crossing, step};
use crate::show::library::Genre;

/// How hard a drop hits to take the more intense pair.
const HARD: f32 = 0.85;
/// The share of a drop that is bass alone for it to be a dark one.
const DARK: f64 = 0.5;

/// A song's looks.
#[derive(Debug, Clone, Copy)]
pub struct Cast {
    bpm: f64,
    genre: Option<Genre>,
    seed: u64,
    /// Its two colours.
    pair: Pair,
}

/// How many spotlights suit a beat as `busy` as this: one for a single big
/// beat, three for much going on.
fn spots(busy: Option<f32>) -> usize {
    match busy {
        Some(b) if b < 0.4 => 1,
        Some(b) if b >= 0.7 => 3,
        _ => 2,
    }
}

/// Whether `p` is all but its bass alone.
fn is_dark(p: &Part) -> bool {
    p.dark >= DARK * p.beats
}

impl Cast {
    /// The cast of a song of these `parts`: anger's two colours where its
    /// biggest drop is a dark one, the intense two where it is the hardest of
    /// music, else as [`Cast::of`] has it.
    pub fn of_song(track: Option<&str>, genre: Option<Genre>, bpm: f64, parts: &[Part]) -> Cast {
        let mut cast = Cast::of(track, genre, bpm);
        let hard = matches!(
            genre,
            Some(Genre::Techno | Genre::Dubstep | Genre::DrumAndBass)
        );
        match parts.iter().find(|p| p.peak && p.phase == Phase::Drop) {
            Some(p) if is_dark(p) => cast.pair = ANGER,
            Some(p) if hard && p.energy >= HARD => cast.pair = INTENSE,
            _ => {}
        }
        cast
    }

    pub fn of(track: Option<&str>, genre: Option<Genre>, bpm: f64) -> Cast {
        let mut h = DefaultHasher::new();
        track.unwrap_or("").hash(&mut h);
        let seed = h.finish();
        // Trance is mystical where it is bare, which is pink.
        let fits: Vec<Pair> = GENERAL
            .into_iter()
            .filter(|p| genre != Some(Genre::Trance) || p.has("pink"))
            .collect();
        Cast {
            bpm,
            genre,
            seed,
            pair: fits[(seed % fits.len() as u64) as usize],
        }
    }

    /// Whether it is a slow song, which nothing flashes for.
    pub fn is_slow(&self) -> bool {
        self.genre == Some(Genre::Rnb)
    }

    /// Its first of `colours`, else white.
    fn first_of(&self, colours: &[&'static str]) -> &'static str {
        let has = |c: &&&'static str| self.pair.has(c);
        colours.iter().find(has).copied().unwrap_or("white")
    }

    /// What a build comes in.
    pub fn rising(&self) -> &'static str {
        self.first_of(&["cyan", "blue"])
    }

    /// Whether red is one of its colours.
    pub fn is_red(&self) -> bool {
        self.pair.has("red")
    }

    /// Its two colours with white left out: one of them twice in a song of
    /// white and a colour.
    fn tints(&self) -> (&'static str, &'static str) {
        match (self.pair.a, self.pair.b) {
            ("white", b) => (b, b),
            (a, "white") => (a, a),
            both => both,
        }
    }

    /// The room at rest: one of its colours low, the other swelling softly
    /// through it; `traded`, the other way about.
    pub fn rest(&self, traded: bool) -> Look {
        let (a, b) = self.tints();
        let (glow, wave) = if traded { (b, a) } else { (a, b) };
        Look::Rest {
            glow,
            wave,
            over: crossing(4.0, self.bpm),
        }
    }

    /// A gentle section: the rolling wave where orange is one of its colours,
    /// else the slowest wave in its first.
    fn gentle(&self) -> Look {
        match self.pair.has("orange") {
            true => Look::Rolling { over: 8.0 },
            false => self.bounce(self.tints().0, 8.0),
        }
    }

    pub fn bounce(&self, colour: &'static str, over: f64) -> Look {
        Look::Bounce {
            colour,
            over: crossing(over, self.bpm),
        }
    }

    /// A quiet phase with a beat, on the way up.
    pub fn calm(&self) -> Look {
        match self.is_slow() {
            true => self.gentle(),
            false => self.bounce("white", 8.0),
        }
    }

    /// A verse going along: in white, or in a slow song in its own colour.
    pub fn verse(&self) -> Look {
        match self.is_slow() {
            true => self.bounce(self.tints().0, 8.0),
            false => self.bounce("white", 4.0),
        }
    }

    /// The beat alone, going along: for a repetitive beat, the spotlight or
    /// the bar flash at its slow step.
    pub fn groove(&self, p: &Part) -> Look {
        match (self.is_slow(), self.seed / 7 % 3) {
            (true, _) => self.gentle(),
            (_, 0) => self.flash(3, 4.0),
            (_, 1) => self.flash(2, 4.0),
            _ => self.spotlight(p),
        }
    }

    fn flash(&self, bars: u8, beats: f64) -> Look {
        Look::BarFlash {
            bars,
            step: step(beats, self.bpm),
        }
    }

    /// Whether its music is all beat.
    fn is_club(&self) -> bool {
        matches!(
            self.genre,
            Some(
                Genre::House
                    | Genre::Techno
                    | Genre::Disco
                    | Genre::HipHop
                    | Genre::Dubstep
                    | Genre::DrumAndBass
            )
        )
    }

    /// What a loud part that goes on turns to and back from.
    pub fn relief(&self) -> Look {
        self.bounce("white", 2.0)
    }

    /// A phase with no beat that is not dark: pink, the mystical colour, where
    /// it is one of the song's.
    pub fn bare(&self) -> Look {
        match self.pair.has("pink") {
            true => self.bounce("pink", 8.0),
            false => self.gentle(),
        }
    }

    /// A sung chorus.
    pub fn chorus(&self) -> Look {
        Look::Pulse(self.pair)
    }

    fn spotlight(&self, p: &Part) -> Look {
        Look::Spotlight {
            count: spots(p.busy),
            step: step(1.0, self.bpm),
            seed: self.seed,
        }
    }

    /// The look of a drop that is not the biggest: the bar flash at speed in
    /// music that is all beat, unless its grooves are bar flashes already;
    /// else the pulse.
    pub fn drop(&self, p: &Part) -> Look {
        if is_dark(p) && self.is_red() {
            return self.bounce("red", 2.0);
        }
        let slow = matches!(self.groove(p), Look::BarFlash { .. });
        match self.is_club() && !slow {
            true => self.flash(2 + (self.seed / 3 % 2) as u8, 1.0),
            false => self.chorus(),
        }
    }

    /// What the biggest drop turns into, once it has fallen: red with its
    /// other colour, else a wave in the colour that has arrived.
    pub fn peak(&self) -> Look {
        match self.is_red() {
            true => self.chorus(),
            false => self.bounce(self.first_of(&["blue", "cyan"]), 2.0),
        }
    }
}
