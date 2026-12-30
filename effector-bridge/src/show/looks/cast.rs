//! What one song is lit with: chosen once, from its genre, its sound and its
//! name, and kept to its end, so a phase that comes back looks as it did.

use std::hash::{DefaultHasher, Hash, Hasher};

use super::look::Look;
use super::phases::Part;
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
    /// Its pulse's two colours.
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

impl Cast {
    pub fn of(track: Option<&str>, genre: Option<Genre>, bpm: f64) -> Cast {
        let mut h = DefaultHasher::new();
        track.unwrap_or("").hash(&mut h);
        let seed = h.finish();
        Cast {
            bpm,
            genre,
            seed,
            pair: GENERAL[(seed % GENERAL.len() as u64) as usize],
        }
    }

    /// Whether it is a slow song, which nothing flashes for.
    pub fn is_slow(&self) -> bool {
        self.genre == Some(Genre::Rnb)
    }

    /// Whether it is music that floats: long, wide and mystical when bare.
    fn floats(&self) -> bool {
        self.genre == Some(Genre::Trance)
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
            true => Look::Rolling { over: 8.0 },
            false => self.bounce("white", 8.0),
        }
    }

    /// A verse going along.
    pub fn verse(&self) -> Look {
        self.bounce("white", if self.is_slow() { 8.0 } else { 4.0 })
    }

    /// The beat alone, going along: for a repetitive beat, the spotlight or
    /// the bar flash at its slow step.
    pub fn groove(&self, p: &Part) -> Look {
        match (self.is_slow(), self.seed / 7 % 3) {
            (true, _) => Look::Rolling { over: 8.0 },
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

    /// A phase with no beat that is not dark.
    pub fn bare(&self) -> Look {
        match self.floats() {
            true => self.bounce("pink", 8.0),
            false => Look::Rolling { over: 8.0 },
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
        if p.dark >= DARK * p.beats {
            return self.bounce("red", 2.0);
        }
        let slow = matches!(self.groove(p), Look::BarFlash { .. });
        match self.is_club() && !slow {
            true => self.flash(2 + (self.seed / 3 % 2) as u8, 1.0),
            false => self.chorus(),
        }
    }

    /// What the biggest drop turns into, once it has fallen.
    pub fn peak(&self, p: &Part) -> Look {
        if p.dark >= DARK * p.beats {
            return Look::Pulse(ANGER);
        }
        match self.genre {
            Some(Genre::Trance | Genre::Pop | Genre::Dance) | None => self.bounce("blue", 2.0),
            _ if p.energy >= HARD => Look::Pulse(INTENSE),
            _ => self.chorus(),
        }
    }
}
