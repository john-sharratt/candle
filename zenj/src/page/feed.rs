//! What the page is drawn from (§14.1): the decks with the mixer as it
//! stands, and the music — the beat, the section it is in, the key's colours
//! and how strong each band is over the beats to come. The browser runs its
//! own beat clock between messages and draws its patterns from these, so a
//! message late by a beat or two is not seen.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use serde::Serialize;

use crate::control::{Band, Knob};
use crate::deck::Snapshot;
use crate::live::{DeckView, Live};
use crate::mixer::Mixer;
use crate::music::sound::Bands;
use crate::music::{PhraseKind, TrackId};
use crate::visual::mix;
use crate::visual::moment::{moment, Section};
use crate::visual::playing::Playing;

/// How many beats ahead the bands are told.
const AHEAD: u32 = 16;

/// A deck as the page draws it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DeckNow {
    #[serde(flatten)]
    pub deck: DeckView,
    /// Which song is on it, as [`seed`] counts it: its waveform is asked for
    /// again when this changes.
    pub song: Option<u32>,
    /// Its fader, its EQ and its filter, `0..=1`.
    pub fader: f32,
    pub high: f32,
    pub mid: f32,
    pub low: f32,
    pub filter: f32,
}

/// The music as the patterns are drawn from it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Music {
    pub beat: f64,
    pub bpm: f64,
    pub kind: PhraseKind,
    /// How hard the section hits, `0..=1`.
    pub strength: f32,
    /// Beats since the section began, and until it ends when that is known.
    pub into: f64,
    pub left: Option<f64>,
    /// The key's colours, as hues in degrees.
    pub hues: Option<[f64; 3]>,
    /// The song and its section, as a number the patterns are chosen by.
    pub seed: u32,
    /// Low, mid and high on this beat and each of the next, `0..=1`.
    pub bands: Vec<[f32; 3]>,
}

/// A track as a number, the same each time.
pub fn seed(t: &TrackId) -> u32 {
    let mut h = DefaultHasher::new();
    t.0.hash(&mut h);
    h.finish() as u32
}

fn places(x: f32) -> f32 {
    (x * 100.0).round() / 100.0
}

pub fn decks(live: &Live, snap: &Snapshot, mixer: &Mixer) -> Vec<DeckNow> {
    let at = |k: Knob| places(mixer.knob(k).unwrap_or(k.rest()));
    let now = |d: &DeckView| {
        let n = d.number;
        let read = snap.deck(n);
        let mut deck = d.clone();
        // The reader's own, half a second fresher than the live view's.
        if let Some(r) = read {
            (deck.position_ms, deck.beat, deck.bpm) = (r.position_ms, r.beat, r.bpm);
        }
        DeckNow {
            deck,
            song: read.and_then(|r| r.track.as_ref()).map(seed),
            fader: places(mixer.knob(Knob::Fader(n)).unwrap_or(1.0)),
            high: at(Knob::Eq(n, Band::High)),
            mid: at(Knob::Eq(n, Band::Mid)),
            low: at(Knob::Eq(n, Band::Low)),
            filter: at(Knob::Filter(n)),
        }
    };
    live.decks.iter().map(now).collect()
}

/// The music on air in `snap`; none when nothing plays that has a beat.
pub fn music(snap: &Snapshot, mixer: &Mixer, playing: &[Arc<Playing>]) -> Option<Music> {
    let led = mixer.led(snap);
    let air = led.on_air()?;
    let beat = air.beat?;
    let track = playing
        .iter()
        .find(|p| Some(&p.track) == air.track.as_ref());
    let m = moment(track.map(Arc::as_ref), beat);
    let parts = mix::parts(&led, mixer, playing);
    let band = |i: u32| {
        let Bands { low, mid, high } = mix::at(&parts, beat.floor() + f64::from(i));
        [places(low), places(mid), places(high)]
    };
    let song = air.track.as_ref().map_or(0, seed);
    Some(Music {
        beat,
        bpm: f64::from(air.bpm),
        kind: m.kind,
        strength: places(m.strength),
        into: m.into,
        left: m.left.is_finite().then_some(m.left),
        hues: m.palette.map(|p| [p.a, p.b, p.c]),
        seed: song.wrapping_add(m.section as u32),
        bands: match parts.is_empty() {
            true => Vec::new(),
            false => (0..AHEAD).map(band).collect(),
        },
    })
}

/// A song's waveform, a beat a column, and its sections.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Wave {
    pub song: u32,
    /// Low, mid and high of each beat, `0..=1` of the song's fullest.
    pub beats: Vec<[f32; 3]>,
    pub sections: Vec<Stretch>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Stretch {
    pub kind: PhraseKind,
    pub start: u32,
    pub end: u32,
}

pub fn wave(p: &Playing) -> Wave {
    let of = |i: usize| {
        let Bands { low, mid, high } = p.sound.bands(i as f64);
        [places(low), places(mid), places(high)]
    };
    let stretch = |s: &Section| Stretch {
        kind: s.kind,
        start: s.start,
        end: s.end,
    };
    Wave {
        song: seed(&p.track),
        beats: (0..p.sound.beats.len()).map(of).collect(),
        sections: p.feel.sections.iter().map(stretch).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;
    use crate::music::sound::{BeatSound, Sound};
    use crate::music::track::fixture::club;

    fn on_air(beat: f64) -> Snapshot {
        Snapshot {
            decks: vec![Deck {
                number: 1,
                loaded: true,
                track: Some(TrackId("a".into())),
                song: None,
                bpm: 128.0,
                position_ms: 1_000.0,
                beat: Some(beat),
                playing: true,
                looping: None,
                lamps: Lamps::default(),
            }],
            master: Some(1),
            blind: None,
        }
    }

    fn track() -> Arc<Playing> {
        let mut p = club("a", 128.0, "8A", 0.6);
        let beat = |low| BeatSound {
            low,
            mid: 100,
            high: 50,
            held: 100,
        };
        p.sound = Sound::from_beats((0..64).map(|b| beat(if b < 8 { 0 } else { 200 })).collect());
        Arc::new(Playing::of(p))
    }

    /// **The music is the deck on air's: its beat, its section, and its bands
    /// ahead** — the bass that comes in on beat 8 is told from beat 6.
    #[test]
    fn the_music_is_told_ahead() {
        let m = music(&on_air(6.5), &Mixer::default(), &[track()]).unwrap();
        assert_eq!((m.beat, m.bpm, m.bands.len()), (6.5, 128.0, 16));
        let lows: Vec<f32> = m.bands.iter().take(4).map(|b| b[0]).collect();
        assert_eq!(lows, [0.0, 0.0, 1.0, 1.0]);
        assert!(m.hues.is_some());
        let blind = Snapshot::blind("nothing read");
        assert_eq!(music(&blind, &Mixer::default(), &[]), None);
        let unknown = music(&on_air(6.5), &Mixer::default(), &[]).unwrap();
        assert!(unknown.bands.is_empty() && unknown.hues.is_none());
    }

    /// **A deck is drawn with its knobs where they stand**: its fader up and
    /// the rest at rest until somebody moves them.
    #[test]
    fn a_deck_has_its_knobs() {
        let live = Live {
            decks: vec![DeckView {
                number: 1,
                ..DeckView::default()
            }],
            ..Live::default()
        };
        let mut mixer = Mixer::default();
        mixer.moved(Knob::Eq(1, Band::Low), 0.0);
        let d = &decks(&live, &on_air(3.0), &mixer)[0];
        assert_eq!((d.fader, d.high, d.low, d.filter), (1.0, 0.5, 0.0, 0.5));
        assert_eq!((d.deck.beat, d.deck.position_ms), (Some(3.0), 1_000.0));
        assert_eq!(d.song, Some(seed(&TrackId("a".into()))));
        assert_eq!(wave(&track()).beats.len(), 64);
    }
}
