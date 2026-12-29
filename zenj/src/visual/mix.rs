//! What the room hears of the decks, band by band (§8): each playing deck's
//! track at its own beat, through its fader and the crossfader, its EQ and its
//! filter — so a blend moves the scenes with both tracks, and a bass cut takes
//! the bass out of them. The mixer is where a hand or ZenJ last left it
//! ([`crate::mixer`]).

use std::sync::Arc;

use super::playing::Playing;
use crate::control::{Band, Knob};
use crate::deck::Snapshot;
use crate::mixer::Mixer;
use crate::music::sound::Bands;

/// One playing deck's part of the mix.
#[derive(Debug, Clone)]
pub struct Part {
    playing: Arc<Playing>,
    /// Its beat less the beat of the deck on air.
    shift: f64,
    /// How much of each band the mixer lets through.
    through: Bands,
}

/// How much of each of deck `d`'s bands `mixer` lets through: an EQ knob
/// takes its band away below its middle, the filter the lows above its middle
/// and the highs below it.
fn through(mixer: &Mixer, d: u8) -> Bands {
    let at = |k: Knob| mixer.knob(k).unwrap_or(k.rest());
    let eq = |b: Band| (2.0 * at(Knob::Eq(d, b))).min(1.0);
    let (air, filter) = (mixer.air(d), 2.0 * at(Knob::Filter(d)) - 1.0);
    Bands {
        low: air * eq(Band::Low) * (1.0 - filter.max(0.0)),
        mid: air * eq(Band::Mid),
        high: air * eq(Band::High) * (1.0 + filter.min(0.0)),
    }
}

/// The playing decks' parts, those whose track's sound is known; none when
/// nothing is on air or no sound is.
pub fn parts(snap: &Snapshot, mixer: &Mixer, playing: &[Arc<Playing>]) -> Vec<Part> {
    let Some(air) = snap.on_air().and_then(|d| d.beat) else {
        return Vec::new();
    };
    snap.decks
        .iter()
        .filter(|d| d.playing)
        .filter_map(|d| {
            let track = d.track.as_ref()?;
            let heard = |p: &&Arc<Playing>| p.track == *track && !p.sound.is_empty();
            Some(Part {
                playing: playing.iter().find(heard)?.clone(),
                shift: d.beat? - air,
                through: through(mixer, d.number),
            })
        })
        .collect()
}

/// The mix at `beat` of the deck on air, each band within `0..=1`.
pub fn at(parts: &[Part], beat: f64) -> Bands {
    let mut all = Bands::default();
    for p in parts {
        let b = p.playing.sound.bands(beat + p.shift);
        all.low += b.low * p.through.low;
        all.mid += b.mid * p.through.mid;
        all.high += b.high * p.through.high;
    }
    Bands {
        low: all.low.min(1.0),
        mid: all.mid.min(1.0),
        high: all.high.min(1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;
    use crate::music::sound::{BeatSound, Sound};
    use crate::music::TrackId;
    use crate::visual::moment::Feel;

    fn deck(number: u8, track: &str, beat: f64) -> Deck {
        Deck {
            number,
            loaded: true,
            song: None,
            track: Some(TrackId(track.into())),
            bpm: 128.0,
            position_ms: 0.0,
            beat: Some(beat),
            playing: true,
            looping: None,
            lamps: Lamps::default(),
        }
    }

    /// A track of eight beats, its bass on the first four alone.
    fn track(name: &str) -> Arc<Playing> {
        let beat = |low| BeatSound {
            low,
            mid: 100,
            high: 100,
            held: 100,
        };
        let beats = [100, 100, 100, 100, 0, 0, 0, 0].map(beat).to_vec();
        Arc::new(Playing {
            picked: None,
            track: TrackId(name.into()),
            sound: Sound::from_beats(beats),
            feel: Feel::default(),
        })
    }

    fn bands(low: f32, mid: f32, high: f32) -> Bands {
        Bands { low, mid, high }
    }

    /// **A blend is both tracks, each at its own beat, as the mixer lets them
    /// through**: the faders, a bass cut and a filter each take their part.
    #[test]
    fn a_blend_is_both_tracks_through_the_mixer() {
        let snap = Snapshot {
            decks: vec![deck(1, "a", 4.0), deck(2, "b", 0.0)],
            master: Some(1),
            blind: None,
        };
        let known = [track("a"), track("b")];
        let mut m = Mixer::default();
        m.moved(Knob::Fader(2), 0.0);
        let mix = |m: &Mixer| at(&parts(&snap, m, &known), 4.0);
        assert_eq!(mix(&m), bands(0.0, 1.0, 1.0), "deck 1 alone, past its bass");
        m.moved(Knob::Fader(1), 0.5);
        m.moved(Knob::Fader(2), 0.25);
        assert_eq!(mix(&m), bands(0.25, 0.75, 0.75), "deck 2 on its first beat");
        m.moved(Knob::Eq(2, Band::Low), 0.0);
        assert_eq!(mix(&m), bands(0.0, 0.75, 0.75), "its bass cut");
        m.moved(Knob::Filter(1), 0.0);
        assert_eq!(mix(&m), bands(0.0, 0.75, 0.25), "deck 1's highs filtered");
    }

    /// **With nothing on air, or no sound known, there is no mix.**
    #[test]
    fn nothing_known_is_no_mix() {
        let mut snap = Snapshot {
            decks: vec![deck(1, "a", 4.0)],
            master: Some(1),
            blind: None,
        };
        assert!(parts(&snap, &Mixer::default(), &[]).is_empty());
        snap.decks[0].playing = false;
        assert!(parts(&snap, &Mixer::default(), &[track("a")]).is_empty());
    }
}
