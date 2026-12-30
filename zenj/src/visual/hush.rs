//! The black before a drop (§8): where a track's beat stops for two bars or
//! more and a chorus lands with the bass, the screens fade quickly to black
//! and are all back on the drop's first beat. Found from the track's own
//! sound, beat by beat, and scripted for no song. It is for the pause a room
//! holds its breath in, so a track has one at most, before the hardest of its
//! drops.

use std::sync::Arc;

use super::moment::Feel;
use super::playing::Playing;
use crate::deck::Snapshot;
use crate::mixer::Mixer;
use crate::music::sound::Sound;
use crate::music::PhraseKind;

/// The share of a track's fullest bass under which a beat has no beat in it.
const STILL: f32 = 0.35;
/// How many beats of that are a pause.
const PAUSE: usize = 8;
/// How long the fade takes, and the black after it, in beats.
const FADES: f64 = 2.0;
const BLACK: f64 = 2.0;
/// The least of it a drop lands with, over its first bar.
const LANDS: f32 = 0.6;
/// How hard a chorus hits for the screens to be put out before it.
const HITS: f32 = 0.6;
/// How much a track drives for it: a soft song's chorus is no drop.
const DRIVES: f32 = 0.75;
/// How much of a deck the room hears for its beat to go on through the black.
const HEARD: f32 = 0.1;

/// One black, in beats of its track.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hush {
    /// Where the fade begins, where it is black, and the drop.
    pub from: f64,
    pub black: f64,
    pub drop: f64,
}

impl Hush {
    /// How dark it is at `beat`, `0..=1`.
    pub fn dark(&self, beat: f64) -> f32 {
        match beat {
            b if b < self.from || b >= self.drop => 0.0,
            b if b >= self.black => 1.0,
            b => ((b - self.from) / (self.black - self.from)) as f32,
        }
    }

    /// The one before `drop`.
    fn before(drop: u32) -> Hush {
        let drop = f64::from(drop);
        Hush {
            from: drop - BLACK - FADES,
            black: drop - BLACK,
            drop,
        }
    }
}

/// The black of a track that feels like `feel` and sounds like `sound`: before
/// the hardest of its drops that a pause comes before, the first of two as
/// hard; none when it has no such drop.
pub fn hush(feel: &Feel, sound: &Sound) -> Option<Hush> {
    if feel.drive() < DRIVES || sound.is_empty() {
        return None;
    }
    let low = |b: u32| sound.bands(f64::from(b)).low;
    let lands = |b: u32| (b..b + 4).map(low).sum::<f32>() / 4.0 >= LANDS;
    let paused = |b: u32| {
        let still = (0..b).rev().take_while(|b| low(*b) < STILL);
        still.take(PAUSE).count() == PAUSE
    };
    feel.sections
        .iter()
        .rev()
        .filter(|s| s.kind == PhraseKind::Chorus && s.strength >= HITS)
        .filter(|s| lands(s.start) && paused(s.start))
        .max_by(|a, b| a.strength.total_cmp(&b.strength))
        .map(|s| Hush::before(s.start))
}

/// How dark the screens are at `beat` of the track on air, `0..=1`: not at all
/// while the deck loops, for the pause would come round again, nor while the
/// room hears another deck, whose beat goes on, nor where what is picked for
/// the song says not to be.
pub fn dark(snap: &Snapshot, mixer: &Mixer, playing: &[Arc<Playing>], beat: f64) -> f32 {
    on_air(snap, mixer, playing).map_or(0.0, |h| h.dark(beat))
}

/// The black of the track on air, when the room hears it alone.
fn on_air(snap: &Snapshot, mixer: &Mixer, playing: &[Arc<Playing>]) -> Option<Hush> {
    let air = snap.on_air().filter(|d| d.looping.is_none())?;
    let others = snap.decks.iter().filter(|d| d.number != air.number);
    if others
        .filter(|d| d.playing)
        .any(|d| mixer.air(d.number) > HEARD)
    {
        return None;
    }
    let track = playing
        .iter()
        .find(|p| Some(&p.track) == air.track.as_ref())?;
    if track.picked.as_ref().is_some_and(|p| !p.black) {
        return None;
    }
    hush(&track.feel, &track.sound)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;
    use crate::deck::{Deck, Looping};
    use crate::music::sound::BeatSound;
    use crate::music::track::fixture::club;
    use crate::visual::picked::Picked;

    /// A club track of 256 beats, its choruses on 64 and 160, with no bass in
    /// the `still` beats before each.
    fn track(energy: f32, still: u32) -> Playing {
        let mut p = club("a", 120.0, "8A", energy);
        let beats = (0..256).map(|b: u32| {
            let quiet = [64, 160].iter().any(|d| (d - still..*d).contains(&b));
            BeatSound {
                low: if quiet { 5 } else { 100 },
                mid: 80,
                high: 60,
                held: 40,
            }
        });
        p.sound = Sound::from_beats(beats.collect());
        Playing::of(p)
    }

    fn of(p: &Playing) -> Option<(f64, f64, f64)> {
        hush(&p.feel, &p.sound).map(|h| (h.from, h.black, h.drop))
    }

    /// **The screens go black where the beat stops before a drop**: half a bar
    /// of fade and half of black, once in the track, before its hardest drop;
    /// and never where the pause is short of two bars or the song a soft one.
    #[test]
    fn a_drop_after_a_pause_has_its_black() {
        assert_eq!(of(&track(1.0, 8)), Some((60.0, 62.0, 64.0)));
        let mut harder = track(1.0, 8);
        harder.feel.sections[2].strength = 0.7;
        assert_eq!(of(&harder), Some((156.0, 158.0, 160.0)));
        assert_eq!(of(&track(1.0, 7)), None);
        assert_eq!(of(&track(0.4, 8)), None);
    }

    /// **It fades, is black, and is all back on the drop.**
    #[test]
    fn it_fades_and_snaps_back() {
        let h = Hush::before(64);
        let at = [59.9, 60.0, 61.0, 62.0, 63.99, 64.0].map(|b| h.dark(b));
        assert_eq!(at, [0.0, 0.0, 0.5, 1.0, 1.0, 0.0]);
    }

    fn deck(number: u8, playing: bool) -> Deck {
        Deck {
            number,
            loaded: true,
            song: None,
            track: Some(club("a", 120.0, "8A", 1.0).id),
            bpm: 120.0,
            position_ms: 0.0,
            beat: Some(50.0),
            playing,
            looping: None,
            lamps: Lamps::default(),
        }
    }

    /// **None while the deck loops or another is heard.**
    #[test]
    fn a_loop_and_a_blend_have_none() {
        let tracks = [Arc::new(track(1.0, 8))];
        let snap = |one: Deck, two: bool| Snapshot {
            decks: vec![one, deck(2, two)],
            master: Some(1),
            blind: None,
        };
        let mixer = Mixer::default();
        let at = |s: &Snapshot| [61.0, 63.0, 64.0].map(|b| dark(s, &mixer, &tracks, b));
        assert_eq!(at(&snap(deck(1, true), false)), [0.5, 1.0, 0.0]);
        assert_eq!(at(&snap(deck(1, true), true)), [0.0; 3], "a blend");
        let mut looping = deck(1, true);
        looping.looping = Some(Looping {
            length_ms: 2_000.0,
            for_ms: 0.0,
        });
        assert_eq!(at(&snap(looping, false)), [0.0; 3]);
        let mut no = track(1.0, 8);
        no.picked = Some(Picked {
            scenes: [].into(),
            black: false,
            why: String::new(),
        });
        let alone = snap(deck(1, true), false);
        assert_eq!(dark(&alone, &mixer, &[Arc::new(no)], 63.0), 0.0);
    }
}
