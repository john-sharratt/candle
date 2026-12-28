//! The moments of a track, for the lights (`docs/house_lights.md` §6.9): each
//! phrase cut where what it sounds like changes — a voice comes in, the beat
//! drops out from under it — so the house has a look for each. A phrase map
//! says where a breakdown is; the sound says whether it is sung, and whether
//! anything in it can be danced to.
//!
//! A build and an outro are left whole: a build's look is timed to end with
//! it, and an outro hands the room back.

use crate::music::sound::Bands;
use crate::music::{Phrase, PhraseKind, Profile};

/// How many beats are listened to at once: four bars, the least a look is
/// worth changing for.
const WINDOW: u32 = 16;
/// The share of the track's fullest bass that is a beat still going.
const BEAT: f32 = 0.35;
/// The share of the track's fullest bass a dark drop has, at least.
const HEAVY: f32 = 0.85;
/// The share of the track's fullest highs a dark drop has, at most.
const DULL: f32 = 0.45;

/// A stretch of a phrase that is one thing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Moment {
    /// What the lights call it, over what they call its phrase.
    pub kind: Option<&'static str>,
    pub start: u32,
    pub end: u32,
}

/// What `from..to` of `p` is, in a phrase of `phrase`.
fn hear(p: &Profile, phrase: PhraseKind, from: u32, to: u32) -> Option<&'static str> {
    let n = (to - from).max(1) as f32;
    let mean = |f: fn(Bands) -> f32| {
        (from..to)
            .map(|b| f(p.sound.bands(f64::from(b))))
            .sum::<f32>()
            / n
    };
    let (low, high) = (mean(|b| b.low), mean(|b| b.high));
    let sung = (from..to).filter(|b| p.sound.sings(*b)).count() as f32 >= n / 2.0;
    match (low >= BEAT, sung) {
        (false, true) => Some("acapella"),
        (false, false) => Some("still"),
        (true, true) if phrase == PhraseKind::Chorus => Some("chorus"),
        (true, true) => Some("vocal"),
        (true, false) => {
            (phrase == PhraseKind::Chorus && low >= HEAVY && high <= DULL).then_some("dark")
        }
    }
}

/// `phrase` of `p` as its moments, in order and with nothing between them.
pub fn moments(p: &Profile, phrase: &Phrase) -> Vec<Moment> {
    let whole = Moment {
        kind: None,
        start: phrase.start,
        end: phrase.end,
    };
    if p.sound.is_empty() || matches!(phrase.kind, PhraseKind::Up | PhraseKind::Outro) {
        return vec![whole];
    }
    let mut out: Vec<Moment> = Vec::new();
    let mut from = phrase.start;
    while from < phrase.end {
        // What is left over short of a window goes with the last one.
        let to = match phrase.end - from {
            left if left < 2 * WINDOW => phrase.end,
            _ => from + WINDOW,
        };
        let kind = hear(p, phrase.kind, from, to);
        match out.last_mut() {
            Some(m) if m.kind == kind => m.end = to,
            _ => out.push(Moment {
                kind,
                start: from,
                end: to,
            }),
        }
        from = to;
    }
    if out.is_empty() {
        out.push(whole);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::sound::{BeatSound, Sound};
    use crate::music::track::fixture::club;

    /// A track of 128 beats: the beat, a voice over it, the voice alone, and
    /// nothing but strings.
    fn sung() -> Profile {
        let beat = |low, high| BeatSound {
            low,
            mid: 80,
            high,
            held: 60,
        };
        let beats = (0..128).map(|b| beat(if b < 64 { 100 } else { 5 }, 80));
        let mut p = club("a", 128.0, "8A", 1.0);
        p.sound = Sound::from_beats(beats.collect());
        p.sound.voice = vec![(32, 96)];
        p
    }

    fn of(p: &Profile, kind: PhraseKind) -> Vec<(Option<&'static str>, u32, u32)> {
        let phrase = Phrase {
            kind,
            start: 0,
            end: 128,
        };
        moments(p, &phrase)
            .iter()
            .map(|m| (m.kind, m.start, m.end))
            .collect()
    }

    /// **A phrase is cut where the voice comes and the beat goes.**
    #[test]
    fn a_phrase_is_cut_where_the_sound_changes() {
        assert_eq!(
            of(&sung(), PhraseKind::Down),
            [
                (None, 0, 32),
                (Some("vocal"), 32, 64),
                (Some("acapella"), 64, 96),
                (Some("still"), 96, 128)
            ]
        );
        assert_eq!(of(&sung(), PhraseKind::Chorus)[1].0, Some("chorus"));
    }

    /// **A build is one thing, and so is a track nobody has heard.**
    #[test]
    fn a_build_is_left_whole() {
        assert_eq!(of(&sung(), PhraseKind::Up), [(None, 0, 128)]);
        let mut p = sung();
        p.sound = Sound::default();
        assert_eq!(of(&p, PhraseKind::Down), [(None, 0, 128)]);
    }

    /// **A chorus of bass with nothing bright over it is a dark drop.**
    #[test]
    fn a_chorus_of_bass_alone_is_dark() {
        let mut p = sung();
        let beats = (0..256).map(|b| BeatSound {
            low: 100,
            mid: 40,
            high: if b < 128 { 10 } else { 100 },
            held: 20,
        });
        p.sound = Sound::from_beats(beats.collect());
        assert_eq!(of(&p, PhraseKind::Chorus), [(Some("dark"), 0, 128)]);
        assert_eq!(of(&p, PhraseKind::Bridge), [(None, 0, 128)]);
    }
}
