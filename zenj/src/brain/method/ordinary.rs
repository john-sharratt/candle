//! The ordinary methods, one of which can mix any pair: each scored on the two
//! songs, the best taken.

use crate::brain::transition::{blendable, tempo_gap, Pair, NUDGED, TEMPO_RIDE};
use crate::music::PhraseKind;
use crate::plan::Style;

/// The most an ordinary method scores: a blend of one key and one tempo.
pub const BEST: f32 = 0.8;
/// The next's drums under a melody they share no key with.
const DRUMS: f32 = 0.4;
/// A cut into a song that comes in far higher.
const CUT: f32 = 0.75;
/// An echo where nothing can be laid together, and where something can.
const ECHO: f32 = 0.55;
const ECHO_SPARE: f32 = 0.2;
/// A sweep mixes anything.
const SWEEP: f32 = 0.1;
/// The energy rise a cut is made for.
const ENERGY_CUT: f32 = 0.25;
/// What two keys are worth when one is not known.
const UNKNOWN: f32 = 0.8;

type Scored = (Style, f32, String);

/// The best of them for `pair`, its score and why.
pub fn best(pair: &Pair<'_>) -> Scored {
    let mut best = sweep(pair);
    if blendable(pair, tempo_gap(pair.from.grid.bpm, pair.to.grid.bpm)) {
        let laid = [echo(pair), cut(pair), drums(pair)];
        for s in laid.into_iter().chain(blend(pair)) {
            if s.1 >= best.1 {
                best = s;
            }
        }
    }
    best
}

/// Whether there is an outro or an intro to lay together, or no phrases to
/// say.
fn room(pair: &Pair<'_>) -> bool {
    let (a, b) = (pair.from, pair.to);
    let outro = a.phrases.iter().any(|p| p.kind == PhraseKind::Outro);
    let intro = b
        .phrases
        .first()
        .is_some_and(|p| p.kind == PhraseKind::Intro);
    a.phrases.is_empty() || outro || intro
}

/// How near `pair`'s rise is to what a cut is made for, `0..=1`: little until
/// it nearly is.
fn rise(pair: &Pair<'_>) -> f32 {
    ((pair.to.energy - pair.from.energy) / ENERGY_CUT)
        .clamp(0.0, 1.0)
        .powi(4)
}

fn blend(pair: &Pair<'_>) -> Option<Scored> {
    let (a, b) = (pair.from, pair.to);
    let (key, why) = match (a.key, b.key) {
        (Some(x), Some(y)) if x.fit(y).mixes() => {
            let keys = format!("{:?}", x.fit(y)).to_lowercase();
            (x.fit(y).score(), format!("outro over intro ({keys} keys)"))
        }
        (Some(x), Some(y)) => {
            let by = x.nudge(y)?;
            let way = match by > 0 {
                true => "up",
                false => "down",
            };
            let is = y.shifted(by);
            (
                NUDGED,
                format!("{x} → {y} clash: brought in a semitone {way}, in {is}"),
            )
        }
        _ => (UNKNOWN, "outro over intro".to_string()),
    };
    let tempo = (1.0 - tempo_gap(a.grid.bpm, b.grid.bpm) / TEMPO_RIDE).max(0.0);
    let laid = match room(pair) {
        true => 1.0,
        false => 0.6,
    };
    // A song that comes in far higher is wasted on a slow blend.
    let slow = 1.0 - 0.5 * rise(pair);
    let fit = BEST * (0.6 * key + 0.4 * tempo) * laid * slow;
    Some((Style::Blend, fit, why))
}

fn drums(pair: &Pair<'_>) -> Scored {
    let fit = match room(pair) {
        true => DRUMS,
        false => 0.6 * DRUMS,
    };
    let why = match (pair.from.key, pair.to.key) {
        (Some(x), Some(y)) if !x.fit(y).mixes() => {
            format!("{x} → {y} clash: its drums first, its melody once the other is gone")
        }
        _ => "its drums first, its melody once the other is gone".into(),
    };
    (Style::Drums, fit, why)
}

fn cut(pair: &Pair<'_>) -> Scored {
    let lift = pair.to.energy - pair.from.energy;
    let why = format!("a lift of {lift:.2}: cut in on the phrase");
    (Style::Cut, CUT * rise(pair), why)
}

fn echo(pair: &Pair<'_>) -> Scored {
    match room(pair) {
        true => (Style::EchoOut, ECHO_SPARE, "echo out".into()),
        false => (
            Style::EchoOut,
            ECHO,
            "no outro and no intro to lay together: echo out".into(),
        ),
    }
}

fn sweep(pair: &Pair<'_>) -> Scored {
    let (a, b) = (pair.from.grid.bpm, pair.to.grid.bpm);
    (
        Style::FilterSweep,
        SWEEP,
        format!("{a:.0} → {b:.0} BPM is too far to blend: filter out, then in"),
    )
}

#[cfg(test)]
mod tests {
    use super::super::fixture::pair;
    use super::*;
    use crate::music::track::fixture::club;

    /// **The better the keys and the tempos sit, the more a blend is worth**,
    /// and one of one key and tempo the most any ordinary method is.
    #[test]
    fn a_blend_is_worth_what_the_pair_is() {
        let score = |bpm, key| {
            let (a, b) = (club("a", 128.0, "8A", 0.6), club("b", bpm, key, 0.6));
            let (style, s, _) = best(&pair(&a, &b));
            assert_eq!(style, Style::Blend);
            s
        };
        assert_eq!(score(128.0, "8A"), BEST);
        assert!(score(128.0, "9A") > score(122.0, "9A"));
        assert!(score(128.0, "8A") > score(128.0, "3A"));
    }

    /// **A song far higher is cut to; keys that clash go in on the drums.**
    #[test]
    fn a_lift_is_cut_and_a_clash_drummed() {
        let style = |key, energy| {
            let (a, b) = (club("a", 128.0, "8A", 0.5), club("b", 128.0, key, energy));
            best(&pair(&a, &b)).0
        };
        assert_eq!(style("8A", 0.8), Style::Cut);
        assert_eq!(style("8A", 0.7), Style::Blend);
        assert_eq!(style("11A", 0.5), Style::Drums);
    }
}
