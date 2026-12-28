//! The bass tease: a long blend whose bass is lent to the next for two bars,
//! taken back for two, and given for good on the phrase.

use super::traits::bass;
use super::Offer;
use crate::brain::transition::{blended, keys_together, set, Enter, Pair};
use crate::control::{Band, Knob};
use crate::plan::{Step, Style};

/// The shortest blend it fits in, in beats: 16 bars.
const LONG: u32 = 64;
/// How long before the bass changes hands it is lent, and for how long.
pub const LENT: u32 = 16;
const LENT_FOR: u32 = 8;
/// The least of its bass each must have there, as a share of its fullest.
const BASS: f32 = 0.5;
/// The most the two tempos may differ.
const TEMPO: f32 = 0.06;

pub fn offer(pair: &Pair<'_>) -> Option<Offer> {
    let (a, b) = (pair.from, pair.to);
    let gap = (b.grid.bpm / a.grid.bpm - 1.0).abs();
    let keys = keys_together(a.key?, b.key?)?;
    if !pair.early || gap > TEMPO {
        return None;
    }
    let (lay, entry) = blended(pair);
    let start = lay.start;
    if lay.len < LONG {
        return None;
    }
    let lent = lay.swap.checked_sub(LENT)?;
    // Each one's bass over the beats it is lent on, the next's where its loop
    // has it then.
    let old = bass(a, start + lent, LENT_FOR)?;
    let new: Option<f32> = (lent..lent + LENT_FOR)
        .map(|x| bass(b, entry.plays(x), 1))
        .sum();
    let new = new? / LENT_FOR as f32;
    if old < BASS || new < BASS {
        return None;
    }
    // A voice over it takes the ear off the bass.
    let sung = (lent..lent + LENT)
        .filter(|x| a.sound.sings(start + x))
        .count();
    let clear = 1.0 - sung as f32 / LENT as f32;
    Some(Offer {
        style: Style::BassTease,
        fit: (0.3 * old + 0.3 * new + 0.2 * keys + 0.2 * clear) * (1.0 - gap / TEMPO / 2.0),
        lay,
        enter: Enter::Looped(entry),
        why: "the bass lent to the next, taken back, then given".into(),
    })
}

/// The steps it adds to a blend from beat `s` of the playing song whose bass
/// changes hands `half` beats in.
pub fn steps(pair: &Pair<'_>, s: f64, half: f64) -> Vec<Step> {
    let low = |x: f64, deck: u8, to: f32| set(x, Knob::Eq(deck, Band::Low), to);
    let lent = s + half - f64::from(LENT);
    let back = lent + f64::from(LENT_FOR);
    vec![
        low(lent, pair.from_deck, 0.0),
        low(lent, pair.to_deck, 0.5),
        low(back, pair.to_deck, 0.0),
        low(back, pair.from_deck, 0.5),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::fixture::{dropper, pair};
    use super::*;
    use crate::brain::transition::build;
    use crate::plan::Move;

    /// **The bass goes over, comes back and goes over for good**, never up on
    /// both.
    #[test]
    fn the_bass_is_lent_and_taken_back() {
        let (a, mut b) = (dropper("a", 128.0, "8A"), dropper("b", 128.0, "8A"));
        for x in &mut b.sound.beats {
            x.low = 100;
        }
        let p = pair(&a, &b);
        let o = offer(&p).unwrap();
        assert_eq!((o.lay.start, o.lay.swap, o.lay.len), (320, 64, 128));
        let plan = build(&p, o.style, o.why, o.lay, &o.enter);
        let bass = |deck| -> Vec<(f64, f32)> {
            let on = |x: &Step| match x.act {
                Move::Set { knob, to } if knob == Knob::Eq(deck, Band::Low) => {
                    Some((x.at - 320.0, to))
                }
                _ => None,
            };
            plan.steps.iter().filter_map(on).collect()
        };
        assert_eq!(
            bass(2),
            [(-16.0, 0.0), (48.0, 0.5), (56.0, 0.0), (64.0, 0.5)]
        );
        assert_eq!(
            bass(1),
            [(48.0, 0.0), (56.0, 0.5), (64.0, 0.0), (128.0, 0.5)]
        );
    }

    /// **Not where the next has no bass to be lent.**
    #[test]
    fn a_next_with_no_bass_is_not_offered() {
        let a = dropper("a", 128.0, "8A");
        let mut b = dropper("b", 128.0, "8A");
        for x in &mut b.sound.beats {
            x.low = 0;
        }
        assert_eq!(offer(&pair(&a, &b)), None);
    }
}
