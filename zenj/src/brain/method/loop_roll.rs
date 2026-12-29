//! The loop roll: a bar of the playing song's last four held, halved to two
//! beats and then one, thinned by the filter as it goes, and the next let in
//! on its drop.

use super::traits::{bass, first_drop, on_phrase};
use super::{Offer, UNHEARD};
use crate::brain::transition::{at, out_at, played, ramp, set, Enter, Lay, Pair, LEAD};
use crate::control::{Band, Button, Knob};
use crate::plan::{Move, Step, Style};

/// The most the two tempos may differ.
const TEMPO: f32 = 0.06;
/// How long it rolls, in beats.
const ROLL: u32 = 16;
/// The energy the next may bring that counts most.
const LIFT: f32 = 0.2;
/// Where the filter thins the playing song to: half of it left, so the drop
/// is a lift and no jump.
const THIN: f32 = 0.75;
/// How long the playing song's deck runs on unheard, in beats.
const TAIL: u32 = 4;

pub fn offer(pair: &Pair<'_>) -> Option<Offer> {
    let (a, b) = (pair.from, pair.to);
    let gap = (b.grid.bpm / a.grid.bpm - 1.0).abs();
    let lift = ((b.energy - a.energy) / LIFT).min(1.0);
    if !pair.early || gap > TEMPO || lift < 0.0 {
        return None;
    }
    let (into, lands) = first_drop(b)?;
    let start = out_at(pair);
    let from = start.checked_sub(ROLL)?;
    // The bar it rolls on: its drums, and nobody's word cut in pieces.
    let sung = (from..from + 4).any(|x| a.sound.sings(x));
    let on = on_phrase(a, start) && on_phrase(a, from);
    let heard =
        f64::from(start) >= played(a, pair.entered, pair.stay().heard()).max(pair.now + LEAD);
    if sung || !on || !heard || start + TAIL > a.beats() {
        return None;
    }
    let drums = bass(a, from, 4)?;
    Some(Offer {
        style: Style::LoopRoll,
        fit: (0.45 * lands + 0.3 * lift + 0.25 * drums) * (1.0 - gap / TEMPO / 2.0),
        lay: Lay::even(start, ROLL),
        enter: Enter::Run(into.checked_sub(UNHEARD)?),
        why: "rolled into the next's drop".into(),
    })
}

/// The steps of one that lets the next in on beat `s` of the playing song,
/// and the beat it is over by.
pub fn steps(pair: &Pair<'_>, s: f64) -> (Vec<Step>, f64) {
    let (a, b) = (pair.from_deck, pair.to_deck);
    let from = s - f64::from(ROLL);
    let end = s + f64::from(TAIL);
    let halve = |x: f64| {
        let button = Button::LoopHalf(a);
        at(x, Move::Press { button })
    };
    let steps = vec![
        set(from, Knob::Eq(b, Band::Low), 0.5),
        at(from, Move::Loop { deck: a, beats: 4 }),
        ramp(from, Knob::Filter(a), THIN, f64::from(ROLL)),
        // Part way into a pass, so the deck stands inside what is left of it.
        halve(s - 7.5),
        halve(s - 3.75),
        at(s - f64::from(UNHEARD), Move::Start { deck: b }),
        set(s, Knob::Fader(b), pair.level),
        set(s, Knob::Fader(a), 0.0),
        at(s + 2.0, Move::ExitLoop { deck: a }),
        set(end, Knob::Filter(a), 0.5),
        at(end, Move::Stop { deck: a }),
    ];
    (steps, end)
}

#[cfg(test)]
mod tests {
    use super::super::fixture::{dropper, pair};
    use super::*;
    use crate::brain::transition::build;

    /// **It rolls for four bars and drops the next on its chorus**, whatever
    /// their keys: they are never heard together.
    #[test]
    fn it_rolls_into_the_nexts_drop() {
        let (a, b) = (dropper("a", 128.0, "8A"), dropper("b", 128.0, "3B"));
        let p = pair(&a, &b);
        let o = offer(&p).unwrap();
        assert_eq!((o.lay.start, o.enter), (384, Enter::Run(92)));
        let plan = build(&p, o.style, o.why, o.lay, &o.enter);
        let when = |act: Move| -> Vec<f64> {
            let on = plan.steps.iter().filter(|x| x.act == act);
            on.map(|x| x.at).collect()
        };
        assert_eq!(when(Move::Loop { deck: 1, beats: 4 }), [368.0]);
        let button = Button::LoopHalf(1);
        assert_eq!(when(Move::Press { button }), [376.5, 380.25]);
        assert_eq!(when(Move::Start { deck: 2 }), [380.0]);
        assert_eq!(plan.end, 388.0);
    }

    /// **Not into a softer song.**
    #[test]
    fn it_is_not_rolled_into_a_softer_song() {
        let (a, mut b) = (dropper("a", 128.0, "8A"), dropper("b", 128.0, "8A"));
        b.energy = 0.6;
        assert_eq!(offer(&pair(&a, &b)), None);
    }
}
