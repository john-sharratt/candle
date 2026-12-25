//! The fake-out: the playing song built up to its chorus, a beat of nothing
//! where the room expects it, and the next's chorus in its place.

use super::traits::{choruses, first_drop, punch};
use super::{Offer, UNHEARD};
use crate::brain::transition::{at, set, Enter, Pair, LATEST_MS, LEAD};
use crate::control::{Band, Knob};
use crate::plan::{Move, Step, Style};

/// The most the two tempos may differ.
const TEMPO: f32 = 0.06;
/// The slowest it is done at, in BPM: a beat any longer is a hole.
const SLOWEST: f32 = 110.0;
/// How far into the playing song it may first come, in milliseconds.
const HEARD_MS: f64 = 90_000.0;
/// The nothing, in beats.
const GAP: f64 = 1.0;
/// How long the playing song's deck runs on unheard, in beats.
const TAIL: f64 = 4.0;

pub fn offer(pair: &Pair<'_>) -> Option<Offer> {
    let (a, b) = (pair.from, pair.to);
    let gap = (b.grid.bpm / a.grid.bpm - 1.0).abs();
    if !pair.early || gap > TEMPO || a.grid.bpm.min(b.grid.bpm) < SLOWEST {
        return None;
    }
    let (into, lands) = first_drop(b)?;
    let soonest = pair
        .since
        .max(a.grid.beat_at(HEARD_MS))
        .max(pair.now + LEAD);
    let latest = a.grid.beat_at(LATEST_MS);
    let (start, due) = choruses(a)
        .filter(|&d| (soonest..=latest).contains(&f64::from(d)) && d.is_multiple_of(4))
        .filter_map(|d| Some((d, punch(a, d)?)))
        .max_by(|x, y| x.1.total_cmp(&y.1))?;
    Some(Offer {
        style: Style::FakeOut,
        fit: (0.5 * due + 0.5 * lands) * (1.0 - gap / TEMPO / 2.0),
        start,
        len: 0,
        enter: Enter::Run(into.checked_sub(UNHEARD)?),
        why: format!("a beat of nothing where its chorus was due at {start}, then the next's"),
    })
}

/// The steps of one whose next comes in on beat `s` of the playing song, and
/// the beat it is over by.
pub fn steps(pair: &Pair<'_>, s: f64) -> (Vec<Step>, f64) {
    let (a, b) = (pair.from_deck, pair.to_deck);
    let steps = vec![
        set(s - 16.0, Knob::Eq(b, Band::Low), 0.5),
        set(s - GAP, Knob::Fader(a), 0.0),
        at(s - f64::from(UNHEARD), Move::Start { deck: b }),
        set(s, Knob::Fader(b), pair.level),
        at(s + TAIL, Move::Stop { deck: a }),
    ];
    (steps, s + TAIL)
}

#[cfg(test)]
mod tests {
    use super::super::fixture::{dropper, pair};
    use super::*;
    use crate::brain::transition::build;

    /// **The playing song is gone a beat before its chorus, and the next's
    /// comes in on it**; not at a tempo that would leave a hole.
    #[test]
    fn the_nexts_chorus_comes_in_its_place() {
        let (a, b) = (dropper("a", 128.0, "8A"), dropper("b", 128.0, "3B"));
        let p = pair(&a, &b);
        let o = offer(&p).unwrap();
        assert_eq!((o.start, o.enter), (320, Enter::Run(92)));
        let plan = build(&p, o.style, o.why, o.start, o.len, &o.enter);
        let gone = Move::Set {
            knob: Knob::Fader(1),
            to: 0.0,
        };
        assert_eq!(plan.steps.iter().find(|x| x.act == gone).unwrap().at, 319.0);
        let slow = dropper("c", 100.0, "8A");
        assert_eq!(offer(&pair(&slow, &slow)), None);
    }
}
