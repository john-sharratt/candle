//! The quick cut: R&B and hip hop mixed as they are, a verse and a hook of
//! one and on to the next, cut on the one where a phrase begins and no line
//! runs on.

use super::traits::{bass, chorus_len, choruses, four_bars};
use super::{Offer, UNHEARD};
use crate::brain::transition::{
    at, played, set, tempo_gap, Enter, Lay, Pair, HEARD_MS, LEAD, LONGEST_MS, TEMPO_BLEND,
};
use crate::control::{Band, Knob};
use crate::plan::{Move, Step, Style};

/// How far into the next it may be cut to, in beats: past its lead-in.
const LEAD_IN: u32 = 64;
/// How long the playing song's deck runs on unheard, in beats.
const TAIL: u32 = 4;

pub fn offer(pair: &Pair<'_>) -> Option<Offer> {
    let (a, b) = (pair.from, pair.to);
    let gap = tempo_gap(a.grid.bpm, b.grid.bpm);
    if !pair.early || !pair.urban || gap > TEMPO_BLEND {
        return None;
    }
    let soonest = played(a, pair.entered, HEARD_MS).max(pair.now + LEAD);
    let latest = played(a, pair.entered, LONGEST_MS);
    // The first phrase past its hook, or four bars into one, that no line
    // runs on into.
    let hook = choruses(a).next().map(|c| c + chorus_len(a, c))?;
    let runs_on = |e: u32| a.sound.sings(e - 1) && a.sound.sings(e);
    let start = four_bars(a)
        .filter(|&e| e >= hook && (soonest..=latest).contains(&f64::from(e)))
        .find(|&e| e.is_multiple_of(4) && !runs_on(e) && e + TAIL <= a.beats())?;
    let into = b.sound.arrives(UNHEARD).filter(|&x| x <= LEAD_IN)?;
    let one = bass(b, into, 4)?;
    let keys = match (a.key, b.key) {
        (Some(x), Some(y)) => x.fit(y).score(),
        _ => 0.5,
    };
    Some(Offer {
        style: Style::QuickCut,
        fit: (0.5 * one + 0.2 * keys + 0.3) * (1.0 - gap / TEMPO_BLEND / 2.0),
        lay: Lay::even(start, 0),
        enter: Enter::Run(into - UNHEARD),
        why: "the hook heard: cut on the one".into(),
    })
}

/// The steps of one whose next comes in on beat `s` of the playing song, and
/// the beat it is over by.
pub fn steps(pair: &Pair<'_>, s: f64) -> (Vec<Step>, f64) {
    let (a, b) = (pair.from_deck, pair.to_deck);
    let end = s + f64::from(TAIL);
    let steps = vec![
        set(s - 16.0, Knob::Eq(b, Band::Low), 0.5),
        at(s - f64::from(UNHEARD), Move::Start { deck: b }),
        set(s, Knob::Fader(b), pair.level),
        set(s, Knob::Fader(a), 0.0),
        at(end, Move::Stop { deck: a }),
    ];
    (steps, end)
}

#[cfg(test)]
mod tests {
    use super::super::fixture::{dropper, pair};
    use super::*;

    /// **Out at the first phrase, or four bars into one, past the hook and
    /// two minutes, into the next where it arrives**, and only in R&B and hip
    /// hop.
    #[test]
    fn it_cuts_past_the_hook() {
        // 90 BPM: the first chorus ends at beat 160, 107 s in; two minutes are
        // up at beat 180.
        let (a, b) = (dropper("a", 90.0, "8A"), dropper("b", 92.0, "8A"));
        let mut p = pair(&a, &b);
        assert_eq!(offer(&p), None);
        p.urban = true;
        let o = offer(&p).unwrap();
        assert_eq!((o.lay.start, o.enter), (192, Enter::Run(28)));
    }
}
