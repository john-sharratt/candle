//! The double drop: both songs brought to their drops on one beat. The next
//! runs under the playing one's build with its bass out; on the drop it takes
//! the bass, and the two choruses play together for eight bars.

use super::traits::{both_sing, chorus_len, choruses, first_drop, on_phrase, punch};
use super::Offer;
use crate::brain::transition::{
    at, drops_from, keys_together, played, ramp, set, Enter, Lay, Pair, HIGH_OUT, LEAD,
    MID_OUT,
};
use crate::control::{Band, Knob};
use crate::plan::{Move, Step, Style};

/// The most the two tempos may differ: they stand laid together at their
/// fullest.
const TEMPO: f32 = 0.04;
/// How long the two build together before the drop, in beats, longest first.
const BUILDS: [u32; 2] = [32, 16];
/// How long the two choruses play together, and the playing one then fades.
const HELD: u32 = 32;
const FADE: u32 = 16;
/// The beats both may sing on.
const SUNG: u32 = 8;

pub fn offer(pair: &Pair<'_>) -> Option<Offer> {
    let (a, b) = (pair.from, pair.to);
    let gap = (b.grid.bpm / a.grid.bpm - 1.0).abs();
    let keys = keys_together(a.key?, b.key?)?;
    if !pair.early || gap > TEMPO {
        return None;
    }
    let (into, lands) = first_drop(b).filter(|(d, _)| chorus_len(b, *d) >= HELD)?;
    let soonest = drops_from(a, pair.entered, pair.stay());
    let latest = played(a, pair.entered, pair.stay().latest()).max(soonest);
    let mut best: Option<Offer> = None;
    for drop in choruses(a) {
        let timely = (soonest..=latest).contains(&f64::from(drop));
        if !timely || !drop.is_multiple_of(4) || chorus_len(a, drop) < HELD {
            continue;
        }
        let ready = |l: &u32| {
            *l <= into
                && drop >= *l
                && f64::from(drop - l) >= pair.now + LEAD
                && on_phrase(a, drop - l)
        };
        let Some(build) = BUILDS.into_iter().find(ready) else {
            continue;
        };
        let (start, len) = (drop - build, build + HELD + FADE);
        let sung = both_sing(a, start, b, into - build, build + HELD);
        let Some(hits) = punch(a, drop).filter(|_| sung <= SUNG && start + len <= a.beats()) else {
            continue;
        };
        let clear = 1.0 - sung as f32 / SUNG as f32;
        let fit =
            (0.3 * hits + 0.3 * lands + 0.25 * keys + 0.15 * clear) * (1.0 - gap / TEMPO / 2.0);
        if best.as_ref().is_none_or(|o| fit > o.fit) {
            best = Some(Offer {
                style: Style::DoubleDrop,
                fit,
                lay: Lay::even(start, len),
                enter: Enter::Run(into - build),
                why: format!("both drop on beat {drop}"),
            });
        }
    }
    best
}

/// The steps of one from beat `s` of the playing song, `len` beats of it, the
/// next made ready.
pub fn steps(pair: &Pair<'_>, s: f64, len: f64) -> Vec<Step> {
    let (a, b) = (pair.from_deck, pair.to_deck);
    let drop = s + len - f64::from(HELD + FADE);
    let fade = s + len - f64::from(FADE);
    let eq = Knob::Eq;
    vec![
        set(s - 16.0, eq(b, Band::Low), 0.0),
        at(s, Move::Start { deck: b }),
        ramp(s, Knob::Fader(b), pair.level, drop - s),
        // One bassline and one set of hats, from the drop the next's.
        set(drop, eq(a, Band::Low), 0.0),
        set(drop, eq(b, Band::Low), 0.5),
        set(drop, eq(a, Band::High), HIGH_OUT),
        set(drop, eq(b, Band::High), 0.5),
        ramp(fade, eq(a, Band::Mid), MID_OUT, f64::from(FADE)),
        ramp(fade, Knob::Fader(a), 0.0, f64::from(FADE)),
        at(s + len, Move::Stop { deck: a }),
        set(s + len, eq(a, Band::Low), 0.5),
        set(s + len, eq(a, Band::Mid), 0.5),
        set(s + len, eq(a, Band::High), 0.5),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::fixture::{dropper, pair};
    use super::*;
    use crate::brain::transition::build;

    /// **Both drops fall on one beat, and the bass changes hands there**: the
    /// playing song's second chorus at 320, the next's first at 96, eight bars
    /// of build before them.
    #[test]
    fn both_drops_fall_on_one_beat() {
        let (a, b) = (dropper("a", 128.0, "8A"), dropper("b", 128.0, "8A"));
        let p = pair(&a, &b);
        let o = offer(&p).unwrap();
        assert_eq!((o.lay.start, o.lay.len, o.enter), (288, 80, Enter::Run(64)));
        assert!((o.fit - 1.0).abs() < 1e-6, "{}", o.fit);
        let plan = build(&p, o.style, o.why, o.lay, &o.enter);
        let when = |act: Move| plan.steps.iter().find(|s| s.act == act).unwrap().at;
        let low = |deck, to| Move::Set {
            knob: Knob::Eq(deck, Band::Low),
            to,
        };
        assert_eq!(when(Move::Start { deck: 2 }), 288.0);
        assert_eq!((when(low(1, 0.0)), when(low(2, 0.5))), (320.0, 320.0));
        assert_eq!(plan.end, 368.0);
    }

    /// **Not for two tempos apart, two keys that clash, or two voices at
    /// once.**
    #[test]
    fn a_pair_that_would_clash_is_not_offered() {
        let a = dropper("a", 128.0, "8A");
        let far = dropper("b", 135.0, "8A");
        assert_eq!(offer(&pair(&a, &far)), None);
        let off = dropper("b", 128.0, "11A");
        assert_eq!(offer(&pair(&a, &off)), None);
        let sings = |id| {
            let mut t = dropper(id, 128.0, "8A");
            t.sound = t.sound.sung(&[(0, 240_000)], &t.grid);
            t
        };
        let (x, y) = (sings("x"), sings("y"));
        assert_eq!(offer(&pair(&x, &y)), None);
    }

    /// **Not before the song has played two minutes**, its deck having come in
    /// part way through it.
    #[test]
    fn a_song_only_just_in_is_not_dropped_out_of() {
        let (a, b) = (dropper("a", 128.0, "8A"), dropper("b", 128.0, "8A"));
        let mut p = pair(&a, &b);
        // 256 beats at 128 BPM: played by its second chorus, at 320, or not.
        p.entered = 64;
        assert_eq!(offer(&p).map(|o| o.lay.start), Some(288));
        p.entered = 65;
        assert_eq!(offer(&p), None);
    }
}
