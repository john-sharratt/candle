//! A skip (§14.1): the song on air swapped for the next at once, by a person
//! who has heard enough of it. Nothing is waited for but the next being made
//! ready: it is sought to where its song gets going, comes in on the soonest
//! beat after, and the other is gone two beats on. Asked for while the next is
//! coming in already, the mix is finished there and then.

use super::transition::{at, ramp, ride_beats, seconds, set, Pair, RIDE_MIN, TEMPO_RIDE};
use crate::control::{Band, Knob};
use crate::deck::Deck;
use crate::music::{PhraseKind, Profile};
use crate::plan::{Move, Plan, Step, Style};

/// How long after it is armed a plan's first step is, in beats: none before it
/// is run.
const FIRST: f64 = 0.25;
/// The beats the song skipped takes to go.
const GONE: f64 = 2.0;
/// The beats after which its deck is stopped and put at rest.
const STOPPED: f64 = 4.0;
/// How long a deck takes to be put at its track's own tempo, in seconds.
const OWN: f64 = 1.2;
/// The latest beat a song is let in on: past it, one with a long opening is
/// begun from its start.
const LATEST: u32 = 128;

/// The beat `track` gets going on: where its opening ends.
fn enters(track: &Profile) -> u32 {
    let going = |k: &PhraseKind| *k != PhraseKind::Intro;
    let first = track.phrases.iter().find(|p| going(&p.kind));
    first.map(|p| p.start).filter(|&b| b <= LATEST).unwrap_or(0)
}

/// How long a deck `far` beats from where it is sought to takes to get there,
/// in seconds: it jumps five times a second at least.
fn sought_in(far: u32) -> f64 {
    f64::from(far / 16 + far % 16 / 4 + far % 4 + 1) * 0.2
}

/// Whether a track at `a` BPM rides to `b` unheard.
fn rides(a: f32, b: f32) -> bool {
    (b / a - 1.0).abs() <= TEMPO_RIDE
}

/// `deck` alone from beat `x`, at `bpm`, ridden to the tempo of its own `track`.
fn ridden(x: f64, deck: u8, bpm: f32, track: &Profile) -> Option<Step> {
    let own = track.grid.bpm;
    if bpm <= 0.0 || (own - bpm).abs() < RIDE_MIN || !rides(bpm, own) {
        return None;
    }
    let beats = ride_beats(own - bpm).min(f64::from(track.beats()) / 2.0);
    let seconds = seconds(beats, bpm, own);
    let bpm = own;
    Some(at(x, Move::Ride { deck, bpm, seconds }))
}

/// `deck`'s EQ at rest on beat `x`.
fn flat(x: f64, deck: u8) -> [Step; 3] {
    [Band::Low, Band::Mid, Band::High].map(|b| set(x, Knob::Eq(deck, b), 0.5))
}

/// `deck` faded out from beat `x`, its bass gone at once, and stopped.
fn gone(x: f64, deck: u8) -> Vec<Step> {
    let mut out = vec![
        set(x, Knob::Eq(deck, Band::Low), 0.0),
        ramp(x, Knob::Fader(deck), 0.0, GONE),
        at(x + STOPPED, Move::Stop { deck }),
    ];
    out.extend(flat(x + STOPPED, deck));
    out
}

/// The plan that swaps `pair`'s playing track for the next, which waits on
/// `next`.
pub fn swap(pair: &Pair<'_>, next: &Deck) -> Plan {
    let (a, b) = (pair.from_deck, pair.to_deck);
    let bpm = pair.from.grid.bpm;
    let beat = enters(pair.to);
    let together = rides(bpm, pair.to.grid.bpm);
    let far = (f64::from(beat) - next.beat.unwrap_or(0.0)).abs().ceil();
    let ready = match together {
        true => sought_in(far as u32),
        false => sought_in(far as u32).max(OWN),
    };
    let first = pair.now + FIRST;
    let start = (first + ready * f64::from(bpm) / 60.0).ceil();
    let tempo = match together {
        true => Move::Match { deck: b },
        false => Move::Own {
            deck: b,
            bpm: pair.to.grid.bpm,
        },
    };
    let mut steps = vec![
        at(first, Move::ExitLoop { deck: a }),
        at(first, Move::ExitLoop { deck: b }),
        at(first, Move::KeyLock { deck: b }),
        at(first, Move::Seek { deck: b, beat }),
        at(first, tempo),
        set(first, Knob::Fader(b), 0.0),
        set(first, Knob::Filter(b), 0.5),
        set(first, Knob::Crossfader, 0.5),
    ];
    steps.extend(flat(first, b));
    steps.push(at(start, Move::Start { deck: b }));
    steps.push(set(start, Knob::Fader(b), pair.level));
    steps.extend(gone(start, a));
    if together {
        steps.extend(ridden(start + STOPPED, b, bpm, pair.to));
    }
    Plan {
        from: pair.from.id.clone(),
        to: pair.to.id.clone(),
        from_deck: a,
        to_deck: b,
        style: Style::Cut,
        start,
        end: start + STOPPED,
        steps,
        why: "skipped".into(),
    }
}

/// The plan that finishes a mix under way: `from`, on beat `now`, gone, and
/// `to`, which plays on `next`, up whole at `level`.
pub fn finish(from: (&Profile, u8, f64), to: &Profile, next: &Deck, level: f32) -> Plan {
    let (left, a, now) = from;
    let b = next.number;
    let start = now + FIRST;
    let mut steps = vec![
        at(start, Move::ExitLoop { deck: a }),
        at(start, Move::ExitLoop { deck: b }),
        set(start, Knob::Filter(b), 0.5),
        set(start, Knob::Fader(b), level),
    ];
    steps.extend(flat(start, b));
    steps.extend(gone(start, a));
    steps.extend(ridden(start + STOPPED, b, next.bpm, to));
    Plan {
        from: left.id.clone(),
        to: to.id.clone(),
        from_deck: a,
        to_deck: b,
        style: Style::Cut,
        start,
        end: start + STOPPED,
        steps,
        why: "skipped: the mix finished at once".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::lamps::Lamps;
    use crate::music::track::fixture::track;

    fn song(id: &str, bpm: f32) -> Profile {
        use PhraseKind::*;
        let phrases = [(Intro, 0, 32), (Up, 32, 96), (Chorus, 96, 448)];
        track(id, bpm, "8A", 0.6, 448, &phrases)
    }

    fn deck(beat: f64, bpm: f32) -> Deck {
        Deck {
            number: 2,
            loaded: true,
            song: None,
            track: None,
            bpm,
            position_ms: 0.0,
            beat: Some(beat),
            playing: false,
            looping: None,
            lamps: Lamps::default(),
        }
    }

    fn pair<'a>(from: &'a Profile, to: &'a Profile, now: f64) -> Pair<'a> {
        Pair {
            from,
            from_deck: 1,
            to,
            to_deck: 2,
            now,
            night: 0.7,
            level: 1.0,
            early: true,
            entered: 0,
            urban: false,
        }
    }

    /// **A skip is heard in under two seconds**: the next, sought two jumps
    /// from its cue to where its song gets going, is in on the soonest beat
    /// after, and the other gone two beats on.
    #[test]
    fn a_skip_is_heard_at_once() {
        let (a, b) = (song("a", 120.0), song("b", 124.0));
        let p = swap(&pair(&a, &b, 100.6), &deck(0.0, 124.0));
        assert_eq!((p.start, p.end), (103.0, 107.0));
        assert!((p.start - 100.6) * 0.5 < 2.0);
        assert!(p.steps.iter().all(|s| s.at > 100.6));
        let has = |s: Step| assert!(p.steps.contains(&s), "{s:?}");
        has(at(100.85, Move::Seek { deck: 2, beat: 32 }));
        has(at(100.85, Move::Match { deck: 2 }));
        has(at(103.0, Move::Start { deck: 2 }));
        has(set(103.0, Knob::Fader(2), 1.0));
        has(ramp(103.0, Knob::Fader(1), 0.0, 2.0));
        has(at(107.0, Move::Stop { deck: 1 }));
        assert!(matches!(
            p.steps.last().unwrap().act,
            Move::Ride { deck: 2, bpm, .. } if bpm == 124.0
        ));
        let there = swap(&pair(&a, &b, 100.6), &deck(32.0, 124.0));
        assert_eq!(there.start, 102.0, "there already");
    }

    /// **One too far in tempo to ride comes in at its own**, and is left at it.
    #[test]
    fn one_too_far_in_tempo_comes_in_at_its_own() {
        let (a, b) = (song("a", 120.0), song("b", 90.0));
        let p = swap(&pair(&a, &b, 100.0), &deck(0.0, 90.0));
        assert_eq!(p.start, 103.0);
        let own = |m: &Move| matches!(m, Move::Own { deck: 2, bpm } if *bpm == 90.0);
        assert!(p.steps.iter().any(|s| own(&s.act)));
        let rides = |m: &Move| matches!(m, Move::Ride { .. } | Move::Match { .. });
        assert!(!p.steps.iter().any(|s| rides(&s.act)));
    }

    /// **A mix under way is finished at once**: nothing is started or sought,
    /// the next is whole and the other gone.
    #[test]
    fn a_mix_under_way_is_finished_at_once() {
        let (a, b) = (song("a", 120.0), song("b", 124.0));
        let p = finish((&a, 1, 200.0), &b, &deck(50.0, 120.0), 0.8);
        assert_eq!((p.start, p.end), (200.25, 204.25));
        assert!(p.steps.contains(&set(200.25, Knob::Fader(2), 0.8)));
        assert!(p.steps.contains(&ramp(200.25, Knob::Fader(1), 0.0, 2.0)));
        let begins = |m: &Move| matches!(m, Move::Start { .. } | Move::Seek { .. });
        assert!(!p.steps.iter().any(|s| begins(&s.act)));
    }

    /// A song with no opening, or one longer than a skip waits for, is begun
    /// from its start.
    #[test]
    fn a_song_enters_where_its_opening_ends() {
        use PhraseKind::*;
        let long = [(Intro, 0, 192), (Up, 192, 448)];
        assert_eq!(enters(&song("a", 120.0)), 32);
        assert_eq!(enters(&track("b", 120.0, "8A", 0.6, 448, &long)), 0);
        assert_eq!(
            enters(&track("c", 120.0, "8A", 0.6, 448, &[(Up, 0, 448)])),
            0
        );
    }
}
