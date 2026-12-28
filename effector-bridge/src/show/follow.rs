//! A track's arrangement put on the timeline as it plays
//! (`docs/house_lights.md` §6.9): every section to come at its own beat, and
//! the one playing now so that the room is never lit again for nothing.
//!
//! - **The same track, its tempo moved** — a blend easing one tempo into
//!   another moves it every few seconds: the look playing goes on from where
//!   its section began, at the new tempo, with no second transition. What the
//!   hands put over it (`react`) stands.
//! - **Another track**: its colours cross the floor from the west over the one
//!   before, two bars of it, from the beat playing — unless it lands in a drop,
//!   which has its own transition.
//! - **A jump**: the section landed in begins on the beat playing, handed to
//!   by its own transition. A build landed in part way
//!   keeps its own first beat, so its dark bar is still the one before the
//!   drop.

use super::arrange::{arrange, Planned, SongMap};
use super::conductor::When;
use super::light::Light;
use super::timeline::Timeline;
use super::transition::Transition;

/// How many beats one track's colours take to cross the floor over
/// another's.
const CROSSES: f64 = 8.0;
/// How many beats a track may stand from where it was and still be playing
/// on, not jumped.
const SAME_PLACE: f64 = 1.0;
/// How near its first beat a section has begun, in beats: a tempo eased moves
/// the boundary just crossed a little, and it is not crossed twice.
const BEGUN: f64 = 0.5;

/// The beat of `map` at `t`.
fn beat_at(map: &SongMap, t: f64) -> f64 {
    (t - map.first_beat_ms) * map.bpm / 60_000.0
}

/// Whether `now` is `was` played on: the same track, where it would be.
fn plays_on(was: Option<&SongMap>, now: &SongMap, t: f64) -> bool {
    was.is_some_and(|w| {
        w.track == now.track && (beat_at(w, t) - beat_at(now, t)).abs() < SAME_PLACE
    })
}

fn start(p: &Planned, now: f64) -> f64 {
    match p.when {
        When::At { ms } => ms,
        _ => now,
    }
}

/// Light `map` on `t` at `now`, the room lit to `was` before; refused, with
/// `t` part changed, for a map that cannot be arranged or drawn.
pub fn light(
    t: &mut Timeline,
    map: &SongMap,
    was: Option<&SongMap>,
    now: f64,
    lights: &[Light],
) -> Result<(), String> {
    let plan = arrange(map)?;
    let beat = 60_000.0 / map.bpm;
    let begun = now + BEGUN * beat;
    let current = plan.iter().rposition(|p| start(p, now) <= begun);
    if let Some(p) = current.map(|i| &plan[i]) {
        let first = start(p, now).min(now);
        if !plays_on(was, map, now) {
            let on = match p.repeat {
                true => first + ((now - first) / beat).floor() * beat,
                false => first,
            };
            t.clear_from(on);
            let another = was.is_some_and(|w| w.track != map.track);
            let eases = matches!(p.transition, Transition::Fade(_));
            let ask = Planned {
                transition: match another && eases {
                    true => Transition::Sweep(CROSSES),
                    false => p.transition,
                },
                ..p.clone()
            };
            t.put(on, &ask, lights)?;
        } else if t.playing(now) == Some(p.name.as_str()) {
            t.let_go(now);
            t.clear_from(first);
            t.put(first, p, lights)?;
        } else {
            t.clear_from(begun);
        }
    } else {
        t.clear_from(now);
    }
    for p in plan.iter().skip(current.map_or(0, |i| i + 1)) {
        t.ask(now, p, lights)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::show::arrange::SectionMap;
    use crate::show::light::tests::square;
    use crate::show::transition::Transition;

    /// A house track at `bpm` whose beat 100 falls on 100 000 ms: an intro, a
    /// drop from beat 64 and an outro from 192.
    fn map(bpm: f64, track: &str) -> SongMap {
        let at = |kind: &str, beat: f64| SectionMap {
            kind: kind.into(),
            beat,
            beats: None,
            energy: None,
            transition: None,
        };
        SongMap {
            bpm,
            first_beat_ms: 100_000.0 - 100.0 * 60_000.0 / bpm,
            genre: Some("house".into()),
            key: Some("8A".into()),
            track: Some(track.into()),
            transitions: BTreeMap::new(),
            sections: vec![at("intro", 0.0), at("drop", 64.0), at("outro", 192.0)],
        }
    }

    /// The cue playing at 100 000 ms: its script, first beat and transition.
    fn playing(t: &Timeline) -> (String, f64, Transition) {
        let c = &t.cues()[t.current(100_000.0).unwrap()];
        (c.piece.clone().unwrap().name, c.start, c.transition)
    }

    /// Whether a cue of `t` begins at `ms`.
    fn begins(t: &Timeline, ms: f64) -> bool {
        t.cues().iter().any(|c| (c.start - ms).abs() < 1e-6)
    }

    /// **A tempo eased is no new look**: the drop's look goes on from its own
    /// first beat at the new tempo, its hit past, and the looks and the outro
    /// after it move with it.
    #[test]
    fn a_tempo_eased_is_no_new_look() {
        let mut t = Timeline::default();
        let (was, now) = (map(120.0, "a"), map(125.0, "a"));
        light(&mut t, &was, None, 60_000.0, &square()).unwrap();
        let (name, first, _) = playing(&t);
        assert_eq!(first, 98_000.0, "4 beats of 500 ms before");
        light(&mut t, &now, Some(&was), 100_000.0, &square()).unwrap();
        let (after, first, how) = playing(&t);
        assert_eq!((after, how), (name, Transition::Cut));
        assert!((first - 98_080.0).abs() < 1e-6, "4 beats of 480 ms before");
        let looks: Vec<f64> = t
            .cues()
            .iter()
            .filter(|c| c.repeat && (90_000.0..140_000.0).contains(&c.start))
            .map(|c| c.start.round())
            .collect();
        assert_eq!(
            looks,
            [98_080.0, 113_440.0, 128_800.0],
            "a look a phrase, once"
        );
        assert!(begins(&t, 144_160.0), "the outro moves with it");
    }

    /// **What the hands put over the track stands while its tempo eases.**
    #[test]
    fn what_the_hands_did_stands() {
        let mut t = Timeline::default();
        let (was, now) = (map(120.0, "a"), map(125.0, "a"));
        light(&mut t, &was, None, 60_000.0, &square()).unwrap();
        let hand = Planned {
            name: "loop".into(),
            score: "tempo 120\n1 bar: wash #ff0000".into(),
            when: When::At { ms: 99_000.0 },
            repeat: true,
            transition: Transition::Cut,
        };
        t.ask(98_000.0, &hand, &square()).unwrap();
        light(&mut t, &now, Some(&was), 100_000.0, &square()).unwrap();
        assert_eq!(playing(&t), ("loop".into(), 99_000.0, Transition::Cut));
        assert!(begins(&t, 144_160.0), "the outro moves with it");
    }

    /// **Another track begins on the beat playing**: into a drop by its own
    /// transition, anywhere quieter across the floor over the one before.
    #[test]
    fn another_track_begins_on_the_beat() {
        let mut t = Timeline::default();
        let was = map(120.0, "a");
        light(&mut t, &was, None, 60_000.0, &square()).unwrap();
        light(&mut t, &map(120.0, "b"), Some(&was), 100_200.0, &square()).unwrap();
        let c = &t.cues()[t.current(100_200.0).unwrap()];
        assert_eq!((c.start, c.transition), (100_000.0, Transition::Cut));
        assert_eq!(t.cues()[t.current(99_999.0).unwrap()].start, 98_000.0);
        let mut quiet = map(120.0, "c");
        quiet.sections.remove(1);
        light(&mut t, &quiet, Some(&was), 100_200.0, &square()).unwrap();
        let c = &t.cues()[t.current(100_200.0).unwrap()];
        assert_eq!((c.start, c.transition), (100_000.0, Transition::Sweep(8.0)));
    }

    /// **A track not yet begun waits for its first beat.**
    #[test]
    fn a_track_not_yet_begun_waits() {
        let mut t = Timeline::default();
        light(&mut t, &map(120.0, "a"), None, 10_000.0, &square()).unwrap();
        assert_eq!(t.current(10_000.0), None);
        assert_eq!(t.cues()[0].start, 50_000.0);
    }
}
