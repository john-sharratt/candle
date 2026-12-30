//! The room answering the DJ's hands (`docs/house_lights.md` §6.6): each
//! thing done at the controller, as the deck reader and the mixer saw it, is
//! a [`Reaction`] at the instant it lands — the next sixteenth on the deck's
//! grid, so a bass brought back on the downbeat hits on the downbeat — and
//! [`react`] turns it into a change of the timeline.
//!
//! | The DJ does | The room does |
//! |---|---|
//! | kills the bass on the deck on air | the rolling wave: the room eased down |
//! | brings the bass back | the track's own show from where it is, faded in |
//! | loops | the room steady in amber, brighter each time the loop halves |
//! | lets the loop go | the track's own show from where it is, faded in |
//! | sweeps the filter | a low-pass takes some of the room's brightness, a high-pass whitens it |
//! | fires a hot cue | an accent of the track's colour on that deck's side |
//! | sees the new year in | every light out at the stroke, and slowly back |
//!
//! A deck's **side** is one of the room's tracks: decks 1 and 3 the first
//! by name, 2 and 4 the second — as the crossfader puts them left and right.
//! A room with one track has no sides, and its whole room is each deck's.
//!
//! Pure: a timeline, the track on air and a reaction in; the timeline changed.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::arrange::{arrange, Planned, SongMap};
use super::conductor::When;
use super::library::Genre;
use super::light::Light;
use super::looks::house::{kitchen, on, MOVING};
use super::looks::look::Look;
use super::palette::{of_track, Palette};
use super::score::MAX_TEMPO;
use super::timeline::{Piece, Timeline};
use super::transition::Transition;

/// How the room moves to what the hands call for: ZenJ swaps the bass and
/// lets a loop go in every mix, so neither is ever a flash.
const EASED: Transition = Transition::Fade(4.0);

/// What the DJ did, and the instant the room answers it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reaction {
    /// When it lands, on the house's clock (Unix ms).
    pub at_ms: f64,
    #[serde(flatten)]
    pub act: Act,
}

/// One thing done at the decks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "act", rename_all = "snake_case")]
pub enum Act {
    /// The bass taken out of the deck on air.
    BassOut { deck: u8 },
    /// The bass brought back.
    BassIn { deck: u8 },
    /// The deck on air looping, `beats` a time round.
    Loop { deck: u8, beats: f64 },
    /// The loop let go.
    LoopOut { deck: u8 },
    /// The deck on air's filter: -1 a low-pass all the way, 0 open, 1 a
    /// high-pass all the way.
    Filter { deck: u8, amount: f64 },
    /// A hot cue fired.
    HotCue { deck: u8 },
    /// Midnight: the room out at the stroke and back over `over_ms`.
    Midnight { over_ms: f64 },
}

/// The slot a hot cue's accent on `deck` rides in.
pub fn cue_slot(deck: u8) -> String {
    format!("cue{deck}")
}

/// `deck`'s side of the room: ` on <track>`, or nothing in a room of one
/// track.
pub fn side(lights: &[Light], deck: u8) -> String {
    let runs: Vec<&str> = lights
        .iter()
        .map(|l| l.run.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    match runs.len() {
        0 | 1 => String::new(),
        _ => format!(" on {}", runs[usize::from(deck.saturating_sub(1)) % 2]),
    }
}

/// How bright a loop of `beats` plays: each halving a step brighter.
pub fn loop_level(beats: f64) -> f64 {
    match beats {
        b if b >= 16.0 => 0.65,
        b if b >= 8.0 => 0.7,
        b if b >= 4.0 => 0.75,
        b if b >= 2.0 => 0.8,
        b if b >= 1.0 => 0.9,
        _ => 1.0,
    }
}

/// The trim a filter at `amount` puts on the room: `(level, white)`.
pub fn filter_trim(amount: f64) -> (f64, f64) {
    let a = amount.clamp(-1.0, 1.0);
    match a {
        a if a.abs() < 0.05 => (1.0, 0.0),
        a if a < 0.0 => (1.0 + 0.4 * a, 0.0),
        a => (1.0, 0.85 * a),
    }
}

fn tempo(song: Option<&SongMap>) -> f64 {
    song.map_or(120.0, |s| s.bpm).clamp(40.0, MAX_TEMPO)
}

fn palette(song: Option<&SongMap>) -> Palette {
    of_track(
        song.and_then(|s| s.key.as_deref()),
        song.and_then(|s| s.genre.as_deref()).and_then(Genre::parse),
    )
}

/// A piece of `text` at `tempo` in `palette`'s colours, called `name`,
/// checked on `lights`.
fn piece(
    name: &str,
    tempo: f64,
    palette: Palette,
    text: &str,
    lights: &[Light],
) -> Result<Piece, String> {
    Piece::of(
        name,
        &format!("tempo {tempo}\n{}", palette.fill(text)),
        lights,
    )
}

/// Light `song` again from `from`: the section playing then begins at
/// `from`, handed to by `transition`, and every later one as arranged.
fn relight(
    t: &mut Timeline,
    song: &SongMap,
    from: f64,
    now: f64,
    transition: Transition,
    lights: &[Light],
) -> Result<(), String> {
    let plan = arrange(song)?;
    let start = |p: &Planned| match p.when {
        When::At { ms } => ms,
        _ => from,
    };
    let current = plan.iter().rposition(|p| start(p) <= from).unwrap_or(0);
    t.clear_from(from.max(now));
    for (i, p) in plan.iter().enumerate().skip(current) {
        let ask = match i == current {
            true => Planned {
                when: When::At { ms: from },
                transition,
                ..p.clone()
            },
            false => p.clone(),
        };
        t.ask(now, &ask, lights)?;
    }
    Ok(())
}

/// Answer `r` on timeline `t`, made at `now`, with `song` the track on air
/// as the decks know it then: what the room does, in a line, or why it does
/// nothing — a refusal changes nothing.
pub fn react(
    t: &mut Timeline,
    song: Option<&SongMap>,
    r: &Reaction,
    now: f64,
    lights: &[Light],
) -> Result<String, String> {
    let at = r.at_ms.max(now);
    let mut next = t.clone();
    let line = act(&mut next, song, &r.act, at, now, lights)?;
    *t = next;
    Ok(line)
}

fn act(
    t: &mut Timeline,
    song: Option<&SongMap>,
    a: &Act,
    at: f64,
    now: f64,
    lights: &[Light],
) -> Result<String, String> {
    let (bpm, colours) = (tempo(song), palette(song));
    match a {
        Act::BassOut { .. } => {
            t.clear_from(at);
            let look = Look::Rolling { over: 8.0 };
            t.ask(
                now,
                &Planned::of(look, bpm, When::At { ms: at }, EASED),
                lights,
            )?;
            Ok(format!("the bass is out: the {look}"))
        }
        Act::BassIn { .. } | Act::LoopOut { .. } => {
            let song = song.ok_or("no track is on air to light from")?;
            relight(t, song, at, now, EASED, lights)?;
            Ok(match a {
                Act::BassIn { .. } => "the bass is back: the track's own show".into(),
                _ => "the loop is let go: the track's own show".into(),
            })
        }
        Act::Loop { beats, .. } => {
            let beats = beats.clamp(0.25, 64.0);
            let level = loop_level(beats);
            let amber = on(&format!("wash amber @{level}"), &MOVING);
            let text = format!("8 bars: {amber} + {}", kitchen(1.0));
            let p = piece("loop", bpm, colours, &text, lights)?;
            t.clear_from(at);
            t.ask(
                now,
                &Planned {
                    name: p.name,
                    score: p.score,
                    when: When::At { ms: at },
                    repeat: true,
                    transition: EASED,
                },
                lights,
            )?;
            Ok(format!(
                "a loop of {beats} beats: the room steady at {level}"
            ))
        }
        Act::Filter { amount, .. } => {
            let (level, white) = filter_trim(*amount);
            t.trim(now, at, level, white);
            Ok(format!(
                "the filter at {amount:.2}: the room at {level:.2}, {white:.2} white"
            ))
        }
        Act::Midnight { over_ms } => {
            t.go_dark(now, at, *over_ms);
            let minutes = over_ms / 60_000.0;
            Ok(format!(
                "midnight: every light out, back over {minutes} min"
            ))
        }
        Act::HotCue { deck } => {
            let text = format!("2 beats: wash {{a}} @.5>0{}", side(lights, *deck));
            let p = piece("hot cue", bpm, colours, &text, lights)?;
            t.overlay(now, at, &cue_slot(*deck), Some(p), false);
            Ok(format!("a hot cue on deck {deck}: an accent on its side"))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::show::arrange::SectionMap;
    use crate::show::colour::Glow;
    use crate::show::conductor::{Conductor, Drawings};
    use crate::show::light::tests::square;
    use crate::show::render::Cell;

    /// A 120 BPM track — a beat 500 ms — in 8A: intro 16 beats, drop 32,
    /// outro 16, from instant 0.
    fn song() -> SongMap {
        let at = |kind: &str, beat: f64, beats: f64| SectionMap {
            kind: kind.into(),
            beat,
            beats: Some(beats),
            energy: None,
            transition: None,
            ..SectionMap::default()
        };
        SongMap {
            bpm: 120.0,
            first_beat_ms: 0.0,
            genre: Some("house".into()),
            key: Some("8A".into()),
            track: Some("t".into()),
            transitions: BTreeMap::new(),
            sections: vec![
                at("intro", 0.0, 16.0),
                at("drop", 16.0, 32.0),
                at("outro", 48.0, 16.0),
            ],
        }
    }

    fn lit(t: &mut Timeline) {
        relight(t, &song(), 0.0, 0.0, Transition::Cut, &square()).unwrap();
    }

    /// `act` landing at `at`, answered at `now` on the square room, with
    /// `song` on air.
    fn go(
        t: &mut Timeline,
        song: Option<&SongMap>,
        at: f64,
        act: Act,
        now: f64,
    ) -> Result<String, String> {
        react(t, song, &Reaction { at_ms: at, act }, now, &square())
    }

    fn frame(t: &Timeline, at: f64) -> Vec<Cell> {
        Conductor::draw(t, &square(), &mut Drawings::default())
            .unwrap()
            .frame(at)
            .unwrap()
            .cells
    }

    fn glow(c: Cell) -> Glow {
        match c {
            Cell::Back => panic!("a glow"),
            lit => lit.glow(),
        }
    }

    fn wash(name: &str, colour: &str) -> Planned {
        Planned {
            name: name.into(),
            score: format!("tempo 120\n1 bar: {colour}"),
            when: When::Now,
            repeat: true,
            transition: Transition::Cut,
        }
    }

    /// **A reaction travels as its JSON**: the instant, and the act by name.
    #[test]
    fn a_reaction_is_its_json() {
        let x = Reaction {
            at_ms: 1_000.0,
            act: Act::Loop {
                deck: 2,
                beats: 4.0,
            },
        };
        let json = serde_json::to_string(&x).unwrap();
        assert_eq!(
            json,
            r#"{"at_ms":1000.0,"act":"loop","deck":2,"beats":4.0}"#
        );
        assert_eq!(serde_json::from_str::<Reaction>(&json).unwrap(), x);
        let k: Reaction = serde_json::from_str(r#"{"at_ms":5,"act":"bass_out","deck":1}"#).unwrap();
        assert_eq!(k.act, Act::BassOut { deck: 1 });
    }

    /// **The bass out is the breakdown from its sixteenth, everything the
    /// track had scheduled let go; the bass back is the track's own show**,
    /// faded in from its sixteenth.
    #[test]
    fn the_bass_out_and_back() {
        let mut t = Timeline::default();
        lit(&mut t);
        let s = song();
        go(&mut t, Some(&s), 9_125.0, Act::BassOut { deck: 1 }, 9_000.0).unwrap();
        assert!(
            t.queued(9_200.0).is_empty(),
            "the drop and the outro let go"
        );
        assert_eq!(t.playing(9_200.0), Some("rolling wave"));
        let bass_in = Act::BassIn { deck: 1 };
        go(&mut t, Some(&s), 12_000.0, bass_in, 11_950.0).unwrap();
        let back = &t.cues()[t.current(12_000.0).unwrap()];
        assert_eq!((back.start, back.transition), (12_000.0, EASED));
        let queued: Vec<f64> = t.queued(12_000.0).into_iter().map(|(_, at)| at).collect();
        assert_eq!(queued, [24_000.0], "the outro, where the track has it");
    }

    /// **A loop is the room steady, brighter each halving**; let go, the
    /// track again, faded in.
    #[test]
    fn a_loop_is_a_build() {
        let mut t = Timeline::default();
        lit(&mut t);
        let s = song();
        let looped = |beats| Act::Loop { deck: 1, beats };
        go(&mut t, Some(&s), 2_000.0, looped(4.0), 2_000.0).unwrap();
        let four = t.cues()[t.current(2_000.0).unwrap()].piece.clone().unwrap();
        assert_eq!(
            four.score,
            "tempo 120\n8 bars: wash amber @0.75 where desk + wash amber @0.75 where lounge + wash amber @0.75 where entrance + white 4000 @1 where kitchen"
        );
        go(&mut t, Some(&s), 4_000.0, looped(2.0), 4_000.0).unwrap();
        let two = t.cues()[t.current(4_000.0).unwrap()].piece.clone().unwrap();
        assert!(two.score.contains("@0.8 "), "{}", two.score);
        go(&mut t, Some(&s), 5_000.0, Act::LoopOut { deck: 1 }, 5_000.0).unwrap();
        let out = &t.cues()[t.current(5_000.0).unwrap()];
        assert_eq!(out.transition, EASED);
        assert_eq!(
            out.piece.as_ref().unwrap().name,
            t.playing(5_000.0).unwrap()
        );
        assert_eq!(
            t.queued(5_000.0).len(),
            3,
            "the drop's burst, its look and the outro"
        );
    }

    /// **The filter trims the room**: a low-pass dims it, a high-pass
    /// whitens it, open is the room as drawn.
    #[test]
    fn the_filter_trims_the_room() {
        assert_eq!(filter_trim(0.02), (1.0, 0.0));
        assert_eq!(filter_trim(-0.5), (0.8, 0.0));
        assert_eq!(filter_trim(1.0), (1.0, 0.85));
        let mut t = Timeline::default();
        t.ask(0.0, &wash("red", "wash #ff0000"), &square()).unwrap();
        let filter = Act::Filter {
            deck: 1,
            amount: -0.5,
        };
        go(&mut t, None, 1_000.0, filter, 1_000.0).unwrap();
        assert_eq!(glow(frame(&t, 999.0)[0]), Glow([1.0, 0.0, 0.0]));
        assert_eq!(glow(frame(&t, 1_000.0)[0]), Glow([0.8, 0.0, 0.0]));
    }

    /// **A deck's side is one of the room's tracks**, odd decks the first by
    /// name; a room of one track has no sides.
    #[test]
    fn a_decks_side() {
        assert_eq!(side(&square(), 1), " on desk");
        assert_eq!(side(&square(), 2), " on lounge");
        assert_eq!(side(&square(), 3), " on desk");
        assert_eq!(side(&square()[..2], 2), "");
    }

    /// **A hot cue is an accent on its side, once.**
    #[test]
    fn an_accent_rides_on_the_script() {
        let mut t = Timeline::default();
        t.ask(0.0, &wash("dark", "black"), &square()).unwrap();
        // square(): lights 0 and 1 on the lounge track, 2 and 3 on the desk.
        go(&mut t, None, 1_000.0, Act::HotCue { deck: 1 }, 1_000.0).unwrap();
        let f = frame(&t, 1_000.0);
        assert_eq!(glow(f[0]), Glow::DARK);
        assert!((glow(f[2]).level() - 0.5).abs() < 1e-9);
        assert_eq!(glow(frame(&t, 2_000.0)[2]), Glow::DARK, "two beats, once");
    }

    /// **A reaction that needs a track and has none changes nothing.**
    #[test]
    fn no_track_no_drop() {
        let mut t = Timeline::default();
        lit(&mut t);
        let before = t.clone();
        assert!(go(&mut t, None, 1_000.0, Act::BassIn { deck: 1 }, 1_000.0).is_err());
        assert_eq!(t, before);
    }
}
