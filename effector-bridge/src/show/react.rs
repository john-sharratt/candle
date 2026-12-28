//! The room answering the DJ's hands (`docs/house_lights.md` §6.6): each
//! thing done at the controller, as the deck reader and the mixer saw it, is
//! a [`Reaction`] at the instant it lands — the next sixteenth on the deck's
//! grid, so a bass brought back on the downbeat hits on the downbeat — and
//! [`react`] turns it into a change of the timeline.
//!
//! | The DJ does | The room does |
//! |---|---|
//! | kills the bass on the deck on air | the breakdown: dark, one slow beam |
//! | brings the bass back | the drop: the hit, and the track's own show from where it is |
//! | loops | a beam turning once a loop, brighter each time the loop halves: the loop played as a build |
//! | lets the loop go | the hit, and the track's own show from where it is |
//! | sweeps the filter | a low-pass takes the room's brightness away, a high-pass whitens it |
//! | fires a hot cue | a white accent on that deck's side |
//! | brings a deck up across a blend | the incoming track's colour rises on its side with its fader |
//! | loads the next track | its colour, faint, on its deck's side |
//! | sees the new year in | every light out at the stroke, and slowly back |
//!
//! A deck's **side** is one of the room's tracks: decks 1 and 3 the first
//! by name, 2 and 4 the second — as the crossfader puts them left and right.
//! A room with one track has no sides, and its whole room is each deck's.
//!
//! Pure: a timeline, the track on air and a reaction in; the timeline changed.

use std::collections::BTreeSet;
use std::hash::{DefaultHasher, Hash, Hasher};

use serde::{Deserialize, Serialize};

use super::arrange::{arrange, Planned, SongMap};
use super::conductor::When;
use super::library::catalog::ALL;
use super::library::{pick, Genre, Section};
use super::light::Light;
use super::palette::{of_track, Palette};
use super::score::MAX_TEMPO;
use super::timeline::{Piece, Timeline};
use super::transition::Transition;

/// The slot a blend's incoming colour rides in.
pub const BLEND: &str = "blend";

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
    /// How much of `deck`, coming in across a blend, the room hears, `0..=1`,
    /// in the colour of its track's `key` and `genre`; 0 ends the blend.
    Blend {
        deck: u8,
        air: f64,
        #[serde(default)]
        key: Option<String>,
        #[serde(default)]
        genre: Option<String>,
    },
    /// Midnight: the room out at the stroke and back over `over_ms`.
    Midnight { over_ms: f64 },
    /// A track loaded on `deck` and not yet up, in the colour of its `key`
    /// and `genre`; `loaded:
    /// false` when it is up or gone.
    Hint {
        deck: u8,
        loaded: bool,
        #[serde(default)]
        key: Option<String>,
        #[serde(default)]
        genre: Option<String>,
    },
}

/// The slot a hot cue's accent on `deck` rides in.
pub fn cue_slot(deck: u8) -> String {
    format!("cue{deck}")
}

/// The slot the hint of what `deck` has loaded rides in.
pub fn hint_slot(deck: u8) -> String {
    format!("hint{deck}")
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
        b if b >= 16.0 => 0.45,
        b if b >= 8.0 => 0.55,
        b if b >= 4.0 => 0.65,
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
        a if a < 0.0 => (1.0 + 0.8 * a, 0.0),
        a => (1.0, 0.85 * a),
    }
}

fn tempo(song: Option<&SongMap>) -> f64 {
    song.map_or(120.0, |s| s.bpm).clamp(40.0, MAX_TEMPO)
}

/// The colours of a track in `key`, its genre as its map names it.
fn of_named(key: Option<&str>, genre: Option<&str>) -> Palette {
    of_track(key, genre.and_then(Genre::parse))
}

fn palette(song: Option<&SongMap>) -> Palette {
    of_named(
        song.and_then(|s| s.key.as_deref()),
        song.and_then(|s| s.genre.as_deref()),
    )
}

fn seed(song: Option<&SongMap>) -> u64 {
    let mut h = DefaultHasher::new();
    song.and_then(|s| s.track.as_deref())
        .unwrap_or("")
        .hash(&mut h);
    h.finish()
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
            let genre = song.and_then(|s| s.genre.as_deref()).and_then(Genre::parse);
            let entry = pick(Section::Breakdown, 0.2, genre, seed(song), &[])
                .filter(|e| e.repeat)
                .or_else(|| {
                    ALL.iter()
                        .find(|e| e.repeat && e.sections.contains(&Section::Breakdown))
                })
                .ok_or("the library has no breakdown")?;
            t.clear_from(at);
            t.ask(
                now,
                &Planned {
                    name: entry.name.to_string(),
                    score: entry.score(bpm, colours),
                    when: When::At { ms: at },
                    repeat: true,
                    transition: Transition::Fade(1.0),
                },
                lights,
            )?;
            Ok(format!("the bass is out: the breakdown ({})", entry.name))
        }
        Act::BassIn { .. } | Act::LoopOut { .. } => {
            let song = song.ok_or("no track is on air to light from")?;
            relight(t, song, at, now, Transition::Hit, lights)?;
            Ok(match a {
                Act::BassIn { .. } => "the bass is back: the drop".into(),
                _ => "the loop is let go: the hit".into(),
            })
        }
        Act::Loop { beats, .. } => {
            let beats = beats.clamp(0.25, 64.0);
            let level = loop_level(beats);
            let text = format!(
                "{beats} beats: beam {{a}} width 40 turn {beats} @{level} kick .5 + wash {{b}} @{wash:.2}",
                wash = level * 0.15
            );
            let p = piece("loop", bpm, colours, &text, lights)?;
            t.clear_from(at);
            t.ask(
                now,
                &Planned {
                    name: p.name,
                    score: p.score,
                    when: When::At { ms: at },
                    repeat: true,
                    transition: Transition::Cut,
                },
                lights,
            )?;
            Ok(format!("a loop of {beats} beats: a turn a loop at {level}"))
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
            let text = format!("1/2 beat: wash white @1>0{}", side(lights, *deck));
            let p = piece("hot cue", bpm, colours, &text, lights)?;
            t.overlay(now, at, &cue_slot(*deck), Some(p), false);
            Ok(format!("a hot cue on deck {deck}: an accent on its side"))
        }
        Act::Blend {
            deck,
            air,
            key,
            genre,
        } => {
            if *air < 0.1 {
                t.overlay(now, at, BLEND, None, false);
                return Ok(format!("deck {deck}'s blend is over"));
            }
            let level = (air.clamp(0.0, 1.0) * 0.7 * 100.0).round() / 100.0;
            let text = format!("1 bar: wash {{a}} @{level}{}", side(lights, *deck));
            let p = piece(
                "blend",
                bpm,
                of_named(key.as_deref(), genre.as_deref()),
                &text,
                lights,
            )?;
            t.overlay(now, at, BLEND, Some(p), true);
            t.overlay(now, at, &hint_slot(*deck), None, false);
            Ok(format!(
                "deck {deck} comes in: its colour at {level} on its side"
            ))
        }
        Act::Hint {
            deck,
            loaded,
            key,
            genre,
        } => {
            if !loaded {
                t.overlay(now, at, &hint_slot(*deck), None, false);
                return Ok(format!("deck {deck} has nothing waiting"));
            }
            let text = format!("1 bar: wash {{a}} @.15{}", side(lights, *deck));
            let p = piece(
                "hint",
                bpm,
                of_named(key.as_deref(), genre.as_deref()),
                &text,
                lights,
            )?;
            t.overlay(now, at, &hint_slot(*deck), Some(p), true);
            Ok(format!(
                "deck {deck} has a track waiting: its colour, faint, on its side"
            ))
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
            act: Act::Blend {
                deck: 2,
                air: 0.5,
                key: Some("8A".into()),
                genre: Some("trance".into()),
            },
        };
        let json = serde_json::to_string(&x).unwrap();
        assert_eq!(
            json,
            r#"{"at_ms":1000.0,"act":"blend","deck":2,"air":0.5,"key":"8A","genre":"trance"}"#
        );
        assert_eq!(serde_json::from_str::<Reaction>(&json).unwrap(), x);
        let k: Reaction = serde_json::from_str(r#"{"at_ms":5,"act":"bass_out","deck":1}"#).unwrap();
        assert_eq!(k.act, Act::BassOut { deck: 1 });
    }

    /// **The bass out is the breakdown from its sixteenth, everything the
    /// track had scheduled let go; the bass back is the drop**: a hit at its
    /// sixteenth, and the track lit on from there.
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
        let breakdown = t.playing(9_200.0).unwrap().to_string();
        assert!(ALL
            .iter()
            .any(|e| e.name == breakdown && e.sections.contains(&Section::Breakdown)));
        let bass_in = Act::BassIn { deck: 1 };
        go(&mut t, Some(&s), 12_000.0, bass_in, 11_950.0).unwrap();
        let back = &t.cues()[t.current(12_000.0).unwrap()];
        assert_eq!((back.start, back.transition), (12_000.0, Transition::Hit));
        let queued: Vec<f64> = t.queued(12_000.0).into_iter().map(|(_, at)| at).collect();
        assert_eq!(queued, [24_000.0], "the outro, where the track has it");
    }

    /// **A loop is a beam a turn a loop, brighter each halving**; let go, the
    /// hit and the track again.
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
            "tempo 120\n4 beats: beam hue:294 width 40 turn 4 @0.65 kick .5 + wash hue:114 @0.10"
        );
        go(&mut t, Some(&s), 4_000.0, looped(2.0), 4_000.0).unwrap();
        let two = t.cues()[t.current(4_000.0).unwrap()].piece.clone().unwrap();
        assert!(two.score.contains("turn 2 @0.8 "), "{}", two.score);
        go(&mut t, Some(&s), 5_000.0, Act::LoopOut { deck: 1 }, 5_000.0).unwrap();
        let out = &t.cues()[t.current(5_000.0).unwrap()];
        assert_eq!(out.transition, Transition::Hit);
        assert_eq!(
            out.piece.as_ref().unwrap().name,
            t.playing(5_000.0).unwrap()
        );
        assert_eq!(
            t.queued(5_000.0).len(),
            4,
            "the drop, its look, the fill and the outro"
        );
    }

    /// **The filter trims the room**: a low-pass dims it, a high-pass
    /// whitens it, open is the room as drawn.
    #[test]
    fn the_filter_trims_the_room() {
        assert_eq!(filter_trim(0.02), (1.0, 0.0));
        assert_eq!(filter_trim(-0.5), (0.6, 0.0));
        assert_eq!(filter_trim(1.0), (1.0, 0.85));
        let mut t = Timeline::default();
        t.ask(0.0, &wash("red", "wash #ff0000"), &square()).unwrap();
        let filter = Act::Filter {
            deck: 1,
            amount: -0.5,
        };
        go(&mut t, None, 1_000.0, filter, 1_000.0).unwrap();
        assert_eq!(glow(frame(&t, 999.0)[0]), Glow([1.0, 0.0, 0.0]));
        assert_eq!(glow(frame(&t, 1_000.0)[0]), Glow([0.6, 0.0, 0.0]));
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

    /// **A hot cue is a white accent on its side, once; a blend's colour
    /// rides its side with the fader and takes the hint's place.**
    #[test]
    fn accents_and_blends_ride_on_the_script() {
        let mut t = Timeline::default();
        t.ask(0.0, &wash("dark", "black"), &square()).unwrap();
        // square(): lights 0 and 1 on the lounge track, 2 and 3 on the desk.
        go(&mut t, None, 1_000.0, Act::HotCue { deck: 1 }, 1_000.0).unwrap();
        let f = frame(&t, 1_000.0);
        assert_eq!((glow(f[0]), glow(f[2])), (Glow::DARK, Glow::WHITE));
        assert_eq!(glow(frame(&t, 1_250.0)[2]), Glow::DARK, "half a beat, once");
        let hint = Act::Hint {
            deck: 2,
            loaded: true,
            key: Some("8A".into()),
            genre: Some("trance".into()),
        };
        go(&mut t, None, 2_000.0, hint, 2_000.0).unwrap();
        assert!((glow(frame(&t, 2_000.0)[0]).level() - 0.15).abs() < 1e-9);
        let blend = |air: f64| Act::Blend {
            deck: 2,
            air,
            key: Some("8A".into()),
            genre: Some("trance".into()),
        };
        go(&mut t, None, 3_000.0, blend(1.0), 3_000.0).unwrap();
        let b = glow(frame(&t, 3_000.0)[0]);
        assert!(
            (b.level() - 0.7).abs() < 1e-9,
            "the blend alone, the hint gone"
        );
        assert_eq!(
            glow(frame(&t, 3_000.0)[2]),
            Glow::DARK,
            "the other side untouched"
        );
        go(&mut t, None, 4_000.0, blend(0.0), 4_000.0).unwrap();
        assert_eq!(glow(frame(&t, 4_000.0)[0]), Glow::DARK);
    }

    /// **A track is one colour from the deck it waits on to its own show**:
    /// the hint and the blend take its genre's part of the wheel, as its
    /// arrangement does.
    #[test]
    fn a_track_coming_in_is_its_own_colour() {
        let trance = Glow::hue(of_track(Some("3B"), Some(Genre::Trance)).a.round());
        assert_ne!(trance, Glow::hue(of_track(Some("3B"), None).a.round()));
        let (key, genre) = (Some("3B".to_string()), Some("trance".to_string()));
        let hint = Act::Hint {
            deck: 2,
            loaded: true,
            key: key.clone(),
            genre: genre.clone(),
        };
        let blend = Act::Blend {
            deck: 2,
            air: 1.0,
            key,
            genre,
        };
        for (act, level) in [(hint, 0.15), (blend, 0.7)] {
            let mut t = Timeline::default();
            t.ask(0.0, &wash("dark", "black"), &square()).unwrap();
            go(&mut t, None, 1_000.0, act, 1_000.0).unwrap();
            let (got, want) = (glow(frame(&t, 1_000.0)[0]).0, trance.0);
            for (g, w) in got.iter().zip(want) {
                assert!((g - w * level).abs() < 1e-9, "{got:?} of {want:?}");
            }
        }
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
