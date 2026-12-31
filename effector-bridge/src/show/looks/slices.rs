//! A song planned as slices (`docs/house_lights.md` §6.9): each a look with
//! its settings, from a beat for so many. Its phases ([`super::phases`]) are
//! lit with its own looks ([`super::cast`]), and what surrounds its big
//! moments is chained:
//!
//! ```text
//! dark → wave speeding up, or flood → strobe (or dark) → the drop → pulse or wave
//! ```
//!
//! **Everything is counted back from what it leads to.** A build's flood is
//! full, its wave back at the glass and its strobe at the end of a round on
//! the beat the drop lands; every slice begins on a bar of its phase.

use super::cast::Cast;
use super::flood::ORDER;
use super::look::Look;
use super::phases::{leads_up, phases, Part, Phase};
use super::speed::{crossing, fall, fill};
use crate::show::arrange::{SectionMap, SongMap};
use crate::show::chain::rise;
use crate::show::library::{Genre, Section};
use crate::show::transition::Transition;

/// A bar, in beats.
const BAR: f64 = 4.0;
/// How long a dark is, at most, and how much more of a bare phase it takes in
/// rather than leave a scrap of it.
const DARK: f64 = 32.0;
const SCRAP: f64 = 16.0;
/// How many times a song goes dark, at most.
const DARKS: usize = 2;
/// How long a build is for the house to flood in it.
const LONG: f64 = 40.0;
/// About how long one look lasts in a phase that goes on, how long the room
/// rests between, and how long a rest at a song's ends goes before its two
/// colours trade places, in beats.
const LASTS: f64 = 64.0;
const RESTS: f64 = 16.0;
const TRADES: f64 = 32.0;

/// A stretch of a song with one look.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slice {
    pub beat: f64,
    pub beats: f64,
    /// The phase of the song it lights.
    pub phase: Phase,
    pub look: Look,
    pub transition: Transition,
    /// Why this look, here.
    pub why: &'static str,
}

/// How a look comes in when nothing else is asked: what hits is cut to, on
/// the beat; what eases is faded to.
fn into(look: Look) -> Transition {
    match look {
        Look::Base | Look::Rest { .. } | Look::Rolling { .. } => Transition::Fade(4.0),
        Look::Bounce { over, .. } if over >= 4.0 => Transition::Fade(2.0),
        Look::Dark | Look::Flood { .. } => Transition::Fade(2.0),
        _ => Transition::Cut,
    }
}

/// The slices as they are laid down, one after another from `at`.
struct Laid {
    out: Vec<Slice>,
    at: f64,
    phase: Phase,
}

impl Laid {
    /// Whether `look` is the one it has come to.
    fn shows(&self, look: Look) -> bool {
        self.out.last().is_some_and(|s| s.look == look)
    }

    fn put(&mut self, look: Look, beats: f64, why: &'static str) {
        self.put_by(look, beats, into(look), why);
    }

    fn put_by(&mut self, look: Look, beats: f64, transition: Transition, why: &'static str) {
        if beats <= 0.0 {
            return;
        }
        self.out.push(Slice {
            beat: self.at,
            beats,
            phase: self.phase,
            look,
            transition,
            why,
        });
        self.at += beats;
    }
}

/// The waves of a build of `beats`: slow, then twice as fast, then the
/// fastest for three bars, each back at the glass as the next begins.
fn rising(beats: f64, bpm: f64) -> [(f64, f64); 3] {
    let last = crossing(1.5, bpm);
    let fast = match beats >= 16.0 && last < 2.0 {
        true => 12.0,
        false => 0.0,
    };
    let slow = ((beats - fast) / 16.0).floor() * 8.0;
    [(4.0, slow), (2.0, beats - fast - slow), (1.5, fast)]
}

/// The end of the phase before the biggest drop: near silence is dark, and a
/// rise with no silence is the strobe. `None` where the phase is dark itself
/// or too short to give any away.
fn climax(p: &Part, darks: usize) -> Option<(Look, f64)> {
    if p.phase == Phase::Bare {
        return None;
    }
    let hush = (p.hush / BAR).floor().min(2.0) * BAR;
    if hush > 0.0 && hush < p.beats && darks < DARKS {
        return Some((Look::Dark, hush));
    }
    match p.beats {
        b if b >= 32.0 => Some((Look::Strobe, 16.0)),
        b if b >= 16.0 => Some((Look::Strobe, 8.0)),
        _ => None,
    }
}

/// Which bare phases go dark: the one the biggest drop comes out of, then the
/// first others that lead into something loud.
fn darks(parts: &[Part]) -> Vec<usize> {
    let peak = parts.iter().position(|p| p.peak).unwrap_or(parts.len());
    let mut of: Vec<usize> = (0..parts.len())
        .filter(|&i| parts[i].phase == Phase::Bare && leads_up(parts, i))
        .collect();
    let to_peak = |i: usize| (i + 1..=peak).all(|n| n == peak || parts[n].phase == Phase::Build);
    of.sort_by_key(|&i| (!(i < peak && to_peak(i)), i));
    of.truncate(DARKS);
    of
}

/// Where a stretch from `at` to `end` is best cut, about `wanted` beats in
/// and never under half or over half as much again: on the phrase line of
/// the song nearest, else there. `end` when what is left is no more than
/// that.
fn cut(at: f64, end: f64, wanted: f64, lines: &[f64]) -> f64 {
    if end - at <= 1.5 * wanted {
        return end;
    }
    let off = |l: &f64| (l - at - wanted).abs();
    let near = |l: &&f64| off(l) <= wanted / 2.0 && end - **l >= 32.0;
    let line = lines
        .iter()
        .filter(near)
        .min_by(|a, b| off(a).total_cmp(&off(b)));
    line.copied().unwrap_or(at + wanted)
}

/// `sections` of `map`, each with its kind and in order, as slices, one after
/// another to the song's end.
pub fn slices(map: &SongMap, sections: &[(Section, SectionMap)]) -> Vec<Slice> {
    let genre = map.genre.as_deref().and_then(Genre::parse);
    let bpm = map.bpm;
    let parts = phases(sections, rise(genre));
    let cast = Cast::of_song(map.track.as_deref(), genre, bpm, &parts);
    let lines: Vec<f64> = sections.iter().map(|(_, s)| s.beat).collect();
    let dark = darks(&parts);
    let mut gone_dark = dark.len();
    let mut l = Laid {
        out: Vec::new(),
        at: 0.0,
        phase: Phase::Open,
    };
    for (i, p) in parts.iter().enumerate() {
        (l.at, l.phase) = (p.beat, p.phase);
        let after_loud = i > 0 && parts[i - 1].phase.is_loud();
        let next = parts.get(i + 1);
        let to_loud = next.is_some_and(|n| n.phase.is_loud());
        let end = next
            .is_some_and(|n| n.peak)
            .then(|| climax(p, gone_dark))
            .flatten();
        let left = p.beats - end.map_or(0.0, |(_, beats)| beats);
        let until = p.beat + left;
        // One look to `end`, the room resting after something loud and
        // between stretches of it.
        let rested = |l: &mut Laid, look: Look, end: f64, why| {
            let mut resting = after_loud;
            while l.at < end {
                let to = cut(l.at, end, if resting { RESTS } else { LASTS }, &lines);
                match resting {
                    true => l.put(cast.rest(false), to - l.at, "a rest: low and slow"),
                    false => l.put(look, to - l.at, why),
                }
                resting = !resting;
            }
        };
        // The song's relief, a rest and its two colours, in turn, to the
        // phase's end.
        let goes_on = |l: &mut Laid, why| {
            let turns = [
                (cast.relief(), LASTS),
                (cast.rest(false), RESTS),
                (cast.chorus(), LASTS),
            ];
            for (look, wanted) in turns.into_iter().cycle() {
                if l.at >= until {
                    break;
                }
                if l.shows(look) {
                    continue;
                }
                let to = cut(l.at, until, wanted, &lines);
                l.put(look, to - l.at, why);
            }
        };
        // The room at rest to the phase's end, its two colours trading places.
        let at_rest = |l: &mut Laid, why| {
            let mut traded = false;
            while l.at < until {
                let to = cut(l.at, until, TRADES, &lines);
                l.put(cast.rest(traded), to - l.at, why);
                traded = !traded;
            }
        };
        // A drop out of the dark falls as the biggest does.
        let rises_from_dark = |i: usize| {
            dark.iter()
                .any(|&d| d < i && parts[d + 1..i].iter().all(|p| !p.phase.is_loud()))
        };
        match p.phase {
            Phase::Open => at_rest(&mut l, "the way in: the room at rest"),
            Phase::Close => at_rest(&mut l, "the way out: back to rest"),
            Phase::Bare => {
                let low = match dark.contains(&i) {
                    true if left <= DARK + SCRAP => left,
                    true => DARK,
                    false => 0.0,
                };
                rested(
                    &mut l,
                    cast.bare(),
                    until - low,
                    "the beat has gone: slow and wide",
                );
                l.put(
                    Look::Dark,
                    low,
                    "nothing under it: dark, so that what comes lands",
                );
            }
            Phase::Verse | Phase::Groove
                if after_loud && to_loud && left <= LASTS && !cast.is_slow() =>
            {
                l.put(
                    cast.verse(),
                    left,
                    "between two loud parts: white, going along",
                )
            }
            Phase::Calm | Phase::Verse | Phase::Groove => {
                let (look, why) = match p.phase {
                    Phase::Calm => (cast.calm(), "quiet: the slowest wave"),
                    Phase::Verse => (cast.verse(), "a verse: the wave picks up"),
                    _ => (cast.groove(p), "the beat alone: this song's step"),
                };
                rested(&mut l, look, until, why);
            }
            Phase::Build if cast.is_slow() => l.put(cast.verse(), left, "a slow song's lift"),
            Phase::Build => match fill(ORDER.len(), left, bpm).filter(|_| left >= LONG) {
                Some(each) => {
                    let floods = each * ORDER.len() as f64;
                    l.put(
                        cast.bounce(cast.rising(), 4.0),
                        left - floods,
                        "the build begins",
                    );
                    let flood = Look::Flood {
                        colour: cast.rising(),
                        each,
                    };
                    l.put(flood, floods, "a long build: full on its last beat");
                }
                None => {
                    for (over, beats) in rising(left, bpm) {
                        l.put(
                            cast.bounce(cast.rising(), over),
                            beats,
                            "the build climbs, faster as it goes",
                        );
                    }
                }
            },
            Phase::Drop if p.peak => {
                // Out of the dark it is let ring; off the strobe it is quick.
                let dim = l.out.last().is_some_and(|s| s.look == Look::Dark);
                let over = fall(if dim { 8.0 } else { 4.0 }, bpm);
                let red = cast.is_red();
                l.put(Look::Drop { over, red }, over, "the biggest drop lands");
                let to = cut(l.at, until, LASTS, &lines);
                l.put(cast.peak(), to - l.at, "the peak of the song");
                if !l.shows(cast.chorus()) {
                    let to = cut(l.at, until, LASTS, &lines);
                    l.put(
                        cast.chorus(),
                        to - l.at,
                        "the peak goes on: this song's two colours",
                    );
                }
                goes_on(&mut l, "the peak goes on");
            }
            Phase::Chorus | Phase::Drop => {
                let (look, why) = match p.phase {
                    Phase::Chorus => (cast.chorus(), "the chorus: this song's two colours"),
                    _ => (cast.drop(p), "a drop, held back for the big one"),
                };
                if p.phase == Phase::Drop && rise(genre) > 0.0 && rises_from_dark(i) {
                    let over = fall(8.0, bpm);
                    let red = cast.is_red();
                    l.put(
                        Look::Drop { over, red },
                        over,
                        "out of the dark, a drop lands",
                    );
                }
                if !l.shows(look) {
                    let to = cut(l.at, until, LASTS, &lines);
                    l.put(look, to - l.at, why);
                }
                goes_on(&mut l, "it goes on");
            }
        }
        if let Some((look, beats)) = end {
            let why = match look {
                Look::Dark => "it falls silent: dark, then the drop",
                _ => "the climax before the drop",
            };
            gone_dark += usize::from(look == Look::Dark);
            l.put_by(look, beats, Transition::Cut, why);
        }
    }
    l.out
}
