//! The transition planner (§5.3): from both tracks' phrase maps, their keys,
//! tempos and the energy step between them, where to leave the playing track,
//! how to mix the next one in, and every move of it on the beat.
//!
//! The next track always enters from its first beat, which rekordbox cues on
//! load, so the plan needs no seek. Every move lands on a bar.
//!
//! A blend is mixed as DJs mix one (`docs/zenj.md` §5.3): it starts on a
//! phrase of the playing track and lasts as long as its outro — up to 32
//! bars, the length real mixes cluster at in multiples of 32 beats — the
//! next one's intro looped on its opening bars to fill it when shorter; the
//! next comes in with its bass out, key locked and synced, the two tempos
//! meeting in the middle; the bass swaps in one move on the phrase boundary
//! nearest half way, so two basslines never play together; and after the
//! swap the playing track's highs and mids give way as its fader comes down.

use super::entry::{entry, Entry};
use crate::control::{Band, Button, Knob};
use crate::music::{PhraseKind, Profile};
use crate::plan::{Move, Plan, Step, Style};

/// The fewest beats between now and the transition's start: time to load,
/// cue and arm.
pub const LEAD: f64 = 32.0;

/// A blend's length bounds, in beats: four bars to 32.
pub const BLEND_MIN: u32 = 16;
pub const BLEND_MAX: u32 = 128;
/// A blend's length when neither track's phrases say: 16 bars.
const BLEND_DEFAULT: u32 = 64;
/// A phrase, in beats: what a blend's length and its bass swap land on.
const PHRASE: u32 = 16;
/// Where the playing track's highs and mids end up as it gives way.
const HIGH_OUT: f32 = 0.2;
const MID_OUT: f32 = 0.3;

/// The tempo gap past which a pair is not blended: one of them would be
/// stretched audibly for the length of the blend. Real mixes stay inside
/// it — 94.5% of tempo changes under 10% (Kim et al., ISMIR 2020) — and the
/// next is key locked, so its key holds while its tempo moves.
const TEMPO_BLEND: f32 = 0.08;
/// The tempo gap a pair ridden to meet in the middle may blend across: each
/// track stays within 6% of its own tempo, short of where a stretch is heard.
/// Only when the playing deck has the beats before the start to ride half of
/// it unheard.
const TEMPO_RIDE: f32 = 0.12;
/// Where a filter sweep takes the playing track's filter, and where the next
/// one's starts from.
const SWEEP_LOW: f32 = 0.1;
/// How long the next is filtered in over after a sweep, in beats.
const SWEEP_IN: f64 = 8.0;
/// The energy rise past which the next comes in on a cut.
const ENERGY_CUT: f32 = 0.25;
/// The least tempo gap a blend rides out: under a BPM, the sync alone is
/// not heard.
const RIDE_MIN: f32 = 1.0;
/// How slowly a tempo is ridden, in beats per BPM: one BPM every eight bars
/// goes unnoticed on a dancefloor.
const RIDE_BEATS_PER_BPM: f64 = 32.0;

/// How long a ride of `bpm` BPM takes, in beats.
pub fn ride_beats(bpm: f32) -> f64 {
    bpm.abs() as f64 * RIDE_BEATS_PER_BPM
}

/// `beats` at a tempo riding from `a` to `b`, in seconds.
pub fn seconds(beats: f64, a: f32, b: f32) -> f64 {
    beats * 60.0 / ((a + b) as f64 / 2.0)
}

/// What the planner is given.
pub struct Pair<'a> {
    pub from: &'a Profile,
    pub from_deck: u8,
    pub to: &'a Profile,
    pub to_deck: u8,
    /// The playing track's beat now.
    pub now: f64,
    /// The night's target energy now, `0..=1`: where the next enters.
    pub night: f32,
    /// The channel level the next comes in at: full, or the ambience's
    /// background before the doors.
    pub level: f32,
    /// Whether the playing track may be left before its outro, for a next
    /// that blends ([`early_out`]).
    pub early: bool,
}

/// How far into a track it may first be left early, in milliseconds: long
/// enough to have been heard.
pub const HEARD_MS: f64 = 120_000.0;

/// Where `track` may be left before its outro: the end of the first chorus
/// to finish past `earliest` and past [`HEARD_MS`]. The crowd has had what
/// it came for, and what follows a chorus is thinner, so the next lies over
/// it. None when no chorus is left to end there.
pub fn early_out(track: &Profile, earliest: f64) -> Option<u32> {
    let from = earliest.max(track.grid.beat_at(HEARD_MS));
    track
        .phrases
        .windows(2)
        .filter(|w| w[0].kind == PhraseKind::Chorus && w[1].kind != PhraseKind::Chorus)
        .map(|w| w[1].start)
        .find(|&b| b as f64 >= from)
}

/// The length of a blend that leaves `track` early at `start`: over before
/// its next chorus, 16 bars at most, in whole phrases.
fn early_len(track: &Profile, start: u32) -> u32 {
    let clear = track
        .phrase_from(PhraseKind::Chorus, start)
        .map_or(left_after(track, start), |p| p.start - start);
    (clear / PHRASE * PHRASE).clamp(BLEND_MIN, BLEND_DEFAULT)
}

/// How far apart two tempos are, allowing half and double time.
pub fn tempo_gap(a: f32, b: f32) -> f32 {
    [b, b * 2.0, b / 2.0]
        .iter()
        .map(|x| (x / a - 1.0).abs())
        .fold(f32::INFINITY, f32::min)
}

/// The phrase boundary of `track` where the transition starts: its outro if
/// it has one far enough ahead, else the last boundary that leaves `room`
/// beats of track after it, else the first boundary past `earliest`.
fn out_point(track: &Profile, earliest: f64, room: u32) -> u32 {
    let earliest_beat = earliest.ceil().max(0.0) as u32;
    if let Some(outro) = track
        .phrases
        .iter()
        .rev()
        .find(|p| p.kind == PhraseKind::Outro && p.start >= earliest_beat)
    {
        return outro.start;
    }
    let total = track.beats();
    let bounds = track.boundaries();
    bounds
        .iter()
        .rev()
        .find(|&&b| b >= earliest_beat && b + room <= total)
        .or_else(|| bounds.iter().find(|&&b| b >= earliest_beat))
        .copied()
        .unwrap_or_else(|| {
            // Past the last boundary: the next bar.
            earliest_beat.div_ceil(4) * 4
        })
}

/// How many beats the playing track has from `start` to its end.
fn left_after(track: &Profile, start: u32) -> u32 {
    track.beats().saturating_sub(start)
}

/// The blend's length: the playing track's outro, within bounds, in whole
/// phrases once there are two and whole bars below; with no phrases to go
/// by, [`BLEND_DEFAULT`]. The next track's entry loop fills it, however short
/// its lead-in.
fn blend_len(from: &Profile, start: u32) -> u32 {
    let outro = from
        .phrases
        .iter()
        .find(|p| p.start == start && p.kind == PhraseKind::Outro)
        .map(|p| p.beats())
        .unwrap_or(left_after(from, start));
    let len = match from.phrases.is_empty() {
        true => BLEND_DEFAULT,
        false => outro,
    }
    .clamp(BLEND_MIN, BLEND_MAX);
    match len >= 2 * PHRASE {
        true => len / PHRASE * PHRASE,
        false => len / 4 * 4,
    }
}

/// Where in a blend of `len` beats the bass swaps: the phrase boundary
/// nearest half way, or the bar nearest it in a blend shorter than two
/// phrases.
fn swap_at(len: u32) -> u32 {
    match len >= 2 * PHRASE {
        true => {
            ((len as f64 / 2.0 / PHRASE as f64).round() as u32 * PHRASE).clamp(PHRASE, len - PHRASE)
        }
        false => len / 2 / 4 * 4,
    }
}

/// The first bar after the playing track's beat `now`.
pub fn first_bar(now: f64) -> f64 {
    (now / 4.0).floor() * 4.0 + 4.0
}

/// Whether a pair `gap` apart may blend: within 8%, or within 12% when the
/// two meet in the middle and the playing deck has the beats before a blend's
/// start to ride its half unheard.
fn blendable(pair: &Pair<'_>, gap: f32) -> bool {
    let (a, b) = (pair.from.grid.bpm, pair.to.grid.bpm);
    if gap <= TEMPO_BLEND {
        return true;
    }
    if (b / a - 1.0).abs() > TEMPO_RIDE {
        return false;
    }
    let start = out_point(pair.from, pair.now + LEAD, BLEND_DEFAULT) as f64;
    start - ride_beats((a - b) / 2.0) >= first_bar(pair.now)
}

/// The style for the pair, and why.
pub fn style(pair: &Pair<'_>) -> (Style, String) {
    let (a, b) = (pair.from, pair.to);
    let gap = tempo_gap(a.grid.bpm, b.grid.bpm);
    let keys = match (a.key, b.key) {
        (Some(x), Some(y)) => Some(x.fit(y)),
        _ => None,
    };
    let rise = b.energy - a.energy;
    if !blendable(pair, gap) {
        return (
            Style::FilterSweep,
            format!(
                "{:.0} → {:.0} BPM is too far to blend: filter out, then in",
                a.grid.bpm, b.grid.bpm
            ),
        );
    }
    if keys.is_some_and(|k| !k.mixes()) {
        let (x, y) = (a.key.unwrap(), b.key.unwrap());
        return (
            Style::EchoOut,
            format!("{x} → {y} clash: echo out rather than lay them together"),
        );
    }
    if rise >= ENERGY_CUT {
        return (
            Style::Cut,
            format!("a lift of {rise:.2}: cut in on the phrase"),
        );
    }
    let has_outro = a.phrases.iter().any(|p| p.kind == PhraseKind::Outro);
    let has_intro = b
        .phrases
        .first()
        .is_some_and(|p| p.kind == PhraseKind::Intro);
    if !a.phrases.is_empty() && !has_outro && !has_intro {
        return (
            Style::EchoOut,
            "no outro and no intro to lay together: echo out".into(),
        );
    }
    let key_line = match keys {
        Some(k) => format!(" ({:?} keys)", k).to_lowercase(),
        None => String::new(),
    };
    (Style::Blend, format!("outro over intro{key_line}"))
}

fn at(at: f64, act: Move) -> Step {
    Step { at, act }
}

/// Where the next enters: at an entry point, looped there while the blend
/// fills; or run straight from a beat, for a next that must reach a beat of
/// its own at a set time (`landing`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Enter {
    Looped(Entry),
    Run(u32),
}

/// The moves that bring deck `b` in as `enter` says, the next starting at
/// `s`: the cued deck sought to where it enters; looped, its loop set there
/// — stems muted when the loop is not clean of itself — before it is
/// synced, and the loop left half way through its last pass, the stems back
/// with it.
fn entering(enter: &Enter, b: u8, s: f64) -> Vec<Step> {
    let mut out = Vec::new();
    let from = match enter {
        Enter::Looped(e) => e.at,
        Enter::Run(beat) => *beat,
    };
    if from > 0 {
        out.push(at(
            s - 24.0,
            Move::Seek {
                deck: b,
                beat: from,
            },
        ));
    }
    let Enter::Looped(e) = enter else {
        return out;
    };
    out.push(at(
        s - 16.0,
        Move::Loop {
            deck: b,
            beats: e.beats,
        },
    ));
    let exit = s + (e.passes * e.beats + e.beats / 2) as f64;
    let stems = [Button::StemVocal(b), Button::StemInst(b)];
    if e.stems {
        out.extend(stems.map(|button| at(s - 16.0, Move::Press { button })));
    }
    out.push(at(exit, Move::ExitLoop { deck: b }));
    if e.stems {
        out.extend(stems.map(|button| at(exit, Move::Press { button })));
    }
    out
}

/// The tempo rides of a synced next: the two tracks meet in the middle, so
/// neither is stretched by the whole gap. The playing track rides to the
/// midpoint before the next comes in, arriving as it starts; the next, synced
/// to it, plays at the midpoint while they overlap (`len` beats — a blend,
/// an echo's tail, a cut's) and rides back to its own tempo once alone. Each ride moves a BPM every eight bars, or as fast as the beats
/// before the start allow. None for a pair under a BPM apart, or matched at
/// half or double time.
fn rides(pair: &Pair<'_>, s: f64, len: f64) -> Vec<Step> {
    let (a, b) = (pair.from.grid.bpm, pair.to.grid.bpm);
    if (a - b).abs() < RIDE_MIN || (b / a - 1.0).abs() > TEMPO_RIDE {
        return Vec::new();
    }
    let mid = (a + b) / 2.0;
    let from = (s - ride_beats(a - mid)).max(first_bar(pair.now)).min(s);
    let after = ride_beats(mid - b);
    let mut out = vec![at(
        s + len,
        Move::Ride {
            deck: pair.to_deck,
            bpm: b,
            seconds: seconds(after, mid, b),
        },
    )];
    if from < s {
        out.push(at(
            from,
            Move::Ride {
                deck: pair.from_deck,
                bpm: mid,
                seconds: seconds(s - from, a, mid),
            },
        ));
    }
    out
}

/// The plan for `pair`.
pub fn plan(pair: &Pair<'_>) -> Plan {
    let (style, mut why) = style(pair);
    let gap = tempo_gap(pair.from.grid.bpm, pair.to.grid.bpm);
    let early = match pair.early && style == Style::Blend && gap <= TEMPO_BLEND {
        true => early_out(pair.from, pair.now + LEAD),
        false => None,
    };
    let (start, len) = match early {
        Some(start) => {
            why = format!("they beat-mix: out after the chorus, {why}");
            (start, early_len(pair.from, start))
        }
        None => {
            let room = match style {
                Style::Blend => BLEND_DEFAULT,
                _ => 8,
            };
            let start = out_point(pair.from, pair.now + LEAD, room);
            (start, blend_len(pair.from, start))
        }
    };
    let enter = match style {
        Style::Blend => Enter::Looped(entry(pair.to, len, pair.night)),
        _ => Enter::Run(0),
    };
    let mut p = build(pair, style, why, start, len, &enter);
    // A synced next meets the playing one in the middle whatever the style;
    // a sweep's comes in at its own tempo.
    let together = match style {
        Style::Blend => len as f64,
        Style::FilterSweep => return p,
        _ => p.end - p.start,
    };
    p.steps.extend(rides(pair, p.start, together));
    p.steps.sort_by(|x, y| x.at.total_cmp(&y.at));
    p
}

/// The plan for `pair` mixed in `style` for `why`, the next starting on the
/// playing track's beat `start` and entering as `enter` says; a blend lasts
/// `len` beats. No tempo rides: the caller adds the ones it needs.
pub fn build(
    pair: &Pair<'_>,
    style: Style,
    why: String,
    start: u32,
    len: u32,
    enter: &Enter,
) -> Plan {
    let (a, b) = (pair.from_deck, pair.to_deck);
    let s = start as f64;
    let low = |deck| Knob::Eq(deck, Band::Low);
    let mid = |deck| Knob::Eq(deck, Band::Mid);
    let high = |deck| Knob::Eq(deck, Band::High);
    // Before any style: the next deck silent, key locked, and synced — or,
    // too far in tempo to meet the playing one, at its own tempo.
    let tempo = match style {
        Style::FilterSweep => Move::Own { deck: b },
        _ => Move::Match { deck: b },
    };
    let mut steps = vec![
        at(s - 16.0, Move::KeyLock { deck: b }),
        at(s - 16.0, tempo),
        at(
            s - 16.0,
            Move::Set {
                knob: Knob::Fader(b),
                to: 0.0,
            },
        ),
        at(
            s - 16.0,
            Move::Set {
                knob: Knob::Filter(b),
                to: 0.5,
            },
        ),
    ];
    // Sought, and looped, after the key lock, before it is synced.
    steps.splice(1..1, entering(enter, b, s));
    let end = match style {
        Style::Blend => {
            let len_beats = len;
            let len = len_beats as f64;
            let half = swap_at(len_beats) as f64;
            steps.extend([
                at(
                    s - 16.0,
                    Move::Set {
                        knob: low(b),
                        to: 0.0,
                    },
                ),
                at(s, Move::Start { deck: b }),
                at(
                    s,
                    Move::Ramp {
                        knob: Knob::Fader(b),
                        to: pair.level,
                        beats: half,
                    },
                ),
                at(
                    s + half,
                    Move::Set {
                        knob: low(a),
                        to: 0.0,
                    },
                ),
                at(
                    s + half,
                    Move::Set {
                        knob: low(b),
                        to: 0.5,
                    },
                ),
                at(
                    s + half,
                    Move::Ramp {
                        knob: high(a),
                        to: HIGH_OUT,
                        beats: len - half,
                    },
                ),
                at(
                    s + half,
                    Move::Ramp {
                        knob: mid(a),
                        to: MID_OUT,
                        beats: len - half,
                    },
                ),
                at(
                    s + half,
                    Move::Ramp {
                        knob: Knob::Fader(a),
                        to: 0.0,
                        beats: len - half,
                    },
                ),
                at(s + len, Move::Stop { deck: a }),
                // The stopped deck's EQ back at rest for the track after.
                at(
                    s + len,
                    Move::Set {
                        knob: low(a),
                        to: 0.5,
                    },
                ),
                at(
                    s + len,
                    Move::Set {
                        knob: mid(a),
                        to: 0.5,
                    },
                ),
                at(
                    s + len,
                    Move::Set {
                        knob: high(a),
                        to: 0.5,
                    },
                ),
            ]);
            s + len
        }
        Style::Cut => {
            steps.extend([
                at(
                    s - 16.0,
                    Move::Set {
                        knob: low(b),
                        to: 0.5,
                    },
                ),
                at(s, Move::Start { deck: b }),
                at(
                    s,
                    Move::Set {
                        knob: Knob::Fader(b),
                        to: pair.level,
                    },
                ),
                at(
                    s,
                    Move::Set {
                        knob: Knob::Fader(a),
                        to: 0.0,
                    },
                ),
                at(s + 4.0, Move::Stop { deck: a }),
            ]);
            s + 4.0
        }
        Style::EchoOut => {
            steps.extend([
                at(
                    s - 16.0,
                    Move::Set {
                        knob: low(b),
                        to: 0.5,
                    },
                ),
                at(
                    s - 4.0,
                    Move::Set {
                        knob: Knob::FxLevel,
                        to: 0.7,
                    },
                ),
                at(
                    s - 4.0,
                    Move::Press {
                        button: Button::Fx(a),
                    },
                ),
                at(
                    s,
                    Move::Set {
                        knob: Knob::Fader(a),
                        to: 0.0,
                    },
                ),
                at(s, Move::Start { deck: b }),
                at(
                    s,
                    Move::Ramp {
                        knob: Knob::Fader(b),
                        to: pair.level,
                        beats: 4.0,
                    },
                ),
                at(
                    s + 8.0,
                    Move::Press {
                        button: Button::Fx(a),
                    },
                ),
                at(s + 8.0, Move::Stop { deck: a }),
            ]);
            s + 8.0
        }
        Style::FilterSweep => {
            steps.extend([
                at(
                    s - 16.0,
                    Move::Set {
                        knob: low(b),
                        to: 0.5,
                    },
                ),
                at(
                    s - 16.0,
                    Move::Ramp {
                        knob: Knob::Filter(a),
                        to: SWEEP_LOW,
                        beats: 16.0,
                    },
                ),
                at(
                    s,
                    Move::Set {
                        knob: Knob::Fader(a),
                        to: 0.0,
                    },
                ),
                // The next filtered in from where the playing one was
                // filtered out to, so the level never jumps.
                at(
                    s,
                    Move::Set {
                        knob: Knob::Filter(b),
                        to: SWEEP_LOW,
                    },
                ),
                at(s, Move::Start { deck: b }),
                at(
                    s,
                    Move::Set {
                        knob: Knob::Fader(b),
                        to: pair.level,
                    },
                ),
                at(
                    s,
                    Move::Ramp {
                        knob: Knob::Filter(b),
                        to: 0.5,
                        beats: SWEEP_IN,
                    },
                ),
                // The playing deck, unheard, keeps the plan's beat until the
                // next is filtered in.
                at(
                    s + SWEEP_IN,
                    Move::Set {
                        knob: Knob::Filter(a),
                        to: 0.5,
                    },
                ),
                at(s + SWEEP_IN, Move::Stop { deck: a }),
            ]);
            s + SWEEP_IN
        }
    };
    steps.sort_by(|x, y| x.at.total_cmp(&y.at));
    Plan {
        from: pair.from.id.clone(),
        to: pair.to.id.clone(),
        from_deck: a,
        to_deck: b,
        style,
        start: s,
        end,
        steps,
        why,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::{club, track};

    fn pair<'a>(from: &'a Profile, to: &'a Profile, now: f64) -> Pair<'a> {
        Pair {
            from,
            from_deck: 1,
            to,
            to_deck: 2,
            now,
            night: 0.5,
            level: 1.0,
            early: false,
        }
    }

    /// A 128 BPM song of verses and choruses: its second chorus ends at
    /// beat 256, two minutes in, its third at 384.
    fn song() -> Profile {
        use PhraseKind::*;
        track(
            "song",
            128.0,
            "8A",
            0.6,
            448,
            &[
                (Intro, 0, 32),
                (Up, 32, 96),
                (Chorus, 96, 128),
                (Up, 128, 192),
                (Chorus, 192, 224),
                (Chorus, 224, 256),
                (Down, 256, 288),
                (Up, 288, 320),
                (Chorus, 320, 384),
                (Outro, 384, 448),
            ],
        )
    }

    /// **A song that beat-mixes is left before its end**: at the first
    /// chorus's end past two minutes, the blend over before its next chorus;
    /// a next armed later leaves it at the chorus after.
    #[test]
    fn a_pair_that_beat_mixes_leaves_the_song_early() {
        let (a, b) = (song(), club("b", 126.0, "8A", 0.6));
        assert_eq!(
            [0.0, 256.0, 257.0, 385.0].map(|beat| early_out(&a, beat)),
            [Some(256), Some(256), Some(384), None]
        );
        let early = |now| Pair {
            early: true,
            ..pair(&a, &b, now)
        };
        let p = plan(&early(0.0));
        assert_eq!((p.style, p.start, p.end), (Style::Blend, 256.0, 320.0));
        assert_eq!(
            p.why,
            "they beat-mix: out after the chorus, outro over intro (same keys)"
        );
        assert_eq!(plan(&early(230.0)).start, 384.0);
        assert_eq!(plan(&pair(&a, &b, 0.0)).start, 384.0, "may not be left");
    }

    /// **A song the next cannot be beat-mixed with plays to its outro**: a
    /// clash of keys, and a tempo too far.
    #[test]
    fn a_pair_that_does_not_beat_mix_plays_the_song_out() {
        let a = song();
        for b in [
            club("clash", 128.0, "2B", 0.6),
            club("far", 95.0, "8A", 0.6),
        ] {
            let p = plan(&Pair {
                early: true,
                ..pair(&a, &b, 0.0)
            });
            assert_ne!(p.style, Style::Blend);
            assert_eq!(p.start, 384.0);
        }
    }

    fn moves(p: &Plan) -> Vec<(f64, Move)> {
        p.steps.iter().map(|s| (s.at, s.act)).collect()
    }

    #[test]
    fn tempo_gap_allows_half_and_double_time() {
        assert!((tempo_gap(128.0, 130.0) - 0.015625).abs() < 1e-6);
        assert!(tempo_gap(128.0, 64.0) < 1e-6);
        assert!(tempo_gap(87.0, 174.0) < 1e-6);
        assert!(tempo_gap(128.0, 100.0) > 0.2);
    }

    /// **Tracks up to 8% apart are blended**: 128 into 120 BPM is a blend,
    /// the next key locked so its key holds.
    #[test]
    fn a_pair_eight_percent_apart_blends() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 120.0, "8A", 0.6);
        let p = plan(&pair(&a, &b, 0.0));
        assert_eq!(p.style, Style::Blend);
        assert!(moves(&p).contains(&(208.0, Move::KeyLock { deck: 2 })));
    }

    /// **Two tempos meet in the middle**: 128 into 120 rides the playing
    /// deck to 124 over the 32 bars before the start, a BPM every eight, and
    /// the next back to 120 over 32 bars once alone; with too few beats
    /// before the start, the first ride is as long as they allow; and a pair
    /// under a BPM apart, or at double time, is not ridden.
    #[test]
    fn two_tempos_meet_in_the_middle() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 120.0, "8A", 0.6);
        let rides = |p: &Plan| -> Vec<(f64, Move)> {
            moves(p)
                .into_iter()
                .filter(|(_, m)| matches!(m, Move::Ride { .. }))
                .collect()
        };
        let p = plan(&pair(&a, &b, 0.0));
        assert_eq!(
            rides(&p),
            vec![
                (
                    96.0,
                    Move::Ride {
                        deck: 1,
                        bpm: 124.0,
                        seconds: seconds(128.0, 128.0, 124.0)
                    }
                ),
                (
                    256.0,
                    Move::Ride {
                        deck: 2,
                        bpm: 120.0,
                        seconds: seconds(128.0, 124.0, 120.0)
                    }
                ),
            ]
        );
        let late = plan(&pair(&a, &b, 150.0));
        assert_eq!(
            rides(&late)[0],
            (
                152.0,
                Move::Ride {
                    deck: 1,
                    bpm: 124.0,
                    seconds: seconds(72.0, 128.0, 124.0)
                }
            ),
            "from the next bar"
        );
        let close = club("c", 127.5, "8A", 0.6);
        assert!(rides(&plan(&pair(&a, &close, 0.0))).is_empty());
        let double = club("d", 64.0, "8A", 0.6);
        assert!(rides(&plan(&pair(&a, &double, 0.0))).is_empty());
    }

    /// **A blend of two club tracks**: the outro over the intro, 32 beats,
    /// the playing deck ridden a BPM toward the next before it and the next
    /// ridden back to its own tempo after, the next key locked and synced,
    /// the bass swapped in one move on the phrase half way, the playing
    /// track's highs and mids giving way as its fader comes down, its EQ
    /// back at rest once stopped, every move on a bar — the exact plan.
    #[test]
    fn two_club_tracks_blend_outro_over_intro() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 126.0, "9A", 0.65);
        let p = plan(&pair(&a, &b, 100.0));
        assert_eq!(p.style, Style::Blend);
        assert_eq!(p.why, "outro over intro (adjacent keys)");
        assert_eq!((p.start, p.end), (224.0, 256.0));
        let low = |d| Knob::Eq(d, Band::Low);
        let mid = |d| Knob::Eq(d, Band::Mid);
        let high = |d| Knob::Eq(d, Band::High);
        assert_eq!(
            moves(&p),
            vec![
                (
                    192.0,
                    Move::Ride {
                        deck: 1,
                        bpm: 127.0,
                        seconds: seconds(32.0, 128.0, 127.0)
                    }
                ),
                (208.0, Move::KeyLock { deck: 2 }),
                (208.0, Move::Loop { deck: 2, beats: 8 }),
                (208.0, Move::Match { deck: 2 }),
                (
                    208.0,
                    Move::Set {
                        knob: Knob::Fader(2),
                        to: 0.0
                    }
                ),
                (
                    208.0,
                    Move::Set {
                        knob: Knob::Filter(2),
                        to: 0.5
                    }
                ),
                (
                    208.0,
                    Move::Set {
                        knob: low(2),
                        to: 0.0
                    }
                ),
                (224.0, Move::Start { deck: 2 }),
                (
                    224.0,
                    Move::Ramp {
                        knob: Knob::Fader(2),
                        to: 1.0,
                        beats: 16.0
                    }
                ),
                (236.0, Move::ExitLoop { deck: 2 }),
                (
                    240.0,
                    Move::Set {
                        knob: low(1),
                        to: 0.0
                    }
                ),
                (
                    240.0,
                    Move::Set {
                        knob: low(2),
                        to: 0.5
                    }
                ),
                (
                    240.0,
                    Move::Ramp {
                        knob: high(1),
                        to: HIGH_OUT,
                        beats: 16.0
                    }
                ),
                (
                    240.0,
                    Move::Ramp {
                        knob: mid(1),
                        to: MID_OUT,
                        beats: 16.0
                    }
                ),
                (
                    240.0,
                    Move::Ramp {
                        knob: Knob::Fader(1),
                        to: 0.0,
                        beats: 16.0
                    }
                ),
                (256.0, Move::Stop { deck: 1 }),
                (
                    256.0,
                    Move::Set {
                        knob: low(1),
                        to: 0.5
                    }
                ),
                (
                    256.0,
                    Move::Set {
                        knob: mid(1),
                        to: 0.5
                    }
                ),
                (
                    256.0,
                    Move::Set {
                        knob: high(1),
                        to: 0.5
                    }
                ),
                (
                    256.0,
                    Move::Ride {
                        deck: 2,
                        bpm: 126.0,
                        seconds: seconds(32.0, 127.0, 126.0)
                    }
                ),
            ]
        );
        assert!(
            p.steps.iter().all(|s| s.at % 4.0 == 0.0),
            "every move on a bar"
        );
    }

    /// **The start leaves time to arm**: with the outro too close, the last
    /// boundary that leaves a blend's room is taken — or, past it, the first.
    #[test]
    fn the_start_is_never_inside_the_lead() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 128.0, "8A", 0.6);
        let late = plan(&pair(&a, &b, 200.0));
        assert!(late.start >= 200.0 + LEAD, "{}", late.start);
        assert_eq!(late.start, 256.0, "past the outro: the track's end");
        let early = plan(&pair(&a, &b, 0.0));
        assert_eq!(early.start, 224.0);
    }

    /// **An echo out meets in the middle too**: a clash 8.6% slower is
    /// synced, so the playing one rides half way down before the start and
    /// the next, alone after the echo's tail, rides on to its own tempo —
    /// neither heard more than 4.3% off its own.
    #[test]
    fn an_echo_out_rides_like_a_blend() {
        let a = club("a", 128.0, "8A", 0.5);
        let clash = club("c", 117.0, "3B", 0.5);
        let p = plan(&pair(&a, &clash, 0.0));
        assert_eq!(p.style, Style::EchoOut);
        assert_eq!((p.start, p.end), (224.0, 232.0));
        let rides: Vec<(f64, Move)> = moves(&p)
            .into_iter()
            .filter(|(_, m)| matches!(m, Move::Ride { .. }))
            .collect();
        assert_eq!(
            rides,
            vec![
                (
                    48.0,
                    Move::Ride {
                        deck: 1,
                        bpm: 122.5,
                        seconds: 176.0 * 60.0 / 125.25
                    }
                ),
                (
                    232.0,
                    Move::Ride {
                        deck: 2,
                        bpm: 117.0,
                        seconds: 176.0 * 60.0 / 119.75
                    }
                ),
            ]
        );
    }

    #[test]
    fn a_clash_echoes_out_a_lift_cuts_and_a_tempo_gap_sweeps() {
        let a = club("a", 128.0, "8A", 0.5);
        let clash = club("c", 128.0, "3B", 0.5);
        let p = plan(&pair(&a, &clash, 0.0));
        assert_eq!(p.style, Style::EchoOut);
        assert_eq!(
            p.why,
            "8A → 3B clash: echo out rather than lay them together"
        );
        assert!(moves(&p).contains(&(
            220.0,
            Move::Press {
                button: Button::Fx(1)
            }
        )));
        assert_eq!(p.end, 232.0);

        let lift = club("l", 128.0, "8A", 0.8);
        let p = plan(&pair(&a, &lift, 0.0));
        assert_eq!(p.style, Style::Cut);
        assert_eq!(p.why, "a lift of 0.30: cut in on the phrase");
        assert!(moves(&p).contains(&(224.0, Move::Start { deck: 2 })));
        assert!(moves(&p).contains(&(
            224.0,
            Move::Set {
                knob: Knob::Fader(1),
                to: 0.0
            }
        )));

        let slow = club("s", 100.0, "8A", 0.5);
        let p = plan(&pair(&a, &slow, 0.0));
        assert_eq!(p.style, Style::FilterSweep);
        assert_eq!(
            p.why,
            "128 → 100 BPM is too far to blend: filter out, then in"
        );
        assert!(moves(&p).contains(&(
            208.0,
            Move::Ramp {
                knob: Knob::Filter(1),
                to: 0.1,
                beats: 16.0
            }
        )));
    }

    /// **A long blend lasts its phrases and swaps the bass on one**: a
    /// 32-bar outro over a 32-bar intro blends 128 beats and swaps at 64;
    /// phrases unknown, 16 bars; the swap of any length on its phrase.
    #[test]
    fn a_long_blend_swaps_on_a_phrase() {
        use PhraseKind::*;
        let long = |id| {
            track(
                id,
                124.0,
                "8A",
                0.6,
                512,
                &[(Intro, 0, 128), (Chorus, 128, 384), (Outro, 384, 512)],
            )
        };
        let (a, b) = (long("a"), long("b"));
        let p = plan(&pair(&a, &b, 0.0));
        assert_eq!((p.style, p.start, p.end), (Style::Blend, 384.0, 512.0));
        assert!(moves(&p).contains(&(
            448.0,
            Move::Set {
                knob: Knob::Eq(1, Band::Low),
                to: 0.0
            }
        )));
        assert_eq!(swap_at(16), 8);
        assert_eq!(swap_at(32), 16);
        assert_eq!(swap_at(48), 32, "the phrase nearest 24");
        assert_eq!(swap_at(64), 32);
        assert_eq!(swap_at(96), 48);
        assert_eq!(swap_at(128), 64);
    }

    fn short_intro(intro: u32) -> Profile {
        use PhraseKind::*;
        track(
            "b",
            128.0,
            "8A",
            0.6,
            200,
            &[(Intro, 0, intro), (Chorus, intro, 184), (Outro, 184, 200)],
        )
    }

    fn loops(p: &Plan) -> Vec<(f64, Move)> {
        moves(p)
            .into_iter()
            .filter(|(_, m)| matches!(m, Move::Loop { .. } | Move::ExitLoop { .. }))
            .collect()
    }

    /// **A short intro is looped to the outro's length**: a 4-bar intro
    /// under an 8-bar outro loops its first 2 bars twice more, set on the
    /// cued deck before it is synced and left half way through its last
    /// pass, so the intro ends as the blend does.
    #[test]
    fn a_short_intro_is_looped_to_the_outros_length() {
        let a = club("a", 128.0, "8A", 0.6);
        let p = plan(&pair(&a, &short_intro(16), 0.0));
        assert_eq!((p.style, p.start, p.end), (Style::Blend, 224.0, 256.0));
        assert_eq!(
            loops(&p),
            vec![
                (208.0, Move::Loop { deck: 2, beats: 8 }),
                (244.0, Move::ExitLoop { deck: 2 }),
            ]
        );
        assert_eq!(
            moves(&p)[..3],
            [
                (208.0, Move::KeyLock { deck: 2 }),
                (208.0, Move::Loop { deck: 2, beats: 8 }),
                (208.0, Move::Match { deck: 2 }),
            ],
            "looped before it is synced"
        );
    }

    /// **An entry is brought in by its moves**: sought to its beat first,
    /// looped, its stems muted for the loop when it is not clean of itself,
    /// and left half way through its last pass with the stems back.
    #[test]
    fn an_entry_is_sought_looped_and_left() {
        let e = Entry {
            at: 48,
            beats: 4,
            passes: 3,
            stems: true,
        };
        let steps: Vec<(f64, Move)> = entering(&Enter::Looped(e), 2, 224.0)
            .into_iter()
            .map(|s| (s.at, s.act))
            .collect();
        let press = |button| Move::Press { button };
        assert_eq!(
            steps,
            vec![
                (200.0, Move::Seek { deck: 2, beat: 48 }),
                (208.0, Move::Loop { deck: 2, beats: 4 }),
                (208.0, press(Button::StemVocal(2))),
                (208.0, press(Button::StemInst(2))),
                (238.0, Move::ExitLoop { deck: 2 }),
                (238.0, press(Button::StemVocal(2))),
                (238.0, press(Button::StemInst(2))),
            ]
        );
        let run = |beat| -> Vec<(f64, Move)> {
            entering(&Enter::Run(beat), 2, 224.0)
                .into_iter()
                .map(|s| (s.at, s.act))
                .collect()
        };
        assert_eq!(run(16), [(200.0, Move::Seek { deck: 2, beat: 16 })]);
        assert_eq!(run(0), [], "run from its cue: no moves");
    }

    /// **A sweep brings the next in at its own tempo, filtered in**: too far
    /// to blend, its sync is let go and its tempo reset rather than matched,
    /// and it rises out of the filter the playing one went into while the
    /// playing one, unheard, keeps the plan's beat until it is in.
    #[test]
    fn a_sweep_comes_in_at_its_own_tempo_filtered_in() {
        let a = club("a", 98.0, "8A", 0.6);
        let b = club("b", 115.0, "8A", 0.6);
        let p = plan(&pair(&a, &b, 100.0));
        assert_eq!(p.style, Style::FilterSweep);
        let s = p.start;
        let m = moves(&p);
        assert!(m.contains(&(s - 16.0, Move::Own { deck: 2 })));
        assert!(!m.iter().any(|(_, x)| matches!(x, Move::Match { .. })));
        let filter = |deck| Knob::Filter(deck);
        assert!(m.contains(&(
            s,
            Move::Set {
                knob: filter(2),
                to: SWEEP_LOW
            }
        )));
        assert!(m.contains(&(
            s,
            Move::Ramp {
                knob: filter(2),
                to: 0.5,
                beats: SWEEP_IN
            }
        )));
        assert!(m.contains(&(s + SWEEP_IN, Move::Stop { deck: 1 })));
        assert_eq!(p.end, s + SWEEP_IN);
    }

    /// **Meeting in the middle blends wider gaps**: 128 into 116 (9.4%) is a
    /// blend when the playing deck has the 192 beats to ride 6 BPM before the
    /// start, a sweep when it has not; 128 into 112 (12.5%) never is.
    #[test]
    fn a_ridden_pair_blends_up_to_twelve_percent() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 116.0, "8A", 0.6);
        assert_eq!(plan(&pair(&a, &b, 0.0)).style, Style::Blend);
        assert_eq!(plan(&pair(&a, &b, 100.0)).style, Style::FilterSweep);
        let far = club("f", 112.0, "8A", 0.6);
        assert_eq!(plan(&pair(&a, &far, 0.0)).style, Style::FilterSweep);
    }
}
