//! The ways a pair can be laid together, each worked out to the beat: where
//! the playing song gives way, how long the next is under it before that and
//! how long the playing one takes to go after, how long its last lines are
//! kept over the next's beat, and where the next enters, on a loop that makes
//! room or straight through, so that its voice, its melody or its drop falls
//! on a beat that means something. Of the thousands there are, the few best
//! that are unlike each other are kept ([`ways`]), with what each would sound
//! like ([`Told`]).

use std::collections::HashSet;

use crate::brain::entry::{entry, loops_of, Entry, REPEATS};
use crate::brain::heart::heart;
use crate::brain::method::traits::{bass, first_drop, four_bars};
use crate::brain::method::Offer;
use crate::brain::transition::{
    begins_from, hush, keys_together, leaves_from, played, tempo_gap, Enter, Lay, Pair, TEMPO_RIDE,
};
use crate::music::{PhraseKind, Profile};
use crate::plan::Style;

/// How long the next may be under the playing song before the bass changes
/// hands, in beats: dance music, and R&B and hip hop.
const RUNS: [u32; 3] = [32, 64, 96];
const RUNS_URBAN: [u32; 3] = [16, 32, 48];
/// How long the playing song takes to go after that.
const TAILS: [u32; 3] = [16, 32, 64];
/// How long it is kept up first, its last lines over the next's beat.
const HOLDS: [u32; 3] = [0, 16, 32];
/// How many ways are put to Zen.
const SHOWN: usize = 8;
/// The most a loop of four bars is played over, in passes beyond the first.
const LONG_REPEATS: u32 = 7;
/// How far past a blend what the next does is told, in beats.
const AFTER: u32 = 128;
/// How long before the bass changes hands the next's voice may be heard: its
/// mids are coming up then.
const EARLY: u32 = 16;
/// How deep into the next it may be let in to run straight through.
const DEEPEST: u32 = 192;
/// How far either side of the point a long song would best be entered at for
/// its heart its phrases are tried too.
const ROUND: u32 = 64;
/// A bar and four of them, in beats.
const BAR: f32 = 4.0;
const FOUR_BARS: u32 = 16;

/// What a way sounds like; beats are of the blend, from the next's start, but
/// where said.
#[derive(Debug, Clone, PartialEq)]
pub struct Told {
    /// How long the playing song has played when it gives way, in ms.
    pub heard_ms: f64,
    /// The beats both voices are heard on.
    pub both: u32,
    /// The beats both songs' melodies are up on.
    pub tunes: u32,
    /// The playing song's own beat its voice is last heard on, past the start.
    pub last: Option<u32>,
    /// Whether its voice is turned out while it goes on singing.
    pub cut: bool,
    /// The beat the next's voice is first heard on, and which of its own.
    pub first: Option<(u32, u32)>,
    /// The beat the next's first chorus, or its high point, begins on.
    pub drop: Option<u32>,
    /// The beats of drums alone, from the playing song's melody going to the
    /// next's voice or melody.
    pub bare: u32,
    /// How much of its fullest bass the next has as it takes over; one when
    /// that is not known.
    pub bass: f32,
}

/// One way: what the decks are to do, and what it sounds like.
#[derive(Debug, Clone, PartialEq)]
pub struct Way {
    pub offer: Offer,
    pub told: Told,
}

/// The beat of the next heard on beat `x` of the blend.
pub fn plays(enter: &Enter, x: u32) -> u32 {
    match enter {
        Enter::Looped(e) => e.plays(x),
        Enter::Run(from) => from + x,
    }
}

/// What `pair` sounds like laid together as `lay`, the next entering as
/// `enter`, in `style`; none when the next's voice would begin unheard.
pub fn told(pair: &Pair<'_>, style: Style, lay: Lay, enter: &Enter) -> Option<Told> {
    let (a, b) = (&pair.from.sound, &pair.to.sound);
    let gives = lay.swap + lay.hold;
    let hushed = hush(pair.from, lay.start, gives, lay.len);
    let voice_out = match style {
        Style::Drums => gives,
        _ => hushed.unwrap_or(lay.len),
    };
    // From when the next's mids are up enough for its voice to be heard.
    let up = match (style, enter) {
        (Style::Drums, _) => gives + 4,
        (_, Enter::Looped(e)) if e.mids_out => e.exit().max(lay.swap.saturating_sub(EARLY)),
        _ => lay.swap.saturating_sub(EARLY),
    };
    let sings = |x: u32| b.sings(plays(enter, x));
    if (0..up).any(sings) {
        return None;
    }
    let last_line = |x: &u32| a.sings(lay.start + x);
    let end = lay.len + AFTER;
    let over = lay.start + lay.len;
    // Half way down its fader the playing song's melody no longer leads.
    let melody = gives + (lay.len - gives) / 2;
    let tune = |x: u32| b.full(plays(enter, x)) || sings(x);
    let arrives = (gives..end).find(|&x| tune(x)).unwrap_or(end);
    let from = plays(enter, lay.swap);
    let first = first_drop(pair.to).map(|(d, _)| d);
    let drops = [first, heart(pair.to).map(|h| h.high)];
    Some(Told {
        heard_ms: (f64::from(lay.start + lay.swap) - played(pair.from, pair.entered, 0.0))
            * pair.from.grid.ms_per_beat(),
        both: (up..voice_out)
            .filter(|&x| sings(x) && last_line(&x))
            .count() as u32,
        tunes: (up..melody)
            .filter(|&x| b.full(plays(enter, x)) && a.full(lay.start + x))
            .count() as u32,
        last: (0..voice_out).rfind(last_line).map(|x| lay.start + x),
        cut: (voice_out..lay.len).any(|x| a.sings(lay.start + x)) && a.sings(lay.start + voice_out)
            || lay.len == voice_out && a.sings(over),
        first: (up..end).find(|&x| sings(x)).map(|x| (x, plays(enter, x))),
        drop: (0..end).find(|&x| drops.contains(&Some(plays(enter, x)))),
        bare: arrives.saturating_sub(melody),
        bass: bass(pair.to, from, FOUR_BARS).unwrap_or(1.0),
    })
}

/// How far `way` is from the mix nobody hears, in bars of trouble: what the
/// few kept are chosen by. A drop that lands as the bass changes hands or as
/// the playing song is gone is worth a little of it.
fn trouble(pair: &Pair<'_>, w: &Way) -> f32 {
    let (t, lay) = (&w.told, w.offer.lay);
    let bars = |beats: u32| beats as f32 / BAR;
    let minutes = (t.heard_ms / 60_000.0) as f32;
    let late = (minutes - 3.5).max(0.0) * 4.0;
    let round = match w.offer.enter {
        Enter::Looped(e) => (e.held() / e.beats).saturating_sub(3) as f32 * 0.5,
        Enter::Run(_) => 0.0,
    };
    let lands = [lay.swap, lay.swap + lay.hold, lay.len];
    let landed = t.drop.is_some_and(|d| lands.contains(&d));
    // The bars it would play before its heart begins.
    let heart = heart(pair.to).map_or(0, |h| h.from);
    let shallow = bars(heart.saturating_sub(plays(&w.offer.enter, lay.len)));
    let long = match pair.urban {
        true => 32,
        false => 64,
    };
    // The bars between the two voices, when both sing.
    let silent = t
        .last
        .zip(t.first)
        .map_or(0.0, |(l, (f, _))| bars((lay.start + f).saturating_sub(l)));
    bars(t.both) * 2.0
        + bars(t.tunes) * 0.35
        + f32::from(u8::from(t.cut)) * 7.0
        + (silent - 8.0).max(0.0) * 0.25
        + (bars(t.bare) - 4.0).max(0.0) * 0.6
        + (1.0 - t.bass) * 5.0
        + (0.5 - t.bass).max(0.0) * 14.0
        + round
        + late
        + shallow * 0.3
        + bars(long.max(lay.swap) - lay.swap) * 0.2
        + bars(32u32.saturating_sub(lay.len - lay.swap - lay.hold)) * 0.4
        - f32::from(u8::from(landed)) * 2.5
}

/// How alike two ways are, in bars of trouble the second is put back by.
fn alike(a: &Way, b: &Way) -> f32 {
    let (x, y) = (a.offer.lay, b.offer.lay);
    let gap = |w: &Way| {
        w.told
            .first
            .map(|(f, _)| f as i64 - w.offer.lay.swap as i64)
    };
    let same = |yes: bool, by: f32| if yes { by } else { 0.0 };
    same(x.start + x.swap == y.start + y.swap, 2.5)
        + same(gap(a) == gap(b), 1.5)
        + same(x.hold == y.hold, 0.5)
        + same(x.swap == y.swap, 0.5)
        + same(x.len - x.swap == y.len - y.swap, 0.5)
}

/// Where the playing song may give way, in its beats, once it has been
/// heard and before it has played on too long: a phrase's start that is
/// no chorus's, or four bars into one with nobody singing. With none, the first
/// after that.
fn exits(pair: &Pair<'_>) -> Vec<u32> {
    let t = pair.from;
    let from = leaves_from(t, pair.entered, pair.stay());
    let late = played(t, pair.entered, pair.stay().latest()).max(from + f64::from(FOUR_BARS));
    let quiet = |b: u32| !(b..b + FOUR_BARS).any(|x| t.sound.sings(x));
    let suits = |b: &u32| {
        let p = t.phrases.iter().find(|p| (p.start..p.end).contains(b));
        p.is_some_and(|p| {
            let chorus = p.kind == PhraseKind::Chorus;
            !chorus && (p.start == *b || quiet(*b))
        })
    };
    let all: Vec<u32> = four_bars(t)
        .filter(|&b| f64::from(b) >= from && suits(&b))
        .collect();
    let on_time: Vec<u32> = all
        .iter()
        .copied()
        .filter(|&b| f64::from(b) <= late)
        .collect();
    match on_time.is_empty() {
        true => all.into_iter().take(1).collect(),
        false => on_time,
    }
}

/// How the next may enter a blend that lies as `lay`: as the planner would let
/// it in; straight through from any four bars before its voice; and from every
/// clean point, looped so that its voice,
/// its melody or its first chorus falls where the bass changes hands, where
/// the playing song begins to go, where it is gone, or four or eight bars on.
fn enters(pair: &Pair<'_>, lay: Lay) -> Vec<Enter> {
    let to = pair.to;
    let gives = lay.swap + lay.hold;
    let marks = [
        lay.swap,
        gives,
        lay.len,
        lay.len + FOUR_BARS,
        lay.len + 2 * FOUR_BARS,
    ];
    let mut out = vec![Enter::Looped(entry(to, lay.arrive_by(), pair.night))];
    // About where its heart begins, straight through.
    if let Some(from) = heart(to).and_then(|h| h.from.checked_sub(lay.arrive_by())) {
        let near = from.saturating_sub(ROUND)..=from + ROUND;
        let starts = to.phrases.iter().map(|p| p.start);
        out.extend(
            starts
                .filter(|b| *b > 0 && b.is_multiple_of(4) && near.contains(b))
                .map(Enter::Run),
        );
    }
    let last = to.beats();
    let voice = (0..last).find(|&b| to.sound.sings(b)).unwrap_or(last);
    let runs = four_bars(to).take_while(|&b| b < voice.min(DEEPEST));
    out.extend(runs.map(Enter::Run));
    for (at, beats) in loops_of(to) {
        let voice = (at..last).find(|&b| to.sound.sings(b));
        let melody = to.sound.arrives(at);
        let drop = first_drop(to).map(|(d, _)| d).filter(|&d| d >= at);
        for event in [voice, melody, drop].into_iter().flatten() {
            for mark in marks {
                let Some(held) = mark.checked_sub(event - at) else {
                    continue;
                };
                let passes = held / beats;
                let most = match beats {
                    FOUR_BARS => LONG_REPEATS,
                    _ => REPEATS,
                };
                // A voice picks up before its bar: near enough is on it.
                if held % beats >= 4 || passes == 0 || passes > most {
                    continue;
                }
                let e = Entry {
                    at,
                    beats,
                    passes,
                    halved: None,
                    mids_out: false,
                };
                if e.exit() < lay.len {
                    out.push(Enter::Looped(e));
                }
            }
        }
    }
    out
}

/// The few ways of laying `pair` together that are best and unlike each other,
/// the best first; none for a pair that cannot be laid together or whose sound
/// is not known. The next's start leaves the playing song `wait` beats for Zen
/// to answer.
pub fn ways(pair: &Pair<'_>, wait: f64) -> Vec<Way> {
    let (a, b) = (pair.from, pair.to);
    let known = !a.sound.is_empty() && !b.sound.is_empty();
    if !pair.early || !known || tempo_gap(a.grid.bpm, b.grid.bpm) > TEMPO_RIDE {
        return Vec::new();
    }
    let Some(from) = begins_from(&Pair {
        now: pair.now + wait,
        ..*pair
    }) else {
        return Vec::new();
    };
    let style = match (a.key, b.key) {
        (Some(x), Some(y)) if keys_together(x, y).is_none() => Style::Drums,
        _ => Style::Blend,
    };
    let runs = match pair.urban {
        true => RUNS_URBAN,
        false => RUNS,
    };
    let mut seen = HashSet::new();
    let mut all: Vec<(f32, Way)> = Vec::new();
    for out in exits(pair) {
        let chorus = a
            .phrase_from(PhraseKind::Chorus, out)
            .map_or(a.beats(), |p| p.start);
        for run in runs {
            let Some(start) = out.checked_sub(run).filter(|s| f64::from(*s) >= from) else {
                continue;
            };
            for (hold, tail) in HOLDS.iter().flat_map(|h| TAILS.map(|t| (*h, t))) {
                if out + hold + tail > chorus.min(a.beats()) {
                    continue;
                }
                let lay = Lay {
                    start,
                    swap: run,
                    hold,
                    len: run + hold + tail,
                };
                for enter in enters(pair, lay) {
                    let e = (plays(&enter, 0), plays(&enter, lay.len));
                    if !seen.insert((start, lay.swap, hold, lay.len, e)) {
                        continue;
                    }
                    let Some(told) = told(pair, style, lay, &enter) else {
                        continue;
                    };
                    // Kept up only for what is sung then.
                    let sung = (0..hold).any(|x| a.sound.sings(out + x));
                    if hold > 0 && !sung {
                        continue;
                    }
                    let why = String::new();
                    let offer = Offer {
                        style,
                        fit: 0.0,
                        lay,
                        enter,
                        why,
                    };
                    let w = Way { offer, told };
                    all.push((trouble(pair, &w), w));
                }
            }
        }
    }
    let mut kept: Vec<Way> = Vec::new();
    while kept.len() < SHOWN && !all.is_empty() {
        let (i, _) = all
            .iter()
            .enumerate()
            .min_by(|(_, x), (_, y)| x.0.total_cmp(&y.0))
            .expect("not empty");
        let (_, w) = all.swap_remove(i);
        for (score, other) in &mut all {
            *score += alike(&w, other);
        }
        kept.push(w);
    }
    kept
}

/// The beats of `t` a listener hears as its song, for a sheet: from `from`
/// until `to`, or its end.
pub fn within(t: &Profile, from: u32, to: u32) -> impl Iterator<Item = &crate::music::Phrase> {
    t.phrases
        .iter()
        .filter(move |p| p.end > from && p.start < to)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::method::fixture::dropper;
    use crate::brain::stay::HEARD_MS;

    /// **A song is never let in inside a bar**, though a phrase of it is measured
    /// to begin there: its first on beat 1, one near its heart on beat 98.
    #[test]
    fn the_next_is_let_in_on_a_bar() {
        let (a, mut b) = songs();
        let on_a_bar = |b: &Profile| {
            let p = pair(&a, b);
            let lay = Lay::even(200, 64);
            enters(&p, lay)
                .iter()
                .all(|e| plays(e, 0).is_multiple_of(4))
        };
        assert!(on_a_bar(&b));
        b.phrases[0].start = 1;
        b.phrases[1].start = 98;
        assert!(on_a_bar(&b));
    }

    /// `a` at 128 BPM, sung on beats 96 to 288, its choruses at 96 and 320; `b`
    /// the same song, sung from beat 64.
    fn songs() -> (Profile, Profile) {
        let sung = |id: &str, from: f64, to: f64| {
            let mut t = dropper(id, 128.0, "8A");
            let ms = |b: f64| t.grid.ms_at(b) as u32;
            t.sound = t.sound.clone().sung(&[(ms(from), ms(to))], &t.grid);
            t
        };
        (sung("a", 96.0, 288.0), sung("b", 64.0, 160.0))
    }

    fn pair<'a>(from: &'a Profile, to: &'a Profile) -> Pair<'a> {
        Pair {
            from,
            from_deck: 1,
            to,
            to_deck: 2,
            now: 40.0,
            night: 0.8,
            level: 1.0,
            early: true,
            entered: 0,
            urban: false,
        }
    }

    /// **Every way kept can be played and is unlike the others**: it starts
    /// once Zen has answered, the song gives way after its two minutes and on
    /// four bars, and it is gone before its next chorus and its end.
    #[test]
    fn every_way_can_be_played() {
        let (a, b) = songs();
        let p = pair(&a, &b);
        let all = ways(&p, 48.0);
        assert_eq!(all.len(), SHOWN);
        for (i, w) in all.iter().enumerate() {
            let lay = w.offer.lay;
            assert!(f64::from(lay.start) >= p.now + 48.0, "{lay:?}");
            assert!(four_bars(&a).any(|x| x == lay.start + lay.swap), "{lay:?}");
            assert!(w.told.heard_ms >= HEARD_MS, "{:?}", w.told);
            assert!(lay.start + lay.len <= a.beats(), "{lay:?}");
            assert_eq!(
                told(&p, w.offer.style, lay, &w.offer.enter).unwrap(),
                w.told
            );
            assert!(all[..i].iter().all(|o| o.offer != w.offer));
        }
    }

    /// **What is told is what the two songs do**: the last line, the first
    /// words, the beats both sing, and where the chorus lands.
    #[test]
    fn what_is_told_is_what_the_songs_do() {
        let (a, b) = songs();
        let lay = Lay {
            start: 256,
            swap: 32,
            hold: 0,
            len: 64,
        };
        let of = |from| told(&pair(&a, &b), Style::Blend, lay, &Enter::Run(from));
        let t = of(32).unwrap();
        assert_eq!((t.last, t.first), (Some(287), Some((32, 64))));
        assert_eq!((t.both, t.cut, t.drop), (0, false, Some(64)));
        // Eight beats sooner the two are both heard while its mids come up.
        assert_eq!(of(40).unwrap().both, 8);
        // Sooner still its voice would begin with nobody hearing it.
        assert_eq!(of(56), None);
    }

    /// **A song whose sound is not known is laid no way by it**, nor one of a
    /// pair too far apart in tempo.
    #[test]
    fn a_pair_that_cannot_be_judged_has_no_ways() {
        let (a, b) = songs();
        let mut deaf = b.clone();
        deaf.sound = Default::default();
        assert_eq!(ways(&pair(&a, &deaf), 48.0), []);
        let mut slow = b;
        slow.grid.bpm = 80.0;
        assert_eq!(ways(&pair(&a, &slow), 48.0), []);
    }
}
