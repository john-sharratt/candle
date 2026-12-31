//! The party on *NYE Ascent*'s songs as rekordbox measured them — their own
//! grids, keys, phrases, levels and voices (`docs/zenj.md` §5.2) — rather
//! than on club tracks made up at their tempos: what the mixes of the real
//! night are, counted.

mod common;

use std::collections::BTreeMap;
use std::thread;

use common::{ascent_night, assert_clean, at, measured_tracks, ranking, set};
use zenj::ascent::Ranked;
use zenj::brain::entry::{entry, REPEATS};
use zenj::brain::heart::heart;
use zenj::brain::method::bars::Bars;
use zenj::brain::method::SPECIAL;
use zenj::brain::opening::begins;
use zenj::brain::stay::{Stay, HEART_MS};
use zenj::brain::transition::{early_out, plan, tempo_gap, Pair, LAY_IN, TEMPO_BLEND, TEMPO_RIDE};
use zenj::control::{Band, Knob};
use zenj::music::{Profile, TrackId};
use zenj::plan::{Move, Plan, Style};
use zenj::sim::night::Outcome;
use zenj::visual::hush::hush;
use zenj::visual::playing::Playing;

/// The plan from `a` into `b`, armed as `a` begins.
fn mix(a: &Profile, b: &Profile) -> Plan {
    plan(&Pair {
        from: a,
        from_deck: 1,
        to: b,
        to_deck: 2,
        now: 32.0,
        night: 0.7,
        level: 1.0,
        early: true,
        entered: 0,
        urban: false,
    })
}

/// How many beats of `p` past its bass swap the playing song `a` is heard
/// singing on.
fn sung_past_swap(p: &Plan, a: &Profile) -> usize {
    let swap = p.steps.iter().find_map(|s| match s.act {
        Move::Ramp { knob, to, beats } if knob == Knob::Eq(1, Band::Low) && to == 0.0 => {
            Some(s.at + beats)
        }
        Move::Set { knob, to } if knob == Knob::Eq(1, Band::Low) && to == 0.0 => Some(s.at),
        _ => None,
    });
    let swap = swap.unwrap();
    let hushed = p
        .steps
        .iter()
        .find(|s| turns_out(&s.act))
        .map_or(p.end, |s| s.at);
    (swap as u32..hushed as u32)
        .filter(|&b| a.sound.sings(b))
        .count()
}

/// Whether `act` turns the playing deck's mids out, its voice with them.
fn turns_out(act: &Move) -> bool {
    matches!(act, Move::Ramp { knob, to, .. } if *knob == Knob::Eq(1, Band::Mid) && *to == 0.0)
}

/// **The party on its own songs, as they measure**: clean from the doors to
/// the end; hardly a pair echoed out; no old voice heard past the swap; and
/// no bar looped over and over.
#[test]
fn the_party_on_its_songs_as_measured() {
    let r = ranking();
    let lib = measured_tracks();
    let o = ascent_night(
        lib.clone(),
        r.clone(),
        None,
        at(20, 0, 0),
        at(3, 0, 0),
        Vec::new(),
    );
    println!("{}", set(&o));
    let track = |id| lib.iter().find(|t| t.id == id).unwrap();
    let mut styles: BTreeMap<&str, usize> = BTreeMap::new();
    let mut hushed = 0;
    for w in o.played.windows(2) {
        let (a, b) = (track(w[0].track.clone()), track(w[1].track.clone()));
        let p = mix(a, b);
        *styles.entry(p.style.name()).or_default() += 1;
        println!("{} → {}: {}", a.title, b.title, p.why);
        if !p.style.lays() {
            continue;
        }
        let len = (p.end - p.start) as u32;
        let past = sung_past_swap(&p, a);
        assert_eq!(
            past, 0,
            "{} sings {past} beats of {len} past the swap to {}",
            a.title, b.title
        );
        hushed += usize::from(p.steps.iter().any(|s| turns_out(&s.act)));
        if p.style == Style::Blend {
            let e = entry(b, len, 0.7);
            assert!(e.beats == 16 || e.passes <= REPEATS, "{}: {e:?}", b.title);
        }
    }
    let count = |s: Style| styles.get(s.name()).copied().unwrap_or(0);
    println!(
        "{} played; {styles:?}; {hushed} voices turned out",
        o.played.len()
    );
    assert!(
        count(Style::Blend) + count(Style::Drums) > 9 * count(Style::EchoOut),
        "{styles:?}"
    );
    assert_clean(&o);
}

/// How each mix of the night `o` was made, in order: the name ZenJ gave it.
fn methods(o: &Outcome) -> Vec<&'static str> {
    let names = [
        Style::Blend,
        Style::Drums,
        Style::Cut,
        Style::EchoOut,
        Style::FilterSweep,
        Style::DoubleDrop,
        Style::BassTease,
        Style::LoopRoll,
        Style::FakeOut,
        Style::QuickCut,
    ]
    .map(Style::name);
    let named = |line: &str| {
        let (_, said) = line.split_once(": ")?;
        let (name, _) = said.split_once(" at beat ")?;
        names.into_iter().find(|n| *n == name)
    };
    o.log.iter().filter_map(|(_, line)| named(line)).collect()
}

/// **The special ways of mixing are chosen as the night runs, and stay
/// special**: several of them come up, most mixes are ordinary, and no
/// showpiece follows another.
#[test]
fn the_special_mixes_of_the_night() {
    let o = ascent_night(
        measured_tracks(),
        ranking(),
        None,
        at(20, 0, 0),
        at(3, 0, 0),
        Vec::new(),
    );
    for (t, line) in o.log.iter().filter(|(_, l)| l.contains(" at beat ")) {
        println!("{} {line}", t.format("%H:%M:%S"));
    }
    let made = methods(&o);
    let count = |s: Style| made.iter().filter(|m| **m == s.name()).count();
    let showpieces = [
        Style::DoubleDrop,
        Style::BassTease,
        Style::LoopRoll,
        Style::FakeOut,
    ];
    let counts = showpieces.map(|s| (s.name(), count(s)));
    let quick = count(Style::QuickCut);
    let special: usize = counts.iter().map(|c| c.1).sum::<usize>() + quick;
    println!("{} mixes: {counts:?}, {quick} quick cuts", made.len());
    let kinds = counts.iter().filter(|c| c.1 > 0).count();
    assert!(kinds >= 3, "{counts:?}");
    assert!((made.len() / 10..=made.len() / 3).contains(&special));
    let shown = |m: &str| showpieces.iter().any(|s| s.name() == m);
    assert!(!made.windows(2).any(|w| shown(w[0]) && shown(w[1])));
    assert_clean(&o);
    assert_heard(&o);
}

/// **Every song of the night is heard**: from the doors, two minutes from one
/// coming on air to the next, less the part of a blend the next is on air
/// for; but for a song cut into the run up to midnight.
fn assert_heard(o: &Outcome) {
    let mut short = Vec::new();
    for w in o.played.windows(2) {
        let secs = (w[1].at - w[0].at).num_seconds();
        if secs < 120 {
            println!("{} {:?} {secs} s", w[0].at.format("%H:%M:%S"), w[0].track);
        }
        let to_midnight = (at(23, 50, 0)..at(0, 1, 0)).contains(&w[1].at);
        if secs < 90 && !to_midnight {
            short.push((w[0].at, &w[0].track, secs));
        }
    }
    assert!(short.is_empty(), "{short:?}");
}

/// How long a song is on air at the most, in seconds, but for one held or
/// played out around midnight: where the calm of the evening lets it stay.
const LONG: i64 = 360;

/// **Each song leads into the next, whenever the night begins**: over nights
/// that start minutes apart, and so take their own ways through the ranking,
/// few steps are too far in tempo to blend, all but two of them small enough
/// to pass; the energy moves little from one song to the next, into a change
/// of colour and out of it aside; and hardly a song stays on past six minutes.
#[test]
fn each_song_leads_into_the_next() {
    let (lib, r) = (measured_tracks(), ranking());
    thread::scope(|s| {
        for minute in [0, 2, 5, 7] {
            let (lib, r) = (&lib, r.clone());
            s.spawn(move || {
                let from = at(20, minute, 0);
                let o = ascent_night(lib.clone(), r, None, from, at(3, 0, 0), Vec::new());
                assert_leads(lib, &o, minute);
            });
        }
    });
}

/// The steps of the night `o`, begun `minute` minutes past eight, as
/// [`each_song_leads_into_the_next`] has them.
fn assert_leads(lib: &[Profile], o: &Outcome, minute: u32) {
    let track = |id: &TrackId| lib.iter().find(|t| t.id == *id).unwrap();
    let mut long = Vec::new();
    let steps: Vec<(f32, f32)> = o
        .played
        .windows(2)
        .map(|w| {
            let (a, b) = (track(&w[0].track), track(&w[1].track));
            let gap = tempo_gap(a.grid.bpm, b.grid.bpm);
            let step = (b.energy - a.energy).abs();
            println!(
                "20:{minute:02}: {} {:.0} → {:.0} BPM, energy {:.2} → {:.2}: {} → {}",
                w[1].at.format("%H:%M"),
                a.grid.bpm,
                b.grid.bpm,
                a.energy,
                b.energy,
                a.title,
                b.title
            );
            let midnight = (at(23, 50, 0)..at(0, 10, 0)).contains(&w[1].at);
            if (w[1].at - w[0].at).num_seconds() > LONG && !midnight {
                long.push(a.title.clone());
            }
            (gap, step)
        })
        .collect();
    let over = |most: f32| steps.iter().filter(|s| s.0 > most).count();
    let (apart, far) = (over(0.08), over(0.16));
    let big = steps.iter().filter(|s| s.1 > 0.12).count();
    let mean = steps.iter().map(|s| s.1).sum::<f32>() / steps.len() as f32;
    println!(
        "20:{minute:02}: {} steps: {apart} over 8% in tempo, {far} over 16%; {big} over 0.12 in energy, {mean:.3} on average; long: {long:?}",
        steps.len()
    );
    assert!(apart <= 10 && far <= 2, "20:{minute:02}: {apart} and {far}");
    assert!(big <= 20 && mean < 0.06, "20:{minute:02}: {big}, {mean:.3}");
    assert!(long.len() <= 2, "20:{minute:02}: {long:?}");
    assert_clean(o);
}

/// **Every special way of mixing has pairs on the night's songs**, and none
/// is so common that it is no choice.
#[test]
fn every_special_way_has_its_pairs() {
    let r = ranking();
    let mut songs: Vec<_> = measured_tracks()
        .into_iter()
        .filter_map(|p| Some((r.rank_of(&p)?, p)))
        .collect();
    songs.sort_by_key(|(rank, _)| *rank);
    let songs: Vec<_> = songs
        .into_iter()
        .map(|(rank, p)| (p, r.get(rank).is_some_and(Ranked::urban)))
        .collect();
    let bars = Bars::over(&songs);
    let possible = SPECIAL.map(|s| (s.name(), bars.possible(s)));
    println!("{} songs: {possible:?}", songs.len());
    assert!(possible.iter().all(|(_, n)| *n >= 100), "{possible:?}");
}

/// How long, in seconds, after a blend of `len` beats lets `t` in, its first
/// eight bars at `full` of its loudest or more begin; none for a track with
/// no such bars.
fn until_strong(t: &Profile, len: u32, full: f32) -> Option<f64> {
    let e = entry(t, len, 0.9);
    let alone = e.at + len - e.held();
    let strong = (0..4096u32)
        .step_by(16)
        .find(|&b| b + 32 > alone && t.sound.strength(b, b + 32).is_some_and(|s| s >= full))?;
    Some(f64::from(strong.saturating_sub(alone)) * t.grid.ms_per_beat() / 1000.0)
}

/// **The energy is in soon after a blend at the peak**: half the loud songs
/// are strong within fifteen seconds of playing alone, nine in ten within a
/// minute.
#[test]
fn the_energy_is_in_soon_after_a_blend() {
    let lib = measured_tracks();
    let mut waits: Vec<(f64, &str)> = lib
        .iter()
        .filter(|t| t.energy >= 0.7 && t.grid.bpm >= 118.0)
        .filter_map(|t| Some((until_strong(t, 64, 0.75)?, t.title.as_str())))
        .collect();
    waits.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = waits.len();
    println!(
        "{n}: median {:.0}, p75 {:.0}, p90 {:.0}",
        waits[n / 2].0,
        waits[n * 3 / 4].0,
        waits[n * 9 / 10].0
    );
    for (w, t) in waits.iter().rev().take(12) {
        println!("{w:.0} {t}");
    }
    assert!(waits[n / 2].0 < 15.0 && waits[n * 9 / 10].0 < 60.0);
}

/// **A long mix is heard for its song, not for its opening**: of the songs as
/// measured, let in at their start, whichever opens for longer than a quarter
/// of a minute has the rest of that, up to a minute and a half, on top of its
/// two minutes; and some of those that open for half a minute or more are let
/// in past their start by a warm-up blend.
#[test]
fn a_long_mix_is_heard_for_its_song() {
    let (mut long, mut sooner) = (0, 0);
    for t in &measured_tracks() {
        let beat = t.grid.ms_per_beat();
        let opening = f64::from(begins(t, 0)) * beat;
        if opening > 30_000.0 {
            long += 1;
            sooner += usize::from(entry(t, 64, 0.5).at > 0);
        }
        if let Some(left) = early_out(t, 0.0, 0, Stay::HEIGHT) {
            let counted = (opening - 15_000.0).clamp(0.0, 90_000.0);
            let left = f64::from(left) * beat;
            assert!(left >= counted + 120_000.0 - beat, "{}", t.title);
        }
    }
    assert!(long > 0 && sooner > 0, "{sooner} of {long}");
}

/// **A long dance mix is heard for its middle**: let in by a blend from the
/// one before and left for the one after, as the night plans both, nine in ten
/// are playing alone by where their heart begins or a minute and a half after, and play
/// on until their high point is over; and none for more than five minutes.
#[test]
fn a_long_mix_plays_its_middle() {
    let mut lib = measured_tracks();
    lib.retain(|t| t.grid.bpm >= 118.0 && !t.sound.is_empty() && t.duration_ms > 330_000);
    let (mut n, mut whole, mut middles) = (0, 0, Vec::new());
    for t in &lib {
        let Some(h) = heart(t) else { continue };
        let e = entry(t, 96, 0.7);
        let alone = e.plays(96);
        let out = early_out(t, f64::from(alone), e.at, Stay::HEIGHT).unwrap_or(t.beats());
        let ms = |b: u32| f64::from(b) * t.grid.ms_per_beat();
        let heard = ms(out - alone);
        n += 1;
        let good = ms(alone) <= ms(h.from) + 90_000.0 && out >= h.to;
        whole += usize::from(good);
        middles.push(f64::from(alone + out) / 2.0 / f64::from(t.beats()));
        if !good || heard > 300_000.0 {
            println!(
                "{}: {:.0} s, in at {:.0}, alone {:.0}, heart {:.0}–{:.0}, out {:.0}",
                t.title,
                ms(t.beats()) / 1e3,
                ms(e.at) / 1e3,
                ms(alone) / 1e3,
                ms(h.from) / 1e3,
                ms(h.to) / 1e3,
                ms(out) / 1e3
            );
        }
        assert!(heard <= 300_000.0, "{}", t.title);
    }
    middles.sort_by(f64::total_cmp);
    let half = middles[middles.len() / 2];
    println!("{whole} of {n}; the middle of what is heard is at {half:.2} of the song");
    assert!(whole * 10 >= n * 9, "{whole} of {n}");
    assert!((0.4..0.6).contains(&half), "{half}");
}

/// **A pair that meets in the middle leaves the song early too**: a trance
/// song at 140 mixed into one at 128, more than 8% away, is left where one
/// nearer in tempo would leave it, once its high point is over, and not minutes
/// later at its outro.
#[test]
fn a_song_is_left_early_for_one_it_meets_half_way() {
    let lib = measured_tracks();
    let named = |s: &str| lib.iter().find(|t| t.title.contains(s)).unwrap();
    let to = named("Need To Feel Loved");
    for (title, outro) in [("Born Slippy", 1012.0), ("Carte Blanche", 900.0)] {
        let from = named(title);
        let gap = tempo_gap(from.grid.bpm, to.grid.bpm);
        assert!(gap > TEMPO_BLEND && gap <= TEMPO_RIDE, "{title}: {gap}");
        let p = mix(from, to);
        assert!(p.style.lays(), "{title}: {}", p.why);
        // The next is under it 16 bars before it gives way.
        let out = early_out(from, 64.0, 0, Stay::HEIGHT).map(|b| f64::from(b - LAY_IN));
        assert_eq!(Some(p.start), out, "{title}");
        let ms = p.start * from.grid.ms_per_beat();
        assert!(p.start < outro && ms < HEART_MS, "{title}: {ms}");
    }
}

/// **Two dance songs are together for a long time**: every one that is laid
/// with another of the songs measured is with it for 16 bars or more, and most
/// for 24.
#[test]
fn dance_songs_are_together_for_a_long_time() {
    let mut lib = measured_tracks();
    lib.retain(|t| t.grid.bpm >= 118.0 && !t.sound.is_empty());
    let mut bars: Vec<f64> = lib
        .windows(2)
        .map(|w| mix(&w[0], &w[1]))
        .filter(|p| matches!(p.style, Style::Blend | Style::Drums))
        .map(|p| (p.end - p.start) / 4.0)
        .collect();
    bars.sort_by(f64::total_cmp);
    let short = bars.iter().filter(|b| **b < 16.0).count();
    let half = bars[bars.len() / 2];
    println!(
        "{} blends, half {half} bars or more, {short} under 16",
        bars.len()
    );
    assert!(half >= 24.0);
    assert!(short * 20 <= bars.len(), "{short} of {}", bars.len());
}

/// **A long dance mix is let in a little way in**, not held on its opening bars
/// while the one before plays out: seven in ten are a sixth of the way in or more
/// by the time they play alone. The rest are sung wherever they might be entered.
#[test]
fn a_long_mix_is_let_in_a_little_way_in() {
    let mut lib = measured_tracks();
    lib.retain(|t| t.grid.bpm >= 118.0 && !t.sound.is_empty() && t.duration_ms > 330_000);
    let mut within = 0;
    for t in &lib {
        let e = entry(t, 96, 0.7);
        let far = f64::from(e.plays(96)) / f64::from(t.beats());
        within += usize::from(far >= 1.0 / 6.0);
        if far < 1.0 / 6.0 {
            println!("{}: in at {}, alone at {far:.2} of it", t.title, e.at);
        }
    }
    assert!(within * 10 >= lib.len() * 7, "{within} of {}", lib.len());
}

/// **No song is let in too late to be heard**: whatever the blend and the hour,
/// one of three minutes or more has a third of itself left to play alone, and
/// one of two minutes or more the bars the next is made ready in.
#[test]
fn no_song_is_let_in_too_late_to_be_heard() {
    for t in measured_tracks().iter().filter(|t| t.duration_ms > 120_000) {
        for len in [32, 64, 96, 128] {
            for night in [0.4, 0.6, 0.9] {
                let e = entry(t, len, night);
                let left = t.beats().saturating_sub(e.plays(len));
                let long = t.duration_ms > 180_000;
                assert!(
                    !long || left * 3 >= t.beats(),
                    "{} into {len}: {e:?}",
                    t.title
                );
                // One entered at its very start has no more to give.
                let whole = e.at == 0;
                assert!(
                    whole || left > 160,
                    "{} into {len}, {left} left: {e:?}",
                    t.title
                );
            }
        }
    }
}

/// **The black before a drop comes now and again**: some of the songs that
/// drive have a pause for it, and most have none.
#[test]
fn the_black_before_a_drop_comes_now_and_again() {
    let lib = measured_tracks();
    let mut found = Vec::new();
    for t in &lib {
        let p = Playing::of(t.clone());
        if let Some(h) = hush(&p.feel, &p.sound) {
            let s = t.grid.ms_at(h.drop) / 1_000.0;
            println!("{:>4}:{:02}  {}", s as u32 / 60, s as u32 % 60, t.title);
            found.push(t.title.clone());
        }
    }
    println!("{} of {}", found.len(), lib.len());
    let n = found.len();
    assert!(n >= 10 && n * 3 <= lib.len(), "{n} of {}", lib.len());
}

/// Whether the voice of `a` is turned out in the middle of a line in `p`.
fn cuts_line(p: &Plan, a: &Profile) -> bool {
    let out = p.steps.iter().find(|s| turns_out(&s.act));
    out.map(|s| s.at as u32)
        .is_some_and(|b| b > 0 && a.sound.sings(b - 1) && a.sound.sings(b))
}

/// **Few songs lose their voice in the middle of a line**: by day, when a song
/// plays to its outro and R&B is sung there without a rest, nine mixes in
/// twenty at the most, and one in five in the dance hours.
#[test]
fn few_voices_are_cut_in_a_line() {
    let lib = measured_tracks();
    let r = ranking();
    let o = ascent_night(
        lib.clone(),
        r.clone(),
        None,
        at(14, 0, 0),
        at(3, 0, 0),
        Vec::new(),
    );
    let track = |id| lib.iter().find(|t| t.id == id).unwrap();
    let urban = |t: &Profile| r.rank_of(t).and_then(|x| r.get(x)).unwrap().urban();
    let cut = |party: bool| {
        let from = if party { at(22, 0, 0) } else { at(14, 0, 0) };
        let to = if party { at(3, 0, 0) } else { at(20, 0, 0) };
        let laid: Vec<bool> = o
            .played
            .windows(2)
            .filter(|w| w[1].at >= from && w[1].at < to)
            .filter_map(|w| {
                let (a, b) = (track(w[0].track.clone()), track(w[1].track.clone()));
                let p = plan(&Pair {
                    from: a,
                    from_deck: 1,
                    to: b,
                    to_deck: 2,
                    now: 32.0,
                    night: if party { 0.8 } else { 0.5 },
                    level: 1.0,
                    early: party,
                    entered: 0,
                    urban: urban(a) && urban(b),
                });
                p.style.lays().then(|| cuts_line(&p, a))
            })
            .collect();
        let cut = laid.iter().filter(|c| **c).count();
        println!("party {party}: {cut} of {} cut", laid.len());
        cut as f32 / laid.len() as f32
    };
    let (day, dance) = (cut(false), cut(true));
    assert!(day <= 0.45, "{day:.2} by day");
    assert!(dance <= 0.2, "{dance:.2} in the dance hours");
}
