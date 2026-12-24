//! The party on *NYE Ascent*'s songs as rekordbox measured them — their own
//! grids, keys, phrases, levels and voices (`docs/zenj.md` §5.2) — rather
//! than on club tracks made up at their tempos: what the mixes of the real
//! night are, counted.

mod common;

use std::collections::BTreeMap;

use common::{ascent_night, assert_clean, at, measured_tracks, ranking, set};
use zenj::brain::entry::{entry, REPEATS};
use zenj::brain::transition::{plan, Pair};
use zenj::control::{Band, Knob};
use zenj::music::Profile;
use zenj::plan::{Move, Plan, Style};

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
    })
}

/// How many beats of `p` past its bass swap the playing song `a` is heard
/// singing on.
fn sung_past_swap(p: &Plan, a: &Profile) -> usize {
    let bass_out = Move::Set {
        knob: Knob::Eq(1, Band::Low),
        to: 0.0,
    };
    let swap = p.steps.iter().find(|s| s.act == bass_out).unwrap().at;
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
