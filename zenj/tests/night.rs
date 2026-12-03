//! A night of ZenJ's, simulated end to end (`docs/zenj_simulation.md`): the
//! brain choosing, the load scenario, the conductor loading and mixing,
//! against a rekordbox made of code, in virtual time — and the night held to
//! what a night must never do.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use chrono::{DateTime, Local, NaiveDate, TimeZone};
use zenj::brain::curve::{Curve, PointCfg};
use zenj::midi::Map;
use zenj::sim::library::library;
use zenj::sim::night::{run, Outcome, Setup};

fn at(day: NaiveDate, h: u32, m: u32) -> DateTime<Local> {
    Local
        .from_local_datetime(&day.and_hms_opt(h, m, 0).unwrap())
        .earliest()
        .unwrap()
}

/// New Year's Eve from `from` for `hours`, on a seeded library.
fn night(seed: u64, from: (u32, u32), hours: i64) -> Outcome {
    let day = NaiveDate::from_ymd_opt(2026, 12, 31).unwrap();
    let curve = Curve::of(
        day,
        &[
            ("18:00", 0.30),
            ("21:00", 0.55),
            ("23:30", 0.85),
            ("00:00", 0.95),
            ("02:00", 0.70),
            ("06:00", 0.40),
        ]
        .map(|(at, energy)| PointCfg {
            at: at.into(),
            energy,
        }),
    )
    .unwrap();
    let start = at(day, from.0, from.1);
    let maps = Path::new(env!("CARGO_MANIFEST_DIR")).join("maps");
    run(Setup {
        library: library(seed, 600, &["john".to_string(), "yen".to_string()]),
        people: BTreeMap::from([("john".into(), 0.5), ("yen".into(), 0.5)]),
        request_share: 0.2,
        curve,
        midnight: at(day.succ_opt().unwrap(), 0, 0),
        start,
        end: start + chrono::Duration::hours(hours),
        map: Map::load(&maps.join("rekordbox-7.yaml")).unwrap(),
        collection: std::env::temp_dir().join("zenj-night-sim"),
    })
}

/// What the night did, said: its set, its overlaps, its silences, its
/// faults — what a failed assertion is read beside.
fn said(o: &Outcome) -> String {
    let mut s = String::new();
    for p in &o.played {
        s.push_str(&format!(
            "{} deck {} {} (energy {:.2}, target {:.2})\n",
            p.at.format("%H:%M:%S"),
            p.deck,
            p.track,
            p.energy,
            p.target
        ));
    }
    for v in &o.overlaps {
        s.push_str(&format!(
            "overlap {} {:.1} s, bpm gap {:.2}, phase gap {:.3}\n",
            v.at.format("%H:%M:%S"),
            v.ms / 1000.0,
            v.bpm_gap,
            v.phase_gap
        ));
    }
    s.push_str(&format!(
        "silent {:.1} s, longest {:.1} s; automix {}; ignored {:?}\nfaults: {:#?}",
        o.silent_ms / 1000.0,
        o.longest_silence_ms / 1000.0,
        o.automix,
        o.ignored,
        o.faults
    ));
    s
}

/// The outcomes a night is held to (§1).
fn holds(o: &Outcome, hours: i64) {
    let report = said(o);
    // Music: from the first track to the end, never more than a beat of
    // silence at once.
    assert!(o.longest_silence_ms <= 600.0, "a silence:\n{report}");
    // A track every few minutes, never one twice.
    let tracks: Vec<_> = o.played.iter().map(|p| &p.track).collect();
    let distinct: BTreeSet<_> = tracks.iter().collect();
    assert_eq!(distinct.len(), tracks.len(), "a track twice:\n{report}");
    assert!(
        o.played.len() as i64 >= hours * 8,
        "too few tracks ({}):\n{report}",
        o.played.len()
    );
    // Transitions: two decks together only in time with each other.
    for v in &o.overlaps {
        assert!(v.bpm_gap <= 0.5, "tempos apart in a blend:\n{report}");
        assert!(
            v.phase_gap <= 0.05,
            "beats out of phase in a blend:\n{report}"
        );
    }
    // The set follows the curve.
    for p in &o.played[1..] {
        assert!(
            (p.energy - p.target).abs() <= 0.35,
            "a track far from the curve:\n{report}"
        );
    }
    assert!(o.faults.is_empty(), "faults:\n{report}");
    assert!(!o.automix, "Automix took over:\n{report}");
}

/// **An hour of the evening plays end to end**: chosen, stocked, loaded,
/// mixed, without silence, faults or a track twice.
#[test]
fn an_hour_of_the_evening() {
    let o = night(1, (20, 0), 1);
    holds(&o, 1);
}

/// **The whole night, 18:00 to 06:00, through midnight**: twelve hours of
/// the curve rising to the countdown and falling to the morning, held to
/// the same outcomes as an hour.
#[test]
fn twelve_hours_through_midnight() {
    let o = night(2, (18, 0), 12);
    holds(&o, 12);
}
