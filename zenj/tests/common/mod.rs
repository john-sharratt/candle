//! New Year's Eve as the night tests run it: the shipped config's curve,
//! midnight, set end, ambience and people; a seeded library; the party's
//! phases — R&B in the background until the doors at 20:00, the wind-down
//! from 01:30, the end at 03:00.
//!
//! Each test binary includes this module and uses its own part of it.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::Path;

use chrono::{DateTime, Local, NaiveDate, TimeZone};
use zenj::brain::curve::Curve;
use zenj::config::Config;
use zenj::midi::Map;
use zenj::music::{Profile, TrackId};
use zenj::sim::judge::phase::Party;
use zenj::sim::library::library;
use zenj::sim::mishap::{Befalls, Mishap};
use zenj::sim::night::{run, Asked, Outcome, Setup};

/// `h:m:s` of New Year's Eve, or of New Year's Day for an hour before noon.
pub fn at(h: u32, m: u32, s: u32) -> DateTime<Local> {
    let d = match h {
        0..12 => NaiveDate::from_ymd_opt(2027, 1, 1),
        _ => NaiveDate::from_ymd_opt(2026, 12, 31),
    };
    Local
        .from_local_datetime(&d.unwrap().and_hms_opt(h, m, s).unwrap())
        .earliest()
        .unwrap()
}

fn config() -> Config {
    Config::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("zenj.yaml")).unwrap()
}

/// The night's library, from `seed`.
pub fn tracks(seed: u64) -> Vec<Profile> {
    library(seed, 800, &config().names())
}

/// The night from `from` until `until`, on library `seed`, with `mishaps`.
pub fn nye(
    seed: u64,
    from: DateTime<Local>,
    until: DateTime<Local>,
    mishaps: &[(DateTime<Local>, Mishap)],
) -> Outcome {
    nye_with(seed, from, until, mishaps, BTreeMap::new(), Vec::new())
}

/// The night from `from` until `until`, on library `seed`, with `mishaps`,
/// rekordbox's browser showing `playlists`, the brain asked `asks`.
pub fn nye_with(
    seed: u64,
    from: DateTime<Local>,
    until: DateTime<Local>,
    mishaps: &[(DateTime<Local>, Mishap)],
    playlists: BTreeMap<String, Vec<TrackId>>,
    asks: Vec<Asked>,
) -> Outcome {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let c = config();
    let people: BTreeMap<String, f32> =
        c.people.iter().map(|p| (p.name.clone(), p.share)).collect();
    let end = c.end().unwrap();
    let ambience = c.ambience().unwrap();
    run(Setup {
        library: tracks(seed),
        people,
        request_share: c.request_share,
        curve: Curve::of(c.night, &c.curve).unwrap(),
        midnight: c.midnight().unwrap(),
        party: Party {
            doors: ambience.until,
            wind_down: at(1, 30, 0),
            end,
        },
        ambience,
        start: from,
        stop: until,
        map: Map::load(&dir.join("maps").join("rekordbox-7.yaml")).unwrap(),
        collection: std::env::temp_dir().join("zenj-night-sim"),
        mishaps: mishaps
            .iter()
            .map(|(at, what)| Befalls {
                at: *at,
                what: what.clone(),
            })
            .collect(),
        playlists,
        asks,
    })
}

/// What ZenJ said last before each failure: at least this many lines.
pub const SAID: usize = 6;

/// Panics, when the night was not clean, with every failure in time order,
/// each followed by what ZenJ said in the half minute before it, and never
/// fewer than its last [`SAID`] lines.
pub fn assert_clean(o: &Outcome) {
    if o.verdict.clean() {
        return;
    }
    let mut s = o.verdict.to_string();
    s.push_str("\nZenJ, before each:\n");
    for f in &o.verdict.failures {
        s.push_str(&format!("  {f}\n"));
        let from = f.at - chrono::Duration::seconds(30);
        let upto = o.log.partition_point(|(t, _)| *t <= f.at);
        let recent = o.log[..upto].iter().filter(|(t, _)| *t >= from).count();
        for (t, line) in &o.log[upto - recent.max(SAID).min(upto)..upto] {
            s.push_str(&format!("    {} {line}\n", t.format("%H:%M:%S%.3f")));
        }
    }
    panic!("{s}");
}

/// The set, track by track: what a failed assertion is read beside.
pub fn set(o: &Outcome) -> String {
    o.played
        .iter()
        .map(|p| {
            format!(
                "{} deck {} {} (energy {:.2}, target {:.2})\n",
                p.at.format("%H:%M:%S"),
                p.deck,
                p.track,
                p.energy,
                p.target
            )
        })
        .collect()
}
