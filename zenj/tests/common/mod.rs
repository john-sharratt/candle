//! New Year's Eve as the night tests run it: the shipped config's curve,
//! midnight, set end, ambience and people; a seeded library, or the night's
//! own ranking as one; the party's phases — R&B in the background until the
//! doors at 20:00, the wind-down from 01:30, the end at 03:00; and Zen, when
//! a night asks it live.
//!
//! Each test binary includes this module and uses its own part of it.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::{DateTime, Local, NaiveDate, TimeZone};
use zenj::ascent::{studied, Ranking};
use zenj::brain::curve::Curve;
use zenj::brain::mixing::Sheets;
use zenj::config::Config;
use zenj::midi::Map;
use zenj::music::{Camelot, Grid, Phrase, Profile, TrackId};
use zenj::sim::ascent;
use zenj::sim::effects::{Choose, SimZen};
use zenj::sim::judge::phase::Party;
use zenj::sim::library::library;
use zenj::sim::mishap::{Befalls, Mishap};
use zenj::sim::night::{run, Asked, Outcome, Setup, Touched};
use zenj::zen::{Zen, ZenCfg};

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

pub fn config() -> Config {
    Config::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("zenj.yaml")).unwrap()
}

/// The night's library, from `seed`.
pub fn tracks(seed: u64) -> Vec<Profile> {
    library(seed, 800, &config().names())
}

/// The repository's root, which ZenJ is started from.
pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// The knowledge base the shipped config names.
pub fn ranking() -> Arc<Ranking> {
    let kb = config().kb;
    Arc::new(Ranking::load(&root().join(&kb), &kb).unwrap())
}

/// The ranking as a library, from `seed`.
pub fn ranked_tracks(seed: u64) -> Vec<Profile> {
    ascent::library(&ranking(), seed, &config().names())
}

/// The ranking as a library of the songs as rekordbox measured them: each its
/// own length, grid, key, energy, phrases, levels bar by bar and voice; one
/// not studied yet stays made up.
pub fn measured_tracks() -> Vec<Profile> {
    let r = ranking();
    let all = studied::load(&root().join(&config().kb)).unwrap();
    let mut lib = ranked_tracks(1);
    for p in &mut lib {
        // By name: the songs are kept in the order they were studied in.
        let song = &r.get(r.rank_of(p).unwrap()).unwrap().song;
        let Some(s) = all.iter().find(|s| s.song == *song) else {
            continue;
        };
        let Some(m) = &s.analysis else { continue };
        p.duration_ms = s.length_ms.unwrap();
        p.grid = Grid {
            bpm: m.bpm,
            first_beat_ms: m.first_beat_ms,
        };
        p.key = m.key.as_deref().and_then(Camelot::parse);
        p.energy = m.energy;
        p.phrases = m
            .phrases
            .iter()
            .map(|&(kind, start, end)| Phrase { kind, start, end })
            .collect();
        let sound = m.levels.sound();
        p.sound = match r.sung(p) {
            Some(voice) => sound.sung(voice, &p.grid),
            None => sound,
        };
    }
    lib
}

/// Zen as the night asks it, through the gateway, as the service `zenj`, on
/// a conversation of its own for the run `name`. The gateway is the shipped
/// config's — the machine ZenJ runs on reaches it at 127.0.0.1 — unless
/// `ZENJ_GATEWAY` names the one this machine reaches.
pub fn zen(name: &str) -> SimZen {
    let c = config();
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let cfg = ZenCfg {
        gateway: std::env::var("ZENJ_GATEWAY").unwrap_or(c.zen.gateway),
        night: format!("sim-{name}-{stamp}"),
        ..c.zen
    };
    SimZen::new(Zen::new(cfg, &root()).unwrap()).unwrap()
}

/// A night from `from` until `until` on `library`, walking `ranking` from
/// the doors, Zen asked when it is given, the brain asked `asks`.
pub fn ascent_night(
    library: Vec<Profile>,
    ranking: Arc<Ranking>,
    zen: Option<SimZen>,
    from: DateTime<Local>,
    until: DateTime<Local>,
    asks: Vec<Asked>,
) -> Outcome {
    setup_night(
        library,
        Some(ranking),
        zen,
        None,
        from,
        until,
        &[],
        BTreeMap::new(),
        asks,
        Vec::new(),
    )
}

/// A night from `from` until `until` on `library`, walking `ranking` from the
/// doors, every mix put to `choose` as it would be to Zen.
pub fn chosen_night(
    library: Vec<Profile>,
    ranking: Arc<Ranking>,
    choose: Choose,
    from: DateTime<Local>,
    until: DateTime<Local>,
) -> Outcome {
    setup_night(
        library,
        Some(ranking),
        None,
        Some(choose),
        from,
        until,
        &[],
        BTreeMap::new(),
        Vec::new(),
        Vec::new(),
    )
}

/// The night from `from` until `until`, on library `seed`, a person's hands
/// on the FLX4 as `touches` has them.
pub fn nye_touched(
    seed: u64,
    from: DateTime<Local>,
    until: DateTime<Local>,
    touches: Vec<Touched>,
) -> Outcome {
    nye_visited(seed, from, until, touches, &[])
}

/// The night from `from` until `until`, on library `seed`, a person's hands
/// on the FLX4 as `touches` has them, and what else befalls it.
pub fn nye_visited(
    seed: u64,
    from: DateTime<Local>,
    until: DateTime<Local>,
    touches: Vec<Touched>,
    mishaps: &[(DateTime<Local>, Mishap)],
) -> Outcome {
    setup_night(
        tracks(seed),
        None,
        None,
        None,
        from,
        until,
        mishaps,
        BTreeMap::new(),
        Vec::new(),
        touches,
    )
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
    setup_night(
        tracks(seed),
        None,
        None,
        None,
        from,
        until,
        mishaps,
        playlists,
        asks,
        Vec::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn setup_night(
    library: Vec<Profile>,
    ranking: Option<Arc<Ranking>>,
    zen: Option<SimZen>,
    mixes: Option<Choose>,
    from: DateTime<Local>,
    until: DateTime<Local>,
    mishaps: &[(DateTime<Local>, Mishap)],
    playlists: BTreeMap<String, Vec<TrackId>>,
    asks: Vec<Asked>,
    touches: Vec<Touched>,
) -> Outcome {
    let c = config();
    let people: BTreeMap<String, f32> =
        c.people.iter().map(|p| (p.name.clone(), p.share)).collect();
    let end = c.end().unwrap();
    let ambience = c.ambience().unwrap();
    run(Setup {
        library,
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
        map: Map::hands(),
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
        touches,
        ranking,
        sheets: Arc::new(match zen.is_some() || mixes.is_some() {
            true => Sheets::load(&root().join(&c.kb), &c.state).unwrap(),
            false => Sheets::default(),
        }),
        zen,
        mixes,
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
