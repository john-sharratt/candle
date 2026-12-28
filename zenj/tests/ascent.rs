//! The party walking the night's ranking, *NYE Ascent* (`docs/zenj.md`
//! §5.2), on the simulated rekordbox: the shortlist led by the pace from the
//! doors, the midnight track the biggest anthem at the trance end, and — in
//! the nights marked `#[ignore]`, which need the gateway and ZenJ's service
//! key — every pick asked of the real Zen over its knowledge base, answered
//! in the schema's one form, inside the deadline, its answer reaching the
//! brain as late as Zen took.
//!
//! Run the live nights with
//! `cargo test -p zenj --test ascent -- --ignored --nocapture --test-threads=1`
//! (`ZENJ_GATEWAY` naming the gateway when this machine is not ZenJ's).

mod common;

use std::sync::Arc;
use std::thread;

use chrono::{DateTime, Local};
use common::{
    ascent_night, assert_clean, at, measured_tracks, ranked_tracks, ranking, set, tracks, zen,
};
use zenj::ascent::spice::Colour;
use zenj::ascent::{read, Priority, Ranking};
use zenj::brain::run::Ask;
use zenj::music::{Profile, TrackId};
use zenj::sim::night::{Asked, Outcome};

/// Each track played, with its rank when the ranking holds it.
fn ranks(o: &Outcome, lib: &[Profile], r: &Ranking) -> Vec<(DateTime<Local>, Option<u32>)> {
    o.played
        .iter()
        .map(|p| {
            let t = lib.iter().find(|t| t.id == p.track);
            (p.at, t.and_then(|t| r.rank_of(t)))
        })
        .collect()
}

/// The night as a DJ reads it back: each track on air with its rank and
/// song, each choice with its reason and its line for the room, and what Zen
/// was asked and how long it took.
fn timeline(o: &Outcome, lib: &[Profile], r: &Ranking) -> String {
    let mut s = String::new();
    for (t, line) in &o.log {
        let keep = line.starts_with("Next:")
            || line.starts_with("Track:")
            || line.starts_with("Moment:")
            || line.starts_with("Fault:")
            || line.starts_with("answered:");
        if keep {
            s.push_str(&format!("{} {line}\n", t.format("%H:%M:%S")));
        }
    }
    s.push_str("\nOn air:\n");
    for (t, rank) in ranks(o, lib, r) {
        let song = rank.and_then(|x| r.get(x)).map_or("—", |t| t.song.as_str());
        let rank = rank.map_or("  —".into(), |x| format!("#{x:3}"));
        s.push_str(&format!("  {} {rank} {song}\n", t.format("%H:%M")));
    }
    if !o.zen.is_empty() {
        let mut took: Vec<u64> = o.zen.iter().map(|c| c.took_ms).collect();
        took.sort();
        let q = |f: f64| took[((took.len() - 1) as f64 * f).round() as usize];
        s.push_str(&format!(
            "\nZen: {} picks asked, {} answered in form; took median {} ms, p90 {} ms, max {} ms\n",
            o.zen.len(),
            o.zen
                .iter()
                .filter(|c| c
                    .answer
                    .as_ref()
                    .ok()
                    .and_then(|a| read(a, c.question.offers))
                    .is_some())
                .count(),
            q(0.5),
            q(0.9),
            q(1.0)
        ));
    }
    s
}

/// Every pick Zen was asked answered in the schema's form, naming a track
/// on the shortlist.
fn assert_zen_answered(o: &Outcome) {
    assert!(!o.zen.is_empty(), "Zen was never asked");
    for c in &o.zen {
        let answer = c.answer.as_ref().unwrap_or_else(|e| {
            panic!("asked at {} ms, no answer: {e}", c.at_ms);
        });
        assert!(
            read(answer, c.question.offers).is_some(),
            "asked at {} ms, answered off the form: {answer}",
            c.at_ms
        );
    }
}

/// The rank on air at `when`.
fn on_air_at(o: &Outcome, lib: &[Profile], r: &Ranking, when: DateTime<Local>) -> Option<u32> {
    ranks(o, lib, r)
        .into_iter()
        .take_while(|(t, _)| *t <= when)
        .last()
        .and_then(|(_, x)| x)
}

/// **From the doors to the hour after midnight the party walks the
/// ranking**, with no Zen: the shortlist's best each time, led by the pace —
/// climbing to the trance end by midnight, the midnight track the biggest
/// anthem there — and the night clean.
#[test]
fn the_party_walks_the_ranking() {
    let r = ranking();
    let lib = ranked_tracks(1);
    let o = ascent_night(
        lib.clone(),
        r.clone(),
        None,
        at(20, 0, 0),
        at(0, 40, 0),
        Vec::new(),
    );
    let line = timeline(&o, &lib, &r);
    assert!(o.played.len() >= 40, "too few tracks:\n{line}");
    assert_clean(&o);
    let at_2130 = on_air_at(&o, &lib, &r, at(21, 30, 0)).unwrap();
    let at_2330 = on_air_at(&o, &lib, &r, at(23, 30, 0)).unwrap();
    let at_0010 = on_air_at(&o, &lib, &r, at(0, 10, 0)).unwrap();
    assert!(at_2130 < at_2330, "it climbs:\n{line}");
    assert!(
        at_0010 >= r.shape().peak_lo,
        "the trance end after midnight:\n{line}"
    );
    // Through midnight, the biggest anthem at the trance end: Delerium's
    // Silence, played in 12 published NYE sets, its EDM remix being another
    // mix at its own rank.
    let midnight = on_air_at(&o, &lib, &r, at(0, 0, 30)).unwrap();
    assert_eq!(
        r.get(midnight).unwrap().song,
        "Delerium – Silence",
        "{line}"
    );
}

/// **New Year's Eve on a library and its ranking together**: the afternoon
/// is the library's R&B in the background, and from the doors the party
/// walks the ranking — no track it does not hold — to the set's end, clean.
#[test]
fn the_afternoon_then_the_ranking_to_the_end() {
    let r = ranking();
    let mut lib = tracks(2);
    lib.extend(ranked_tracks(2));
    let o = ascent_night(
        lib.clone(),
        r.clone(),
        None,
        at(14, 0, 0),
        at(3, 20, 0),
        Vec::new(),
    );
    let line = timeline(&o, &lib, &r);
    println!("{line}");
    assert!(o.played.len() >= 13 * 8, "too few tracks:\n{}", set(&o));
    assert_clean(&o);
    let after_doors: Vec<Option<u32>> = ranks(&o, &lib, &r)
        .into_iter()
        .filter(|(t, _)| *t >= at(20, 10, 0))
        .map(|(_, x)| x)
        .collect();
    assert!(
        after_doors.iter().all(Option::is_some),
        "an unranked track after the doors:\n{line}"
    );
}

/// The last rank of `stage`.
fn last_of(r: &Ranking, stage: &str) -> u32 {
    let mut of = r.tracks().iter().filter(|t| t.stage == stage);
    of.next_back().unwrap().rank
}

fn last_r_and_b(r: &Ranking) -> u32 {
    last_of(r, "r&b / soul")
}

fn last_hip_hop(r: &Ranking) -> u32 {
    last_of(r, "hip hop")
}

/// **The night leans to the high-priority songs**, with no Zen: through the
/// R&B and hip hop, where most of them are, on the way up, they are half as
/// many again of what plays as of what the ranking holds there; the night
/// clean, still at the trance end after midnight and back by the R&B for its
/// last song. And its songs that
/// beat-mix are left early: with those that do not they average under four
/// minutes, where played whole they would five and a half.
#[test]
fn the_night_leans_to_the_high_priority_songs() {
    let r = ranking();
    let is_high = |x: u32| r.get(x).is_some_and(|t| t.priority == Priority::High);
    let share = |of: &[u32]| of.iter().filter(|x| is_high(**x)).count() as f64 / of.len() as f64;
    let cool = last_hip_hop(&r);
    let first: Vec<u32> = (1..=cool).collect();
    let ranked = share(&first);
    // On the songs as they measure, and on songs made up at their tempos.
    let night = |lib: Vec<Profile>| {
        let o = ascent_night(
            lib.clone(),
            r.clone(),
            None,
            at(20, 0, 0),
            at(3, 10, 0),
            Vec::new(),
        );
        let line = timeline(&o, &lib, &r);
        assert_clean(&o);
        let played: Vec<u32> = ranks(&o, &lib, &r)
            .into_iter()
            .filter_map(|(_, x)| x)
            .collect();
        let climb: Vec<u32> = played.iter().copied().take_while(|x| *x <= cool).collect();
        let high = share(&climb);
        let minutes = 420.0 / played.len() as f64;
        println!(
            "{} played, {minutes:.2} minutes each; the first {}: {high:.2} high priority against {ranked:.2} ranked there; {} in all\n{line}",
            played.len(),
            climb.len(),
            played.iter().filter(|x| is_high(**x)).count()
        );
        assert!(high > 1.5 * ranked, "{high:.2} of {ranked:.2}:\n{line}");
        assert!(minutes < 4.1, "{minutes:.2} minutes each:\n{line}");
        let at_0010 = on_air_at(&o, &lib, &r, at(0, 10, 0)).unwrap();
        assert!(at_0010 >= r.shape().peak_lo, "{line}");
        let at_0259 = on_air_at(&o, &lib, &r, at(2, 59, 0)).unwrap();
        // Within the ten places of the pace a pick may be off by.
        assert!(at_0259 <= last_r_and_b(&r) + 10, "back by the R&B:\n{line}");
    };
    thread::scope(|s| {
        s.spawn(|| night(measured_tracks()));
        s.spawn(|| night(ranked_tracks(6)));
    });
}

/// **The night is never all one kind of music for long**, with no Zen, on the
/// songs as they measure: once house and trance have it, V-pop, R&B and pop
/// come among them, no more than seven songs apart but for the half hour
/// around midnight and the last walk home, and the climb goes on from where it
/// was.
#[test]
fn the_night_changes_colour() {
    let r = ranking();
    let lib = measured_tracks();
    let o = ascent_night(
        lib.clone(),
        r.clone(),
        None,
        at(20, 0, 0),
        at(3, 10, 0),
        Vec::new(),
    );
    let line = timeline(&o, &lib, &r);
    println!("{line}");
    assert_clean(&o);
    let played: Vec<(DateTime<Local>, Colour)> = ranks(&o, &lib, &r)
        .into_iter()
        .filter_map(|(t, x)| Some((t, Colour::of(r.get(x?)?))))
        .collect();
    let around_midnight = at(23, 40, 0)..at(0, 20, 0);
    let home = at(2, 15, 0);
    let (mut run, mut longest) = (0, 0);
    for (t, c) in played.iter().filter(|(t, _)| *t < home) {
        run = match *c == Colour::Club && !around_midnight.contains(t) {
            true => run + 1,
            false => 0,
        };
        longest = longest.max(run);
    }
    assert!(longest <= 7, "{longest} club songs in a row:\n{line}");
    let late = played.iter().filter(|(t, _)| *t >= at(22, 30, 0));
    let of = |c: Colour| late.clone().filter(|(_, x)| *x == c).count();
    let (v, rnb) = (of(Colour::VPop), of(Colour::Rnb));
    assert!(v >= 2 && rnb >= 2, "{v} V-pop, {rnb} R&B:\n{line}");
}

/// The ask the room makes: `who` says `text`.
fn said(when: DateTime<Local>, who: &str, text: &str) -> Asked {
    let (who, text) = (who.to_string(), text.to_string());
    Asked {
        at: when,
        ask: Box::new(move |_| Ask::Said { who, text }),
    }
}

/// A request for `query` by `by`, for `note`.
fn request(when: DateTime<Local>, query: &str, by: &str, note: &str) -> Asked {
    let (query, by, note) = (query.to_string(), by.to_string(), note.to_string());
    Asked {
        at: when,
        ask: Box::new(move |reply| Ask::Request {
            query,
            by,
            note,
            urgency: 0.8,
            now: false,
            reply,
        }),
    }
}

/// **Zen picks the climb to midnight and the hour after it**, live: every
/// pick asked over the knowledge base and answered in form inside the
/// deadline, the night clean, the party at the trance end through midnight.
#[test]
#[ignore = "asks the real Zen through the gateway"]
fn zen_picks_the_climb_to_midnight() {
    let r = ranking();
    let lib = ranked_tracks(3);
    let o = ascent_night(
        lib.clone(),
        r.clone(),
        Some(zen("climb")),
        at(22, 0, 0),
        at(0, 40, 0),
        Vec::new(),
    );
    let line = timeline(&o, &lib, &r);
    println!("{line}");
    assert_zen_answered(&o);
    assert_clean(&o);
    assert!(
        on_air_at(&o, &lib, &r, at(0, 10, 0)).unwrap() >= r.shape().peak_lo,
        "{line}"
    );
}

/// **Zen hears the room and keeps a request**, live: a tired floor asking
/// for something to sing, and Yen's request placed mid-climb, played that
/// night.
#[test]
#[ignore = "asks the real Zen through the gateway"]
fn zen_hears_the_room_and_keeps_a_request() {
    let r = ranking();
    let lib = ranked_tracks(4);
    let asks = vec![
        said(at(22, 20, 0), "John", "floor's getting a bit empty"),
        said(
            at(22, 21, 0),
            "Yen",
            "my feet hurt, play something we can sing to",
        ),
        request(
            at(22, 40, 0),
            "Rihanna We Found Love",
            "Yen",
            "for her sister",
        ),
    ];
    let o = ascent_night(
        lib.clone(),
        r.clone(),
        Some(zen("room")),
        at(22, 0, 0),
        at(23, 40, 0),
        asks,
    );
    let line = timeline(&o, &lib, &r);
    println!("{line}");
    assert_zen_answered(&o);
    assert_clean(&o);
    assert!(
        o.played.iter().any(|p| p.track == TrackId("nye287".into())),
        "Yen's request was not played:\n{line}"
    );
}

/// **Zen picks the whole party**, live: from the doors, up the ranking to
/// midnight, the hour held at the trance end, and the walk back down to the
/// set's end — every pick Zen's, on the songs as rekordbox measured them, the
/// night clean.
#[test]
#[ignore = "asks the real Zen through the gateway"]
fn zen_picks_the_whole_party() {
    let r: Arc<Ranking> = ranking();
    let lib = measured_tracks();
    let o = ascent_night(
        lib.clone(),
        r.clone(),
        Some(zen("party")),
        at(20, 0, 0),
        at(3, 10, 0),
        Vec::new(),
    );
    let line = timeline(&o, &lib, &r);
    println!("{line}");
    assert_zen_answered(&o);
    assert_clean(&o);
    let at_0010 = on_air_at(&o, &lib, &r, at(0, 10, 0)).unwrap();
    let at_0255 = on_air_at(&o, &lib, &r, at(2, 55, 0)).unwrap();
    assert!(at_0010 >= r.shape().peak_lo, "{line}");
    assert!(at_0255 <= last_hip_hop(&r), "the walk back down:\n{line}");
}
