//! Zen's planning of the mixes (`brain::mixing`), on the ranked songs as they
//! measure: every way it is offered plays cleanly, and, asked live, what it
//! chooses.

mod common;

use std::thread;
use std::time::{Duration, Instant};

use chrono::{DateTime, Local};
use common::{assert_clean, at, chosen_night, measured_tracks, ranking, root, zen};
use zenj::brain::mixing::sheet::sheet;
use zenj::brain::mixing::turn::{read, Depth, Question};
use zenj::brain::mixing::ways::ways;
use zenj::brain::mixing::Sheets;
use zenj::brain::transition::Pair;
use zenj::music::Profile;
use zenj::sim::night::Outcome;

/// The pairs Zen is tried on, the playing song first: titles as the ranking
/// has them. Voices that answer each other, a wordless song into a sung one
/// and out of one, keys that clash, R&B, and an anthem.
const PAIRS: [(&str, &str); 12] = [
    ("Sun & Moon", "An Angel's Love"),
    ("Concrete Angel", "Sun & Moon"),
    ("Memories", "Concrete Angel"),
    ("Silence", "Adagio For Strings"),
    ("Satellite", "Airwave"),
    ("Airwave", "Take Me Away"),
    ("Titanium", "Don't You Worry Child"),
    ("Save The World", "Clarity"),
    ("We Found Love", "Titanium"),
    ("The Way I Love You", "I Like the Way"),
    ("Levels", "One More Time"),
    ("For An Angel", "Children"),
];

fn named<'a>(songs: &'a [Profile], title: &str) -> Option<&'a Profile> {
    songs.iter().find(|p| p.title.starts_with(title))
}

fn pair<'a>(from: &'a Profile, to: &'a Profile, urban: bool) -> Pair<'a> {
    Pair {
        from,
        from_deck: 1,
        to,
        to_deck: 2,
        now: from.grid.beat_at(40_000.0),
        night: 0.8,
        level: 1.0,
        early: true,
        entered: 0,
        urban,
    }
}

/// How many mixes of `o` Zen's choice was armed for.
fn planned(o: &Outcome) -> usize {
    let zens = |(_, l): &&(DateTime<Local>, String)| l.contains("Zen's: ");
    o.log.iter().filter(zens).count()
}

/// **Every way Zen can choose plays cleanly**: the night with the first way
/// taken each time, and with the last, judged as any night is.
#[test]
fn every_way_offered_plays_cleanly() {
    let first = || {
        let o = chosen_night(
            measured_tracks(),
            ranking(),
            |_, _| 1,
            at(20, 0, 0),
            at(3, 20, 0),
        );
        println!("first: {} planned", planned(&o));
        assert!(planned(&o) >= 60);
        assert_clean(&o);
    };
    let last = || {
        let o = chosen_night(
            measured_tracks(),
            ranking(),
            |n, depth| match depth {
                Depth::Quick => 1,
                Depth::Thought => n,
            },
            at(20, 0, 0),
            at(3, 20, 0),
        );
        println!("last: {} planned", planned(&o));
        assert_clean(&o);
    };
    thread::scope(|s| {
        s.spawn(first);
        s.spawn(last);
    });
}

/// **A Zen that names no mix changes nothing**: the night goes on by the mixes
/// the methods chose.
#[test]
fn a_mix_not_named_leaves_the_one_armed() {
    let o = chosen_night(
        measured_tracks(),
        ranking(),
        |_, _| 0,
        at(22, 0, 0),
        at(22, 45, 0),
    );
    let said = |s: &str| o.log.iter().filter(|(_, l)| l.contains(s)).count();
    assert!(said("the mix armed stands") >= 10);
    assert_eq!(planned(&o), 0);
    assert_clean(&o);
}

/// Zen asked live how each of [`PAIRS`] is mixed: what it was shown, what it
/// chose, and how long it took.
#[test]
#[ignore = "asks the live Zen"]
fn zen_plans_the_pairs() {
    let c = common::config();
    let r = ranking();
    let songs = measured_tracks();
    let sheets = Sheets::load(&root().join(&c.kb), &c.state).unwrap();
    println!(
        "{} songs, {} with words, {} sung",
        songs.len(),
        songs
            .iter()
            .filter(|p| !sheets.words.of(&r, p).is_empty())
            .count(),
        songs.iter().filter(|p| r.sung(p).is_some()).count()
    );
    let z = zen("mixing");
    let mut bad = 0;
    for (a, b) in PAIRS {
        let (Some(from), Some(to)) = (named(&songs, a), named(&songs, b)) else {
            println!("== {a} -> {b}: not in the ranking");
            continue;
        };
        let p = pair(from, to, a == "The Way I Love You");
        let all = ways(&p, 48.0);
        if all.is_empty() {
            println!("== {a} -> {b}: no way to lay them together");
            continue;
        }
        let user = sheet(&p, &all, sheets.words.of(&r, from), sheets.words.of(&r, to));
        println!("== {a} -> {b}\n{user}");
        let q = Question::new(&sheets.guide().unwrap(), &user, all.len());
        // The considered answer is held to no form: one with none is let go.
        for depth in [Depth::Quick, Depth::Thought] {
            let t = Instant::now();
            let answer = z.mix(&q, depth, Duration::from_secs(90));
            println!(
                "-- {depth:?} {:.1} s: {answer:?}",
                t.elapsed().as_secs_f32()
            );
            let none = answer.ok().and_then(|a| read(&a, all.len())).is_none();
            bad += usize::from(none && depth == Depth::Quick);
        }
    }
    assert_eq!(bad, 0, "no choice");
}
