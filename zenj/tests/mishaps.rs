//! What goes wrong on a night (`docs/zenj_simulation.md` §6), made to
//! happen to the simulated rekordbox at 21:10 of a party running from 21:00:
//! the ones ZenJ must ride out leave the night clean; the ones that wreck
//! the set are caught by the judge, at their time.

mod common;

use chrono::{DateTime, Local, TimeDelta};
use common::{at, nye};
use zenj::music::TrackId;
use zenj::sim::judge::failure::{Rule, Verdict};
use zenj::sim::library::library;
use zenj::sim::mishap::Mishap;
use zenj::sim::night::Outcome;

fn befalls() -> DateTime<Local> {
    at(21, 10, 0)
}

/// Forty minutes of the party with `what` at 21:10.
fn with(what: Mishap) -> Outcome {
    nye(3, at(21, 0, 0), at(21, 40, 0), &[(befalls(), what)])
}

/// The verdict broke `rule`, at or after the mishap.
fn caught(v: &Verdict, rule: Rule) {
    assert!(
        v.of(rule).iter().any(|f| f.at >= befalls()),
        "{rule} not caught:\n{v}"
    );
}

// The ones ZenJ rides out.

/// **A load lost on its way**: the loader sees nothing land and presses
/// again.
#[test]
fn a_lost_load_is_pressed_again() {
    let o = nye(
        3,
        at(21, 0, 0),
        at(21, 40, 0),
        &[
            (at(21, 0, 0), Mishap::LostLoad),
            (befalls(), Mishap::LostLoad),
        ],
    );
    o.verdict.assert_clean();
}

/// **A dialog over the browser**: the load scenario closes it.
#[test]
fn a_dialog_is_closed() {
    with(Mishap::Dialog).verdict.assert_clean();
}

/// **The service loses *NYE Next***: the track is stocked again.
#[test]
fn a_lost_playlist_is_stocked_again() {
    with(Mishap::LostPlaylist).verdict.assert_clean();
}

/// `what` ridden out by giving a next up: the music never stops — the only
/// failures are the faults ZenJ said while it recovered, one of them ending
/// `gave_up`.
fn recovered(what: Mishap, gave_up: &str) {
    let o = with(what);
    let v = &o.verdict;
    let log: Vec<String> = o
        .log
        .iter()
        .filter(|(at, _)| *at >= befalls())
        .map(|(at, line)| format!("  {} {line}", at.format("%H:%M:%S%.3f")))
        .collect();
    let other: Vec<_> = v
        .failures
        .iter()
        .filter(|f| f.rule != Rule::Fault)
        .collect();
    assert!(
        other.is_empty(),
        "only faults said:\n{v}\nZenJ's log:\n{}",
        log.join("\n")
    );
    assert!(
        v.of(Rule::Fault).iter().any(|f| f.what.ends_with(gave_up)),
        "given up:\n{v}"
    );
    assert_eq!(o.fault, None, "it does not stand once a next has loaded");
}

/// **A next that will not load**: given up at its failed load for another.
#[test]
fn a_next_that_will_not_load_is_given_up() {
    recovered(Mishap::Unloadable, "would not load: another instead");
}

/// **A next the service never lists**: it never reaches the browser, so the
/// watchdog finds it late and it is given up for another, chosen at once.
#[test]
fn a_next_never_listed_is_given_up_when_late() {
    recovered(
        Mishap::Unlisted,
        "is not on its deck in time: another instead",
    );
}

/// **A next the service does not have**: given up as its search says so, long
/// before the watchdog would find it late.
#[test]
fn a_next_the_service_lacks_is_given_up_at_once() {
    recovered(Mishap::Absent, "is not on the service: another instead");
    let log = with(Mishap::Absent).log;
    let late = log
        .iter()
        .find(|(_, line)| line.contains("the next is late"));
    assert_eq!(late, None);
}

/// **Spotify gives no songs for twelve minutes**: a handful of loads asked for,
/// not one after another; the track on air held in a loop when none has come
/// by its end; never silent; and mixed on from once songs are given again.
#[test]
fn spotify_giving_nothing_is_ridden_out() {
    let o = with(Mishap::Withheld(12));
    let said = |what: &str| -> Vec<DateTime<Local>> {
        let held = o.log.iter().filter(|(_, line)| line.contains(what));
        held.map(|(at, _)| *at).collect()
    };
    let asked = said("a load failed: Spotify did not give the track").len();
    assert!((2..=6).contains(&asked), "{asked} loads asked for");
    assert_eq!(said("is held in a loop until one is").len(), 1);
    let again = said("Spotify gives songs again");
    assert_eq!(again.len(), 1);
    assert!(again[0] >= befalls() + TimeDelta::minutes(12));
    let after = o.played.iter().find(|p| p.at > again[0]);
    let after = after.unwrap_or_else(|| panic!("nothing after:\n{}", o.verdict));
    assert!(after.at - again[0] < TimeDelta::minutes(2), "{}", after.at);
    assert!(o.verdict.of(Rule::Silence).is_empty(), "{}", o.verdict);
}

/// **The track on air plays out before the next is mixed in**: the next is
/// started cold, and music is heard again within seconds.
#[test]
fn a_track_played_out_is_followed_cold() {
    // Before the next has reached its deck.
    let befalls = || at(21, 9, 42);
    let o = nye(
        3,
        at(21, 0, 0),
        at(21, 40, 0),
        &[(befalls(), Mishap::ToTheEnd)],
    );
    let cold = o
        .log
        .iter()
        .find(|(_, line)| line.contains("nothing on air: "))
        .unwrap_or_else(|| panic!("not started cold:\n{}", o.verdict));
    let after = (cold.0 - befalls()).num_seconds();
    assert!((1..=30).contains(&after), "started {after} s after");
    let next = o.played.iter().find(|p| p.at > befalls()).unwrap();
    assert!((next.at - cold.0).num_seconds() < 5, "heard at {}", next.at);
    assert_eq!(o.verdict.of(Rule::Silence).len(), 1, "{}", o.verdict);
}

/// The first track heard from `from`, and how many seconds after it.
fn heard_after(o: &Outcome, from: DateTime<Local>) -> i64 {
    let next = o.played.iter().find(|p| p.at >= from);
    let next = next.unwrap_or_else(|| panic!("nothing heard:\n{:#?}\n{}", o.log, o.verdict));
    (next.at - from).num_seconds()
}

/// **Decks nobody has put a track on**: ZenJ opens the night itself, and
/// mixes on from its opener.
#[test]
fn empty_decks_are_opened_on() {
    let start = at(21, 0, 0);
    let o = nye(3, start, at(21, 40, 0), &[(start, Mishap::Gone(0))]);
    let after = heard_after(&o, start);
    assert!((1..=30).contains(&after), "heard {after} s after");
    assert!(o.played.len() >= 6, "{:#?}", o.played);
}

/// The night of seed 3 from 21:00, its decks left as `first` has them.
fn opened_on(first: Vec<Mishap>) -> Outcome {
    let start = at(21, 0, 0);
    let first: Vec<_> = first.into_iter().map(|m| (start, m)).collect();
    nye(3, start, at(21, 40, 0), &first)
}

/// **A track a person left at its start opens the night**, on the deck it is
/// on.
#[test]
fn a_track_left_cued_is_opened_on() {
    let track = library(3, 800, &[])[5].id.clone();
    let o = opened_on(vec![Mishap::Cued(track.clone())]);
    let first = &o.played[0];
    assert_eq!((&first.track, first.deck), (&track, 2), "{:#?}", o.log);
    assert!(o.played.len() >= 6, "{:#?}", o.played);
}

/// **A wrong track that a load put on a deck does not open the night**: it is
/// nobody's cue, and another is chosen.
#[test]
fn a_track_mislaid_is_not_opened_on() {
    let track = library(3, 800, &[])[5].id.clone();
    let o = opened_on(vec![Mishap::Gone(0), Mishap::Mislaid(track.clone())]);
    assert!(o.log.iter().any(|(_, l)| l.contains("a load failed: ")));
    assert_ne!(o.played[0].track, track, "{:#?}", o.log);
    assert!(heard_after(&o, at(21, 0, 0)) <= 60, "{:#?}", o.log);
}

/// **rekordbox goes and is opened again**, before the next is on its deck, with
/// it waiting there, and in a blend: with its decks empty the music is heard
/// again within half a minute, and the night mixes on.
#[test]
fn a_rekordbox_opened_again_is_played_on() {
    for (m, s) in [(10, 4), (11, 0), (12, 0), (13, 0), (14, 0)] {
        let gone = at(21, m, s);
        let back = gone + TimeDelta::seconds(40);
        let o = nye(3, at(21, 0, 0), at(21, 40, 0), &[(gone, Mishap::Gone(40))]);
        let after = heard_after(&o, back);
        assert!((1..=30).contains(&after), "gone {gone}: {after} s after");
        let since = o.played.iter().filter(|p| p.at > back).count();
        assert!(since >= 5, "gone {gone}: {since} tracks since");
        assert_eq!(o.verdict.of(Rule::Silence).len(), 1, "{}", o.verdict);
    }
}

/// **Sync dropped on every deck**: the next blend syncs its decks again.
#[test]
fn sync_dropped_is_taken_again() {
    with(Mishap::SyncOff).verdict.assert_clean();
}

// The ones the judge catches.

/// **The tempo fader on air knocked to +10 %**: a lurch, and a track
/// pitched past itself.
#[test]
fn a_knocked_tempo_is_caught() {
    let v = with(Mishap::KnockTempo(1.0)).verdict;
    caught(&v, Rule::TempoLurch);
    caught(&v, Rule::Pitched);
}

/// **The fader on air pulled down**: silence.
#[test]
fn a_fader_pulled_is_caught() {
    caught(&with(Mishap::FaderDown).verdict, Rule::Silence);
}

/// **The deck on air stopped**: silence.
#[test]
fn a_stop_is_caught() {
    caught(&with(Mishap::Stop).verdict, Rule::Silence);
}

/// **A person starts a track over the set, unsynced and off the beat**: a
/// trainwreck.
#[test]
fn a_track_by_hand_is_caught() {
    let clean = with(Mishap::Automix);
    let unplayed = library(3, 600, &["john".into(), "yen".into()])
        .into_iter()
        .map(|p| p.id)
        .find(|id| clean.played.iter().all(|p| p.track != *id))
        .unwrap();
    caught(&with(Mishap::ByHand(unplayed)).verdict, Rule::Trainwreck);
}

/// **A person plays the night's first track again**: a repeat.
#[test]
fn a_track_again_is_caught() {
    let first: TrackId = with(Mishap::Automix).played[0].track.clone();
    caught(&with(Mishap::ByHand(first)).verdict, Rule::Repeat);
}

/// **Automix pressed**: Automix has the decks.
#[test]
fn automix_is_caught() {
    caught(&with(Mishap::Automix).verdict, Rule::Automix);
}
