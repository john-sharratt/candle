//! What goes wrong on a night (`docs/zenj_simulation.md` §6), made to
//! happen to the simulated rekordbox at 21:10 of a party running from 21:00:
//! the ones ZenJ must ride out leave the night clean; the ones that wreck
//! the set are caught by the judge, at their time.

mod common;

use chrono::{DateTime, Local};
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
