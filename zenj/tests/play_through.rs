//! A playlist played through on the simulated night (`brain::play_through`):
//! asked for at 22:00 over the track on air, its rows come on air strictly
//! as listed, each mixed in from the one before, and the set ends with the
//! last.

mod common;

use std::collections::BTreeMap;

use chrono::TimeDelta;
use common::{at, nye_with, tracks};
use zenj::brain::run::Ask;
use zenj::music::TrackId;
use zenj::next::Source;
use zenj::sim::night::Asked;

/// The playlist's name in rekordbox's browser.
const NAME: &str = "NYE 2027";

/// **Every row in its listed order, mixed, and then the end**: over the
/// opener, four tracks the night would not have put in this order play one
/// after another, every change a mix; the set says it is played through,
/// and the night chooses nothing after it.
#[test]
fn a_playlist_is_played_through_as_listed() {
    let seed = 5;
    let all = tracks(seed);
    let rows: Vec<TrackId> = [700, 20, 450, 133]
        .iter()
        .map(|&i| all[i].id.clone())
        .collect();
    let length: u64 = [700, 20, 450, 133]
        .iter()
        .map(|&i| all[i].duration_ms)
        .sum();
    let start = at(22, 0, 0);
    // The opener, then every row, with room to spare.
    let stop = start + TimeDelta::milliseconds(length as i64) + TimeDelta::minutes(12);
    let asks = vec![Asked {
        at: start,
        ask: Box::new(|reply| Ask::Playlist {
            source: Source::Spotify,
            playlist: NAME.into(),
            from: 0,
            reply,
        }),
    }];
    let o = nye_with(
        seed,
        start,
        stop,
        &[],
        BTreeMap::from([(NAME.to_string(), rows.clone())]),
        asks,
    );
    let log: String = o
        .log
        .iter()
        .map(|(t, l)| format!("{} {l}\n", t.format("%H:%M:%S")))
        .collect();
    let aired: Vec<TrackId> = o.played.iter().skip(1).map(|p| p.track.clone()).collect();
    assert_eq!(aired, rows, "set:\n{}\nlog:\n{log}", common::set(&o));
    assert!(
        log.contains("answered: Spotify/NYE 2027 played through as listed, from #0 of 4"),
        "{log}"
    );
    assert!(!log.contains("Fault:"), "{log}");
    let mixes = o
        .log
        .iter()
        .filter(|(_, l)| l.starts_with("Transition:") && l.contains(" from beat "))
        .count();
    assert_eq!(mixes, rows.len(), "every row mixed in:\n{log}");
    let (end, _) = o
        .log
        .iter()
        .find(|(_, l)| l.contains("the playlist is played through"))
        .unwrap_or_else(|| panic!("never played through:\n{log}"));
    assert!(
        !o.log
            .iter()
            .any(|(t, l)| t >= end && (l.starts_with("Next:") || l.starts_with("Transition:"))),
        "the decks stay quiet after the set:\n{log}"
    );
}
