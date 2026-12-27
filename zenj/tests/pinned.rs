//! A next named by a person (`zenj_queue`), whenever they name it: while the
//! brain is still choosing, once its choice is loaded and its mix armed, and
//! part way through that mix.

mod common;

use std::collections::BTreeMap;

use chrono::{DateTime, Local, TimeDelta};
use common::{at, nye_with, set, tracks};
use zenj::brain::run::Ask;
use zenj::sim::judge::failure::Failure;
use zenj::sim::night::{Asked, Outcome};

/// The night from 21:00 with `id` named as the next at `when`.
fn pinned(id: &str, when: DateTime<Local>) -> Outcome {
    let query = id.to_string();
    let asks = vec![Asked {
        at: when,
        ask: Box::new(move |reply| Ask::Pin { query, reply }),
    }];
    let (from, to) = (at(21, 0, 0), at(21, 45, 0));
    nye_with(3, from, to, &[], BTreeMap::new(), asks)
}

/// **The song named follows the one on air**, mixed in cleanly: in place of
/// what the brain was choosing, or had chosen, loaded and armed; and named
/// during a mix it follows the song coming in.
#[test]
fn a_song_named_is_next_whenever_it_is_named() {
    let lib = tracks(3);
    let song = lib.iter().find(|p| p.id.0 == "sim0682").unwrap();
    let id = &song.id;
    let unasked = pinned("nobody's song", at(21, 9, 0));
    let on = unasked
        .played
        .iter()
        .position(|p| p.at > at(21, 9, 0))
        .unwrap();
    let (first, second) = (&unasked.played[on], &unasked.played[on + 1]);
    let s = TimeDelta::seconds;
    let told = [
        (first.at + s(60), first),
        (second.at - s(50), first),
        (second.at + s(3), second),
    ];
    // While Zen is choosing, asked as a song comes on air, and as its choice
    // is loaded.
    let choosing = (0..45).map(|n| (first.at + s(n), first));
    for (when, after) in told.into_iter().chain(choosing) {
        let o = pinned(&id.0, when);
        let i = o
            .played
            .iter()
            .position(|p| p.track == after.track)
            .unwrap_or_else(|| panic!("{when}\n{}", set(&o)));
        assert_eq!(&o.played[i + 1].track, id, "{when}\n{}", set(&o));
        // The browser may have been on its way to the song it replaced.
        let overtaken = "is not ready to load";
        let heard = |f: &&Failure| !f.to_string().contains(overtaken);
        let failed = o.verdict.failures.iter().find(heard);
        assert!(failed.is_none(), "{when}\n{}\n{}", o.verdict, set(&o));
    }
}
