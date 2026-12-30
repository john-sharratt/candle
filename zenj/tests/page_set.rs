//! The set worked from ZenJ's page (`docs/zenj.md` §14.1): the next brought
//! in early, another chosen in its place, and the set begun again, at every
//! stage of a song.

mod common;

use std::collections::BTreeMap;

use chrono::{DateTime, Local, TimeDelta};
use common::{at, nye_with, set};
use tokio::sync::oneshot;
use zenj::brain::run::Ask;
use zenj::sim::judge::failure::Failure;
use zenj::sim::night::{Asked, Outcome};

/// What the page asks.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Press {
    Skip,
    Another,
    Again,
}

/// The night from 21:00 to 21:45 with `press` made at `when`.
fn pressed(press: Press, when: DateTime<Local>) -> Outcome {
    let asks = vec![Asked {
        at: when,
        ask: Box::new(move |said| match press {
            Press::Skip => Ask::Skip {
                reply: oneshot::channel().0,
            },
            Press::Another => Ask::Another {
                reply: oneshot::channel().0,
            },
            Press::Again => Ask::Again { reply: said },
        }),
    }];
    let (from, to) = (at(21, 0, 0), at(21, 45, 0));
    nye_with(3, from, to, &[], BTreeMap::new(), asks)
}

/// Nothing went wrong in `o`, `press` made at `when`, but a browser overtaken
/// on its way to a song; a set begun again may play a song again, or its
/// artist, whatever was heard before; and a song skipped is left on the next
/// two bars, be they half way through a phrase.
fn clean(o: &Outcome, press: Press, when: DateTime<Local>) {
    let expected = |f: &str| {
        let again = f.contains("repeat:") || f.contains("same artist:");
        let half = f.contains("off the phrase:") && f.contains(", 8.0 beats from a phrase");
        f.contains("is not ready to load")
            || press == Press::Again && again
            || press == Press::Skip && half
    };
    let heard = |f: &&Failure| !expected(&f.to_string());
    let failed = o.verdict.failures.iter().find(heard);
    assert!(failed.is_none(), "{when}\n{}\n{}", o.verdict, set(o));
}

/// **A song skipped gives way to the one that was next**, mixed in cleanly
/// and sooner than it would have been; **one passed over is not heard**, and
/// another follows as cleanly; **a set begun again plays on**.
#[test]
fn the_set_is_worked_from_the_page() {
    let left = pressed(Press::Again, at(21, 44, 59));
    let on = left
        .played
        .iter()
        .position(|p| p.at > at(21, 9, 0))
        .unwrap();
    let (first, second) = (&left.played[on], &left.played[on + 1]);
    let whole = second.at - first.at;

    let when = first.at + TimeDelta::seconds(60);
    let o = pressed(Press::Skip, when);
    let next = &o.played[on + 1];
    assert_eq!(next.track, second.track, "{}", set(&o));
    assert!(
        next.at < second.at - whole / 4,
        "{} no sooner than {}",
        next.at,
        second.at
    );
    clean(&o, Press::Skip, when);

    for s in [50, 60, whole.num_seconds() - 60] {
        let when = first.at + TimeDelta::seconds(s);
        let o = pressed(Press::Another, when);
        assert_eq!(o.played[on].track, first.track);
        assert!(
            !o.played.iter().any(|p| p.track == second.track),
            "{when}\n{}",
            set(&o)
        );
        assert!(o.played.len() > on + 2, "{when}\n{}", set(&o));
        clean(&o, Press::Another, when);
    }

    for s in [2, 60] {
        let when = first.at + TimeDelta::seconds(s);
        let o = pressed(Press::Again, when);
        assert!(o.played.len() > on + 2, "{when}\n{}", set(&o));
        clean(&o, Press::Again, when);
    }
}
