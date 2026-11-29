//! Which submits are projected ahead of their handlers.

use super::{head_run, projects_ahead, Ahead};

/// **The run is the background submits the drain starts with**: it ends at
/// the first request that is not one — a submit a person waits on, or any
/// other request — and nothing after that is projected ahead.
#[test]
fn the_run_is_the_background_submits_at_the_head() {
    let drain = [true, true, false, true];
    assert_eq!(head_run(drain.len(), |i| drain[i]), 2);
    assert_eq!(head_run(3, |_| true), 3);
    assert_eq!(head_run(3, |i| i > 0), 0, "a High submit first: none");
    assert_eq!(head_run(0, |_| true), 0);
}

const PLAIN: Ahead = Ahead {
    named: 1,
    in_flight: false,
    skips: false,
    framed: false,
};

/// **A submit its handler projects, on a parent nothing else in the drain
/// names, is projected ahead.**
#[test]
fn a_plain_submit_is_projected_ahead() {
    assert!(projects_ahead(PLAIN));
}

/// **Anything handled before it that could move its parent keeps it
/// inline**: another request naming the parent, a turn in flight on it; and
/// a submit the handler does not project is never projected ahead.
#[test]
fn a_submit_another_request_could_move_is_projected_inline() {
    for (why, a) in [
        ("named twice", Ahead { named: 2, ..PLAIN }),
        (
            "a turn in flight",
            Ahead {
                in_flight: true,
                ..PLAIN
            },
        ),
        (
            "projection skipped",
            Ahead {
                skips: true,
                ..PLAIN
            },
        ),
        (
            "framed",
            Ahead {
                framed: true,
                ..PLAIN
            },
        ),
    ] {
        assert!(!projects_ahead(a), "{why}");
    }
}
