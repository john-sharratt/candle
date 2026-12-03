//! A night of ZenJ's, simulated end to end (`docs/zenj_simulation.md`): the
//! brain choosing live from the clock, the decks and the library, the load
//! scenario, the conductor loading and mixing, against a rekordbox made of
//! code, in virtual time — and the set judged from the master, phase by
//! phase, every failure listed with its time.

mod common;

use common::{assert_clean, at, nye, set};

/// **An hour of the party plays clean**: chosen, stocked, loaded, mixed.
#[test]
fn an_hour_of_the_party() {
    let o = nye(1, at(21, 0, 0), at(22, 0, 0), &[]);
    assert!(o.played.len() >= 8, "too few tracks:\n{}", set(&o));
    assert_clean(&o);
}

/// **The afternoon is R&B in the background**: from 14:00 every track R&B,
/// none over the background level, then the doors' handover to the party.
#[test]
fn the_afternoon_into_the_doors() {
    let o = nye(3, at(19, 0, 0), at(20, 40, 0), &[]);
    assert!(o.played.len() >= 12, "too few tracks:\n{}", set(&o));
    assert_clean(&o);
}

/// **New Year's Eve from the afternoon to the end**: R&B in the background
/// from 14:00, the party from the doors through midnight's drop, the
/// wind-down, the set's end at 03:00 and its last track ringing out — clean
/// throughout.
#[test]
fn new_years_eve_to_three() {
    let o = nye(2, at(14, 0, 0), at(3, 20, 0), &[]);
    assert!(o.played.len() >= 13 * 8, "too few tracks:\n{}", set(&o));
    assert_clean(&o);
}
