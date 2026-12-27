//! A person's hands on the decks during a night (`docs/zenj.md` §6.3): they
//! have them at a touch, ZenJ has them back once they are let alone, and the
//! music never stops for either.

mod common;

use chrono::{DateTime, Local, TimeDelta};
use common::{at, nye_touched, set};
use zenj::control::{Band, Button, Control, Knob};
use zenj::midi::Reading;
use zenj::sim::judge::failure::Rule;
use zenj::sim::night::{Outcome, Touched};

fn touch(at: DateTime<Local>, control: impl Into<Control>, reading: Reading) -> Touched {
    Touched {
        at,
        control: control.into(),
        reading,
    }
}

/// `s` seconds past 21:09:10, half way through the blend from deck 2 to deck 1
/// that lasts from 21:08:51 to 21:09:38.
fn blend(s: i64) -> DateTime<Local> {
    at(21, 9, 10) + TimeDelta::seconds(s)
}

/// A jog touched from then every half minute for `seconds`.
fn at_work(seconds: i64) -> Vec<Touched> {
    (0..=seconds)
        .step_by(30)
        .flat_map(|s| {
            let t = blend(s);
            [
                touch(t, Button::Jog(1), Reading::Pressed),
                touch(t + TimeDelta::seconds(1), Button::Jog(1), Reading::Released),
            ]
        })
        .collect()
}

/// The party from 21:00 to 21:40 with `touches`.
fn party(touches: Vec<Touched>) -> Outcome {
    nye_touched(3, at(21, 0, 0), at(21, 40, 0), touches)
}

/// When ZenJ's log says `what`, first.
fn when(o: &Outcome, what: &str) -> DateTime<Local> {
    let said = o.log.iter().find(|(_, line)| line.contains(what));
    said.unwrap_or_else(|| panic!("never said {what:?}")).0
}

/// When ZenJ had the decks back, and that the night held up: no silence, no
/// wreck, nothing left thin, and ZenJ mixing on after.
fn went_on(o: &Outcome) -> DateTime<Local> {
    let back = when(o, "nobody is at the decks");
    let log: Vec<String> = o
        .log
        .iter()
        .filter(|(t, _)| (at(21, 9, 0)..at(21, 18, 0)).contains(t))
        .map(|(t, l)| format!("{} {l}", t.format("%H:%M:%S%.3f")))
        .collect();
    // From when it settled the mixer, it answers for the whole of the sound.
    let settled = back + TimeDelta::seconds(30);
    for f in &o.verdict.failures {
        let broken = [Rule::Silence, Rule::Trainwreck, Rule::LeftThin].contains(&f.rule);
        assert!(
            !broken && f.at < settled,
            "{}\n{}\n{}",
            o.verdict,
            set(o),
            log.join("\n")
        );
    }
    let after = o.played.iter().filter(|p| p.at > back).count();
    assert!(after >= 8, "{after} tracks since {back}\n{}", set(o));
    back
}

/// **A knob turned borrows the decks for a minute**, part way through a blend
/// here, which ZenJ finishes when it is back.
#[test]
fn a_knob_turned_borrows_the_decks() {
    let bass = Knob::Eq(1, Band::Low);
    let o = party(vec![
        touch(at(21, 5, 0), bass, Reading::At(0.5)),
        touch(blend(0), bass, Reading::At(0.45)),
    ]);
    assert_eq!(when(&o, "the decks are a person's"), blend(0));
    let held = (went_on(&o) - blend(0)).num_seconds();
    assert!((60..=61).contains(&held), "{held} s");
}

/// **Hands that keep working keep the decks**, and ZenJ is back within a
/// minute of the last.
#[test]
fn hands_at_work_keep_the_decks() {
    let back = went_on(&party(at_work(180)));
    assert!(back > blend(180) && back <= blend(241), "{back}");
}

/// **A track that ends with the decks let alone is followed**, before the
/// minute is up.
#[test]
fn a_track_near_its_end_is_followed() {
    // The last touch at 21:11:30, the incoming deck faded back out by hand: the
    // old track plays on alone, to its end at 21:13:12.
    let mut touches = at_work(120);
    touches.push(touch(blend(5), Knob::Fader(1), Reading::At(0.6)));
    touches.push(touch(blend(6), Knob::Fader(1), Reading::At(0.0)));
    let back = went_on(&party(touches));
    assert!(
        back > at(21, 11, 48) && back < at(21, 11, 50),
        "a minute from its end: {back}"
    );
}

/// **A deck faded out by hand and left running is not the one on air**: ZenJ
/// takes over from the one the room hears.
#[test]
fn a_deck_left_running_is_not_mixed_from() {
    let mut touches = at_work(0);
    let faded = |s, to| touch(blend(s), Knob::Fader(2), Reading::At(to));
    touches.extend([faded(5, 0.6), faded(6, 0.3), faded(7, 0.0)]);
    let back = went_on(&party(touches));
    assert!(back > blend(60) && back <= blend(69), "{back}");
}
