//! A person plays the decks themselves during a night (`docs/zenj.md` §6.3):
//! their own songs, their own silences, their own mistakes. ZenJ leaves them
//! alone while they are at it — no button pressed, no knob moved but the walk
//! back of what it had moved itself — and mixes on from what they left when
//! they walk away.

mod common;

use chrono::{DateTime, Local, TimeDelta};
use common::{at, nye_visited, set, tracks};
use zenj::control::{Band, Button, Control, Knob};
use zenj::midi::Reading;
use zenj::music::{Profile, TrackId};
use zenj::sim::judge::failure::Rule;
use zenj::sim::mishap::Mishap;
use zenj::sim::night::{Outcome, Touched};

/// The walk back's four beats at the slowest tempo of the party.
const EASED_S: i64 = 4;

/// Deck 1's song on air alone from 21:08:59, its next loaded on deck 2 and
/// blended in from 21:11:19, 41 s on, to 21:12:06.
fn mid_song(s: i64) -> DateTime<Local> {
    at(21, 10, 38) + TimeDelta::seconds(s)
}

type Theirs = (Vec<Touched>, Vec<(DateTime<Local>, Mishap)>);

/// What a person does, one thing after another.
#[derive(Default)]
struct Person(Theirs);

impl Person {
    fn press(mut self, t: DateTime<Local>, b: Button) -> Person {
        for (at, reading) in [
            (t, Reading::Pressed),
            (t + TimeDelta::milliseconds(120), Reading::Released),
        ] {
            let control = Control::Button(b);
            self.0 .0.push(Touched {
                at,
                control,
                reading,
            });
        }
        self
    }

    /// `k` turned to `to`: as the FLX4 sends it, reading after reading.
    fn knob(mut self, t: DateTime<Local>, k: Knob, to: f32) -> Person {
        let by = if to < 0.5 { 0.05 } else { -0.05 };
        for (ms, to) in [(-40, to + by), (0, to)] {
            self.0 .0.push(Touched {
                at: t + TimeDelta::milliseconds(ms),
                control: Control::Knob(k),
                reading: Reading::At(to),
            });
        }
        self
    }

    /// `song` dragged onto `deck` on the screen.
    fn drags(mut self, t: DateTime<Local>, deck: u8, song: Profile) -> Person {
        self.0 .1.push((t, Mishap::Dragged(deck, Box::new(song))));
        self
    }

    fn befalls(mut self, t: DateTime<Local>, what: Mishap) -> Person {
        self.0 .1.push((t, what));
        self
    }

    /// Deck `from` blended out and `to` in, over eight seconds from `t`.
    fn blends(self, t: DateTime<Local>, from: u8, to: u8) -> Person {
        (0..=8).fold(self, |p, s| {
            let (when, x) = (t + TimeDelta::seconds(s), s as f32 / 8.0);
            p.knob(when, Knob::Fader(to), x)
                .knob(when, Knob::Fader(from), 1.0 - x)
        })
    }

    /// The party from 21:00 to 21:45 with them at it.
    fn visits(self) -> Outcome {
        let (touches, mishaps) = self.0;
        nye_visited(3, at(21, 0, 0), at(21, 45, 0), touches, &mishaps)
    }
}

/// A song ZenJ's library does not hold.
fn own(name: &str) -> Profile {
    let mut p = tracks(77)
        .into_iter()
        .find(|p| p.tags.is_empty() && (122.0..126.0).contains(&p.grid.bpm))
        .unwrap();
    p.id = TrackId(name.into());
    p.title = name.into();
    p
}

fn log(o: &Outcome, from: DateTime<Local>, to: DateTime<Local>) -> String {
    o.log
        .iter()
        .filter(|(t, _)| (from..to).contains(t))
        .map(|(t, l)| format!("{} {l}\n", t.format("%H:%M:%S%.3f")))
        .collect()
}

/// Each time a person had the decks: from when, until when.
fn loans(o: &Outcome) -> Vec<(DateTime<Local>, DateTime<Local>)> {
    let mut loans = Vec::new();
    let mut since = None;
    for (t, line) in &o.log {
        if line.contains("the decks are a person's") {
            since = Some(*t);
        } else if ["nobody is at the decks", "nobody mixes it", "not a hand"]
            .iter()
            .any(|x| line.contains(x))
        {
            loans.extend(since.take().map(|s| (s, *t)));
        }
    }
    assert_eq!(since, None, "never given back\n{}", set(o));
    loans
}

/// That ZenJ left the person alone: while they had the decks it pressed
/// nothing, and moved what it had moved itself back and nothing after.
fn undisturbed(o: &Outcome) {
    for (from, to) in loans(o) {
        // The log is written every half second: a touch, and the decks'
        // coming back, are each up to that much before their lines.
        let half = TimeDelta::milliseconds(500);
        let (from, to) = (from - half, to - half);
        for (t, c) in o.moved.iter().filter(|(t, _)| *t > from && *t < to) {
            let eased = *t < from + TimeDelta::seconds(EASED_S);
            let ours = matches!(c, Control::Knob(_)) && eased;
            let first = *t < from + TimeDelta::milliseconds(500);
            assert!(
                ours || first,
                "{c} moved at {t} under their hands\n{}",
                log(o, from, to)
            );
        }
    }
}

/// That the night went on after the last loan: ZenJ mixing on, and no wreck,
/// silence or thin sound of its making. When it had the decks back.
fn went_on(o: &Outcome) -> DateTime<Local> {
    undisturbed(o);
    let (from, back) = *loans(o).last().expect("nobody had the decks");
    let settled = back + TimeDelta::seconds(30);
    let said = || {
        log(
            o,
            from - TimeDelta::minutes(1),
            back + TimeDelta::minutes(8),
        )
    };
    // A song played twice is theirs to play twice.
    let ours = |r: Rule| r != Rule::Repeat;
    let after = o.verdict.failures.iter().filter(|f| f.at >= back);
    for f in after.filter(|f| ours(f.rule)) {
        let broken = [Rule::Silence, Rule::Trainwreck, Rule::LeftThin].contains(&f.rule);
        assert!(
            !broken && f.at < settled,
            "{}\n{}\n{}",
            o.verdict,
            set(o),
            said()
        );
    }
    let after = o.played.iter().filter(|p| p.at > back).count();
    assert!(after >= 5, "{after} since {back}\n{}\n{}", set(o), said());
    back
}

/// How long the song `id` was on air, from its start, and what followed it.
fn aired(o: &Outcome, id: &str) -> (TimeDelta, TrackId) {
    let i = o.played.iter().position(|p| p.track.0 == id);
    let i = i.unwrap_or_else(|| panic!("{id} never played\n{}", set(o)));
    let next = o.played.get(i + 1).expect("nothing followed it");
    (next.at - o.played[i].at, next.track.clone())
}

/// Someone walks up mid-song, puts on a song of their own, blends it in and
/// leaves.
fn own_song(song: Profile, unnamed: bool) -> Outcome {
    let s = mid_song;
    let p = Person::default().press(s(0), Button::Jog(2));
    let p = match unnamed {
        true => p.befalls(s(5), Mishap::Unnamed(2, Box::new(song))),
        false => p.drags(s(5), 2, song),
    };
    p.knob(s(6), Knob::Fader(2), 0.0)
        .press(s(8), Button::Play(2))
        .blends(s(10), 1, 2)
        .press(s(20), Button::Play(1))
        .visits()
}

/// **A song a person puts on is theirs**: it plays on when they leave, and
/// ZenJ mixes out of it as out of its own.
#[test]
fn their_song_plays_on_and_is_mixed_out_of() {
    let song = tracks(3)
        .into_iter()
        .find(|p| p.tags.is_empty() && (122.0..126.0).contains(&p.grid.bpm))
        .unwrap();
    let id = song.id.0.clone();
    let o = own_song(song, false);
    went_on(&o);
    let (long, _) = aired(&o, &id);
    assert!(long.num_seconds() >= 110, "{long}\n{}", set(&o));
}

/// **So is one ZenJ has never heard of**, which rekordbox names.
#[test]
fn a_song_of_their_own_is_mixed_out_of() {
    let o = own_song(own("their own"), false);
    went_on(&o);
    let (long, _) = aired(&o, "their own");
    assert!(long.num_seconds() >= 110, "{long}\n{}", set(&o));
}

/// **One that nothing names plays out to its end**, and the night is started
/// again as it does.
#[test]
fn a_song_nobody_knows_is_played_out() {
    let song = own("a mystery");
    let whole = TimeDelta::milliseconds(song.duration_ms as i64);
    let o = own_song(song, true);
    undisturbed(&o);
    let (long, _) = aired(&o, "a mystery");
    let short = (whole - long).num_seconds();
    assert!((-3..=3).contains(&short), "{short} s\n{}", set(&o));
    let silence = o.verdict.failures.iter().find(|f| f.rule == Rule::Silence);
    assert_eq!(silence, None, "{}", o.verdict);
    let back = loans(&o)[0].1;
    let after = o.played.iter().filter(|p| p.at > back).count();
    assert!(after >= 5, "{}", set(&o));
}

/// **A song they cued and left is the next**, in place of the one ZenJ had
/// there, and none is loaded over it: ZenJ's own, one it does not know, and
/// one that has played tonight already.
#[test]
fn what_they_cued_is_next() {
    let ours = tracks(3);
    let again = ours.iter().find(|p| p.id.0 == "sim0294").unwrap().clone();
    let fresh = ours.iter().find(|p| p.id.0 == "sim0682").unwrap().clone();
    for song in [fresh, own("their own"), again] {
        let id = song.id.clone();
        let o = Person::default()
            .press(mid_song(0), Button::Jog(2))
            .drags(mid_song(4), 2, song)
            .visits();
        went_on(&o);
        assert_eq!(aired(&o, "sim0596").1, id, "{}", set(&o));
    }
}

/// **A blend taken over is theirs to finish**: ZenJ goes on from the song
/// they finished it on.
#[test]
fn a_blend_taken_over_is_finished_by_hand() {
    let o = Person::default()
        .press(at(21, 11, 39), Button::Jog(2))
        .blends(at(21, 11, 40), 1, 2)
        .press(at(21, 11, 49), Button::Play(1))
        .visits();
    went_on(&o);
    assert!(aired(&o, "sim0114").0.num_seconds() >= 110, "{}", set(&o));
}

/// **And a blend turned back is, too**: the old song plays on, and the one
/// they faded out again and stopped waits its turn.
#[test]
fn a_blend_turned_back_leaves_the_old_song() {
    let o = Person::default()
        .press(at(21, 11, 38), Button::Jog(1))
        .knob(at(21, 11, 39), Knob::Fader(2), 0.5)
        .blends(at(21, 11, 40), 2, 1)
        .press(at(21, 11, 49), Button::Play(2))
        .visits();
    went_on(&o);
}

/// **Music they stop is stopped until they press play**, whenever they stop
/// it, and however long; ZenJ mixes on from it as they do.
#[test]
fn music_stopped_waits_for_play() {
    for s in (-50..40).step_by(5) {
        for long in [3, 200] {
            let o = Person::default()
                .press(mid_song(s), Button::Play(1))
                .press(mid_song(s + long), Button::Play(1))
                .visits();
            let back = went_on(&o);
            assert_eq!(loans(&o).len(), 1, "{s} s");
            let held = (back - mid_song(s + long)).num_seconds();
            assert!((0..=2).contains(&held), "{held} s of {s}");
            let (long_on, _) = aired(&o, "sim0596");
            assert!(long_on.num_seconds() >= 110 + long, "{}", set(&o));
        }
    }
}

/// **Both decks stopped in a blend, and one started again**: either, and the
/// night goes on from it.
#[test]
fn a_blend_stopped_goes_on_from_the_deck_started() {
    for s in [45, 55, 65, 75] {
        for deck in [1, 2] {
            let o = Person::default()
                .press(mid_song(s), Button::Play(1))
                .press(mid_song(s + 1), Button::Play(2))
                .press(mid_song(s + 60), Button::Play(deck))
                .visits();
            let back = went_on(&o);
            let held = (back - mid_song(s + 60)).num_seconds();
            assert!((0..=2).contains(&held), "{held} s of {s}, deck {deck}");
        }
    }
}

/// **Music stopped and never started again stays stopped.**
#[test]
fn a_pause_is_never_ended() {
    let (touches, mishaps) = Person::default().press(mid_song(0), Button::Play(1)).0;
    let o = nye_visited(3, at(21, 0, 0), at(21, 45, 0), touches, &mishaps);
    let since = mid_song(1);
    let moved: Vec<_> = o.moved.iter().filter(|(t, _)| *t > since).collect();
    assert!(moved.is_empty(), "{moved:?}");
    assert!(!o.played.iter().any(|p| p.at > since), "{}", set(&o));
}

/// **A deck of theirs started over the one on air is a blend begun**: ZenJ
/// lets them make it.
#[test]
fn a_second_deck_started_is_theirs_to_mix() {
    let o = Person::default()
        .press(mid_song(20), Button::Play(2))
        .visits();
    let back = went_on(&o);
    let held = (back - mid_song(20)).num_seconds();
    // A minute, less what the song on air is short of to be followed in.
    assert!((58..=61).contains(&held), "{held} s");
}

/// **Music stopped by nobody at the decks**, by rekordbox itself or on its
/// screen, is on again as soon as it is seen to have.
#[test]
fn music_stopped_under_zenj_is_put_on_again() {
    for s in (-90..150).step_by(15) {
        let o = Person::default()
            .befalls(mid_song(s), Mishap::Stop)
            .visits();
        assert_eq!(loans(&o), [], "{s} s");
        let quiet: Vec<_> = o
            .verdict
            .failures
            .iter()
            .filter(|f| f.at > mid_song(s + 15))
            .collect();
        assert!(quiet.is_empty(), "{s} s\n{}\n{}", o.verdict, set(&o));
        let after = o.played.iter().filter(|p| p.at > mid_song(s)).count();
        let said = || log(&o, mid_song(s - 5), mid_song(s + 480));
        assert!(after >= 5, "{s} s\n{}\n{}", set(&o), said());
    }
}

/// **A volume turned leaves ZenJ mixing**, whenever it is: a fader or a trim,
/// either deck's, in a blend and out of one, brought back by nobody.
#[test]
fn a_volume_turned_leaves_zenj_mixing() {
    let turned = [
        (Knob::Fader(1), 0.7),
        (Knob::Fader(2), 0.7),
        (Knob::Trim(1), 0.4),
        (Knob::Fader(1), 0.0),
    ];
    for (k, to) in turned {
        for s in (-60..90).step_by(15) {
            let o = Person::default().knob(mid_song(s), k, to).visits();
            assert_eq!(loans(&o), [], "{k:?} {s} s");
            let settled = mid_song(s + 10);
            let late: Vec<_> = o
                .verdict
                .failures
                .iter()
                .filter(|f| f.at > settled || f.rule == Rule::Trainwreck)
                .collect();
            assert!(late.is_empty(), "{k:?} {s} s\n{}\n{}", o.verdict, set(&o));
            let after = o.played.iter().filter(|p| p.at > mid_song(s)).count();
            assert!(after >= 5, "{k:?} {s} s\n{}", set(&o));
        }
    }
}

/// **Somebody who keeps coming back is let in each time**: mid-song, as the
/// next is made ready, as it is loaded, and in a blend.
#[test]
fn they_come_back_again_and_again() {
    let visits = [
        (21, 10, 5),
        (21, 11, 50),
        (21, 15, 6),
        (21, 17, 15),
        (21, 20, 1),
    ];
    let o = visits
        .into_iter()
        .fold(Person::default(), |p, (h, m, s)| {
            p.press(at(h, m, s), Button::Jog(1))
        })
        .visits();
    went_on(&o);
    assert!(loans(&o).len() >= 4, "{:?}", loans(&o));
}

/// **The tempo they left is the tempo**: off sync and up a few percent, and
/// the next is brought to it.
#[test]
fn a_tempo_left_changed_is_mixed_from() {
    for to in [0.2, 0.8] {
        let o = Person::default()
            .press(mid_song(0), Button::Sync(1))
            .knob(mid_song(1), Knob::Tempo(1), to)
            .visits();
        went_on(&o);
    }
}

/// **A loop left running is left**, not played round all night.
#[test]
fn a_loop_left_on_is_left() {
    let o = Person::default()
        .press(mid_song(0), Button::AutoLoop(1))
        .visits();
    went_on(&o);
    let (long, _) = aired(&o, "sim0596");
    assert!(long.num_seconds() < 300, "{long}\n{}", set(&o));
}

/// **A sound left odd is put right**: the bass out, the filter closed half
/// way, the crossfader across.
#[test]
fn an_odd_sound_is_put_right() {
    let o = Person::default()
        .knob(mid_song(0), Knob::Eq(1, Band::Low), 0.0)
        .knob(mid_song(1), Knob::Filter(1), 0.25)
        .knob(mid_song(2), Knob::Crossfader, 0.6)
        .visits();
    went_on(&o);
}

/// **A song they were listening to in the headphones**, playing with its
/// fader down as they left, does not hold up the night.
#[test]
fn a_song_left_playing_unheard_holds_nothing_up() {
    let o = Person::default()
        .drags(mid_song(3), 2, own("their own"))
        .press(mid_song(0), Button::Jog(2))
        .knob(mid_song(1), Knob::Fader(2), 0.0)
        .press(mid_song(5), Button::Play(2))
        .visits();
    went_on(&o);
}

/// **Their song about to end is followed**: put on late in it, and left.
#[test]
fn their_song_near_its_end_is_followed() {
    let song = own("their own");
    let bars = (song.duration_ms as f64 - 75_000.0) / song.grid.ms_per_beat() / 32.0;
    let jumps = 0..bars as i64;
    let p = Person::default()
        .press(mid_song(0), Button::Jog(2))
        .drags(mid_song(1), 2, song)
        .knob(mid_song(2), Knob::Fader(2), 0.0);
    let o = jumps
        .fold(p, |p, i| {
            let t = mid_song(3) + TimeDelta::milliseconds(200 * i);
            p.press(t, Button::JumpForward(2, 32))
        })
        .press(mid_song(14), Button::Play(2))
        .blends(mid_song(15), 1, 2)
        .press(mid_song(24), Button::Play(1))
        .visits();
    went_on(&o);
}

/// **rekordbox going while they have the decks** leaves nobody's silence:
/// ZenJ opens the night again when it is back, having the decks at once where
/// the touch was rekordbox's own going, and a cooldown after a hand's.
#[test]
fn rekordbox_going_under_their_hands_is_recovered() {
    for (gone, has) in [(10, 10), (40, 60)] {
        let o = Person::default()
            .press(mid_song(0), Button::Jog(1))
            .befalls(mid_song(gone), Mishap::Gone(20))
            .visits();
        undisturbed(&o);
        let back = loans(&o)[0].1;
        let late = (back - mid_song(has)).num_seconds();
        assert!((0..=1).contains(&late), "{late} s");
        let runs = back.max(mid_song(gone + 20));
        let on = o.played.iter().find(|p| p.at > back);
        let on = on.unwrap_or_else(|| panic!("nothing since {back}\n{}", set(&o)));
        let took = (on.at - runs).num_seconds();
        assert!(took <= 30, "{took} s\n{}", log(&o, mid_song(0), on.at));
        let after = o.played.iter().filter(|p| p.at > back).count();
        assert!(after >= 5, "{}", set(&o));
    }
}

/// **Whenever they walk up**, every five seconds of a whole song and both its
/// blends: as the next is chosen, made ready, loaded, armed and mixed.
#[test]
fn whenever_they_walk_up_the_night_goes_on() {
    for s in (-90..150).step_by(5) {
        let o = Person::default()
            .press(mid_song(s), Button::Jog(1))
            .visits();
        went_on(&o);
        let fault = o.log.iter().find(|(_, l)| l.contains("not ready to load"));
        assert_eq!(fault, None, "{s} s");
    }
}

/// **Whenever they cue a song of their own**, it is the next, though ZenJ was
/// loading that deck itself.
#[test]
fn whenever_they_cue_a_song_it_is_next() {
    // From when deck 2 has stopped until its next is to be blended in.
    for s in (-50..40).step_by(5) {
        let o = Person::default()
            .press(mid_song(s), Button::Jog(2))
            .drags(mid_song(s + 3), 2, own("their own"))
            .visits();
        went_on(&o);
        let next = aired(&o, "sim0596").1;
        assert_eq!(next.0, "their own", "{s} s\n{}", set(&o));
    }
}
