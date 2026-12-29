//! The night's songs chosen from the clock, without the decks
//! (`docs/zenj.md` §5.1, §5.2): the shipped config, the ranking and its songs
//! as they measure, the shortlist's best taken each time and played for as
//! long as it would be. What plays when, whenever the music begins; how the
//! decks mix it is the other nights'.

mod common;

use chrono::{DateTime, Duration, Local};
use common::{at, config, measured_tracks, ranking};
use zenj::ascent::spice::Colour;
use zenj::ascent::{Ranked, Ranking};
use zenj::brain::budget::Budget;
use zenj::brain::curve::Curve;
use zenj::brain::night::Night;
use zenj::deck::lamps::Lamps;
use zenj::deck::{Deck, Snapshot};
use zenj::library::Library;
use zenj::music::TrackId;

/// A song played, when, and for how many minutes.
struct Played {
    at: DateTime<Local>,
    song: Ranked,
    minutes: f64,
}

fn night() -> Night {
    let c = config();
    let shares = c.people.iter().map(|p| (p.name.clone(), p.share)).collect();
    let mut lib = measured_tracks();
    for p in &mut lib {
        p.anlz = Some(p.id.as_str().to_string());
    }
    let mut n = Night::new(
        Library::new(lib),
        Curve::of(c.night, &c.curve).unwrap(),
        Budget::new(shares, c.request_share),
        c.midnight().unwrap(),
        c.end().unwrap(),
        c.ambience().unwrap(),
    );
    n.walk(Some(ranking()));
    n
}

fn on(n: &Night, track: &TrackId) -> Snapshot {
    Snapshot {
        decks: vec![Deck {
            number: 1,
            loaded: true,
            song: None,
            track: Some(track.clone()),
            bpm: n.library.get(track).unwrap().grid.bpm,
            position_ms: 0.0,
            beat: Some(0.0),
            playing: true,
            looping: None,
            lamps: Lamps::default(),
        }],
        master: Some(1),
        blind: None,
    }
}

/// `n` played on from `from` until `until`: each song the best of its
/// shortlist, the first after nothing.
fn play(n: &mut Night, r: &Ranking, from: DateTime<Local>, until: DateTime<Local>) -> Vec<Played> {
    let mut out = Vec::new();
    let (mut now, mut ends) = (from, from);
    while now < until {
        n.choose_midnight(now);
        let list = n.shortlist(now, ends, 0.5);
        let best = list
            .first()
            .unwrap_or_else(|| panic!("nothing to play at {now}"));
        let id = best.id.clone();
        let s = on(n, &id);
        n.see(&s, now);
        let next = n.leaves_at(&s, now).unwrap();
        ends = n.ends_at(&s, now).unwrap();
        out.push(Played {
            at: now,
            song: r
                .get(r.rank_of(n.library.get(&id).unwrap()).unwrap())
                .unwrap()
                .clone(),
            minutes: (next - now).num_seconds() as f64 / 60.0,
        });
        now = next;
    }
    out
}

/// The night as a DJ reads it back.
fn listed(played: &[Played]) -> String {
    let line = |p: &Played| {
        let kind = Colour::of(&p.song).name();
        format!(
            "{} #{:3} {:4.1} min  {} [{kind}]\n",
            p.at.format("%H:%M"),
            p.song.rank,
            p.minutes,
            p.song.song
        )
    };
    played.iter().map(line).collect()
}

fn mean(of: &[&Played]) -> f64 {
    of.iter().map(|p| p.minutes).sum::<f64>() / of.len() as f64
}

/// **From 14:00 the day is R&B and hip hop, a ballad about each half hour**:
/// never two ballads within seven songs, none in the party's hours, no club
/// music in the day; its songs play longer than the party's; the night is at
/// the trance by midnight, and home in the R&B and hip hop at the end.
#[test]
fn the_day_is_filled_until_the_doors() {
    let r = ranking();
    let all = play(&mut night(), &r, at(14, 0, 0), at(2, 56, 0));
    let line = listed(&all);
    println!("{line}");
    let within =
        |from, to| -> Vec<&Played> { all.iter().filter(|p| (from..to).contains(&p.at)).collect() };
    let day = within(at(14, 0, 0), at(20, 0, 0));
    let evening = within(at(20, 0, 0), at(22, 0, 0));
    // Up to midnight: the song kept for it plays out, and here is not dropped.
    let height = within(at(23, 0, 0), at(0, 0, 0));
    let slow = day.iter().filter(|p| p.song.ballad()).count();
    println!(
        "the day: {} songs of {:.1} min, {slow} ballads; the evening {:.1} min; the height {:.1} min",
        day.len(),
        mean(&day),
        mean(&evening),
        mean(&height)
    );
    assert!((70..=110).contains(&day.len()), "{line}");
    assert!((6..=12).contains(&slow), "{slow}:\n{line}");
    let places: Vec<usize> = (0..all.len()).filter(|i| all[*i].song.ballad()).collect();
    assert!(
        places.windows(2).all(|w| w[1] - w[0] > 7),
        "{places:?}:\n{line}"
    );
    let party = within(at(20, 0, 0), at(2, 0, 0));
    assert!(!party.iter().any(|p| p.song.ballad()), "{line}");
    let club = |p: &&&Played| Colour::of(&p.song) == Colour::Club;
    assert_eq!(day.iter().filter(club).count(), 0, "{line}");
    assert!(
        mean(&day) > mean(&evening) && mean(&evening) > mean(&height),
        "{line}"
    );
    let shape = r.shape();
    let midnight = all.iter().rfind(|p| p.at <= at(0, 0, 0)).unwrap();
    assert!(midnight.song.rank >= shape.peak_lo, "{line}");
    let home = &all.last().unwrap().song;
    assert!(home.rank <= shape.doors + 10, "{line}");
}

/// **Whenever in the afternoon it begins, the night ends in the R&B and hip
/// hop**: no club music in its last quarter of an hour.
#[test]
fn the_night_ends_at_home_whenever_it_begins() {
    let r = ranking();
    for (h, m) in [(13, 0), (14, 30), (15, 0), (16, 0), (17, 30)] {
        let all = play(&mut night(), &r, at(h, m, 0), at(2, 56, 0));
        let last = all.iter().filter(|p| p.at >= at(2, 45, 0));
        let club = last.filter(|p| Colour::of(&p.song) == Colour::Club);
        assert_eq!(club.count(), 0, "{h}:{m:02}:\n{}", listed(&all));
    }
}

/// **A first song put on by hand leads into the day all the same**, one few
/// others follow well: what comes after it is R&B and hip hop.
#[test]
fn an_awkward_first_song_leads_into_the_day() {
    let r = ranking();
    let mut n = night();
    let first = n.library.playable();
    let first = first.iter().find(|p| r.rank_of(p) == Some(1)).unwrap();
    let from = at(14, 0, 0);
    let s = on(&n, &first.id);
    n.see(&s, from);
    let from = n.leaves_at(&s, from).unwrap();
    let all = play(&mut n, &r, from, at(16, 0, 0));
    let line = listed(&all);
    assert!(
        !all.iter().any(|p| Colour::of(&p.song) == Colour::Club),
        "{line}"
    );
}

/// **Begun late, the music begins where the clock says**, and is at the
/// trance by midnight all the same.
#[test]
fn music_begun_late_begins_where_the_clock_says() {
    let r = ranking();
    let shape = *r.shape();
    let all = play(&mut night(), &r, at(18, 0, 0), at(0, 5, 0));
    let line = listed(&all);
    println!("{line}");
    let first = &all[0].song;
    assert!(
        (shape.doors / 2..=shape.doors).contains(&first.rank),
        "{line}"
    );
    assert!(all.last().unwrap().song.rank >= shape.peak_lo, "{line}");
}

/// **After a long stop it goes on from the hour it is**: stopped at 16:00 and
/// begun again at 21:30, it is in the evening's music within three songs, and
/// nothing heard in the afternoon plays again.
#[test]
fn a_long_stop_is_made_up_for() {
    let r = ranking();
    let mut n = night();
    let before = play(&mut n, &r, at(14, 0, 0), at(16, 0, 0));
    let after = play(&mut n, &r, at(21, 30, 0), at(0, 5, 0));
    let line = listed(&before) + "— stopped —\n" + &listed(&after);
    println!("{line}");
    assert!(after[2].song.rank > r.shape().doors + 40, "{line}");
    let heard = |p: &Played| before.iter().any(|b| b.song.rank == p.song.rank);
    assert!(!after.iter().any(heard), "{line}");
    assert!(
        after.last().unwrap().song.rank >= r.shape().peak_lo,
        "{line}"
    );
}

/// **Begun in the morning there is music enough**: from 9:00 hardly any club
/// music before 18:00, a song only where nothing else can follow, no song again
/// within twelve hours, or eight in the last hour, and home at the end.
#[test]
fn music_begun_in_the_morning_lasts() {
    let r = ranking();
    let morning = at(14, 0, 0) - Duration::hours(5);
    let all = play(&mut night(), &r, morning, at(2, 56, 0));
    let line = listed(&all);
    println!("{line}");
    let early = all.iter().filter(|p| p.at < at(18, 0, 0));
    let club = early.filter(|p| Colour::of(&p.song) == Colour::Club);
    assert!(club.count() <= 2, "{line}");
    for (i, p) in all.iter().enumerate() {
        let last = all[..i].iter().rfind(|q| q.song.rank == p.song.rank);
        let rest = if p.at >= at(2, 0, 0) { 8 } else { 12 };
        // The next is chosen a few minutes before it comes in.
        let rest = Duration::hours(rest) - Duration::minutes(5);
        let rested = last.is_none_or(|q| p.at - q.at >= rest);
        assert!(rested, "{} again:\n{line}", p.song.song);
    }
    assert!(
        all.last().unwrap().song.rank <= r.shape().doors + 10,
        "{line}"
    );
}
