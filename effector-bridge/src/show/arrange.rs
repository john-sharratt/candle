//! Music turned into asks of the conductor (`docs/house_lights.md` §6.9).
//!
//! - **A DJ track** is known ahead: its tempo, the instant of its first
//!   beat, its genre and its phrase map with what is heard in each section. It
//!   is planned in slices (`super::looks`), each scheduled `at` its first
//!   beat, and handed to by the transition the feed gives for the section it
//!   begins with or that kind, else its own.
//! - **Live music** is known only by its mood now. A mood plays one
//!   repeating script, faded in over what played; a mood that moves to
//!   another band interrupts it for the next.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::conductor::When;
use super::library::{Genre, Section};
use super::looks::cast::Cast;
use super::looks::look::Look;
use super::looks::slices::{slices, Slice};
use super::transition::Transition;

/// A DJ track, as the decks know it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SongMap {
    pub bpm: f64,
    /// The instant of its first beat, on the conductor's clock (Unix ms).
    pub first_beat_ms: f64,
    #[serde(default)]
    pub genre: Option<String>,
    /// Its key, as rekordbox writes it (`8A`) or a musician does (`Am`).
    #[serde(default)]
    pub key: Option<String>,
    /// What identifies it, for a choice of scripts that is the same each
    /// time it plays.
    #[serde(default)]
    pub track: Option<String>,
    /// Transitions by section kind, over the arrangement's own.
    #[serde(default)]
    pub transitions: BTreeMap<String, Transition>,
    pub sections: Vec<SectionMap>,
}

/// One section of a track's phrase map.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SectionMap {
    /// Its kind: ours or rekordbox's (`Intro`, `Up`, `Down`, `Chorus`, …).
    pub kind: String,
    /// Its first beat, counted from the track's first.
    pub beat: f64,
    /// How many beats it lasts; to the next section's when not given.
    #[serde(default)]
    pub beats: Option<f64>,
    /// How hard it hits, `0..=1`; the kind's usual when not given.
    #[serde(default)]
    pub energy: Option<f32>,
    /// The transition into it, over every other.
    #[serde(default)]
    pub transition: Option<Transition>,
    /// How much goes on over its beat, `0..=1`, of the most the track has: a
    /// single big beat is little, claps, hats and a riff together much.
    #[serde(default)]
    pub busy: Option<f32>,
    /// How much of the track's fullest bass is under it, `0..=1`.
    #[serde(default)]
    pub bass: Option<f32>,
    /// The share of it that is sung, `0..=1`.
    #[serde(default)]
    pub sung: Option<f32>,
    /// How many of its last beats are near silent.
    #[serde(default)]
    pub hush: Option<f64>,
}

/// An ask, ready for the conductor: which script, its score, when, whether it
/// loops and how it is handed to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Planned {
    pub name: String,
    pub score: String,
    #[serde(flatten)]
    pub when: When,
    pub repeat: bool,
    pub transition: Transition,
}

impl Planned {
    /// `look` for a song at `bpm`, `when`, handed to by `transition`.
    pub fn of(look: Look, bpm: f64, when: When, transition: Transition) -> Planned {
        Planned {
            name: look.name().to_string(),
            score: look.score(bpm),
            when,
            repeat: look.repeats(),
            transition,
        }
    }
}

/// `map` planned in slices, in order. Refused for a map with no tempo or no
/// sections, or a section of no kind the library knows.
pub fn plan(map: &SongMap) -> Result<Vec<Slice>, String> {
    if !(map.bpm.is_finite() && map.bpm > 0.0) {
        return Err(format!("`{}` is no tempo", map.bpm));
    }
    if map.sections.is_empty() {
        return Err("the track has no sections".into());
    }
    let mut sections = Vec::new();
    for s in &map.sections {
        let kind = Section::parse(&s.kind)
            .ok_or_else(|| format!("`{}` is no section: intro, verse, pre, chorus, build (up), drop, breakdown (down), bridge, outro", s.kind))?;
        sections.push((kind, s.clone()));
    }
    sections.sort_by(|a, b| a.1.beat.total_cmp(&b.1.beat));
    let mut plan = slices(map, &sections);
    for s in &mut plan {
        let begins = sections
            .iter()
            .find(|(_, of)| (of.beat - s.beat).abs() < 0.5);
        let given = begins.and_then(|(kind, of)| {
            let named = |(k, _): &(&String, &Transition)| Section::parse(k) == Some(*kind);
            of.transition
                .or_else(|| map.transitions.iter().find(named).map(|(_, t)| *t))
        });
        s.transition = given.unwrap_or(s.transition);
    }
    Ok(plan)
}

/// `map` arranged: an ask for each slice of its plan, in order.
pub fn arrange(map: &SongMap) -> Result<Vec<Planned>, String> {
    let at = |beat: f64| When::At {
        ms: map.first_beat_ms + beat * 60_000.0 / map.bpm,
    };
    let of = |s: &Slice| Planned::of(s.look, map.bpm, at(s.beat), s.transition);
    Ok(plan(map)?.iter().map(of).collect())
}

/// What the music is, as the DJ's side answers when asked: a track the
/// decks play and know, live music only heard, or nothing playing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "feed", rename_all = "snake_case")]
pub enum Feed {
    Song { song: SongMap },
    Mood { mood: Mood },
    Silent,
}

/// Whether `now` is another track from `was`, or the same one moved on its
/// grid — a loop, a jump, the tempo pushed — so its arrangement is stale.
pub fn new_song(was: Option<&SongMap>, now: &SongMap) -> bool {
    let Some(was) = was else {
        return true;
    };
    let half_beat = 30_000.0 / now.bpm.max(1.0);
    was.track != now.track
        || (was.bpm - now.bpm).abs() > 0.5
        || (was.first_beat_ms - now.first_beat_ms).abs() > half_beat
}

/// Live music's mood, as the room's listening hears it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mood {
    #[serde(default)]
    pub bpm: Option<f64>,
    /// How hard it is going, `0..=1`.
    pub energy: f32,
    #[serde(default)]
    pub genre: Option<String>,
    #[serde(default)]
    pub key: Option<String>,
}

/// Which band of energy a mood is in: still, easy, lively, peak.
pub fn band(energy: f32) -> u8 {
    match energy {
        e if e < 0.3 => 0,
        e if e < 0.55 => 1,
        e if e < 0.8 => 2,
        _ => 3,
    }
}

/// Whether the music has moved enough from `was` to `now` to change the
/// room: another band of energy, another genre, or a tempo more than 8%
/// away.
pub fn moved(was: &Mood, now: &Mood) -> bool {
    let genre = |m: &Mood| m.genre.as_deref().and_then(Genre::parse);
    let tempo_moved = match (was.bpm, now.bpm) {
        (Some(a), Some(b)) => (a - b).abs() / a.max(1.0) > 0.08,
        _ => false,
    };
    band(was.energy) != band(now.energy) || genre(was) != genre(now) || tempo_moved
}

/// The one look a mood plays, interrupting what played and faded in over it:
/// still, easy, lively or peak as its energy is.
pub fn for_mood(m: &Mood, seed: u64) -> Planned {
    let genre = m.genre.as_deref().and_then(Genre::parse);
    let tempo = m
        .bpm
        .filter(|b| b.is_finite() && *b > 0.0)
        .unwrap_or_else(|| genre.map_or(110.0, Genre::tempo))
        .clamp(40.0, 200.0);
    let cast = Cast::of(Some(&seed.to_string()), genre, tempo);
    let look = match band(m.energy.clamp(0.0, 1.0)) {
        0 => Look::Base,
        1 => cast.calm(),
        2 => cast.verse(),
        _ => cast.chorus(),
    };
    Planned::of(look, tempo, When::Interrupt, Transition::Fade(4.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::score::parse;

    /// **A track is scheduled slice by slice, each on a bar of its phrases**:
    /// the first build floods to its last beat, the second climbs into the
    /// strobe, the biggest drop falls for a bar before its peak, and the
    /// breakdown rests first.
    #[test]
    fn a_track_is_scheduled_in_slices() {
        let planned = arrange(&house()).unwrap();
        let of: Vec<(f64, &str)> = planned
            .iter()
            .map(|p| ((start(p) - 1_000_000.0) / (4.0 * 468.75), p.name.as_str()))
            .filter(|(_, name)| !["pulse", "bar flash"].contains(name))
            .collect();
        assert_eq!(
            of,
            [
                (0.0, "rest"),
                (8.0, "rest"),
                (16.0, "rest"),
                (24.0, "rest"),
                (32.0, "bouncing wave"),
                (38.0, "flood"),
                (64.0, "bouncing wave"),
                (80.0, "rest"),
                (84.0, "bouncing wave"),
                (96.0, "bouncing wave"),
                (98.0, "bouncing wave"),
                (100.0, "strobe"),
                (104.0, "the drop"),
                (105.0, "bouncing wave"),
                (136.0, "rest"),
                (144.0, "rest"),
            ]
        );
        assert_eq!(planned.len(), 18, "and the first drop's own looks");
        for p in &planned {
            assert!(parse(&p.score).is_ok(), "{}", p.name);
        }
        let slices = plan(&house()).unwrap();
        assert!(
            slices
                .windows(2)
                .all(|w| w[0].beat + w[0].beats == w[1].beat),
            "no gaps"
        );
    }

    /// **One drop a song, and one strobe before it**; an R&B song has
    /// neither, and nothing in it flashes.
    #[test]
    fn only_the_big_drop_is_struck() {
        let count = |m: &SongMap, name: &str| {
            arrange(m)
                .unwrap()
                .iter()
                .filter(|p| p.name == name)
                .count()
        };
        assert_eq!(
            [count(&house(), "the drop"), count(&house(), "strobe")],
            [1, 1]
        );
        let mut slow = house();
        slow.genre = Some("R&B".into());
        assert!(plan(&slow).unwrap().iter().all(|s| !s.look.flashes()));
        assert_eq!(count(&slow, "the drop"), 0);
    }

    /// **A song has two colours at most, beside white and the dark**, a pair
    /// matched by eye, whatever its genre, its name and how dark its drop is.
    #[test]
    fn a_song_has_two_colours_at_most() {
        const COLOURS: [&str; 7] = ["orange", "cyan", "blue", "pink", "red", "purple", "amber"];
        let genres = [
            "Tech House",
            "techno",
            "trance",
            "R&B",
            "hip hop",
            "pop",
            "dance",
            "disco",
        ];
        for genre in genres {
            for n in 0..24 {
                for bass_alone in [false, true] {
                    let mut map = house();
                    map.genre = Some(genre.into());
                    map.track = Some(format!("track-{n}"));
                    if bass_alone {
                        for s in &mut map.sections {
                            (s.bass, s.busy) = (Some(1.0), Some(0.1));
                        }
                    }
                    let mut has: Vec<&str> = Vec::new();
                    for s in plan(&map).unwrap() {
                        let said = s.look.settings(map.bpm);
                        has.extend(COLOURS.iter().filter(|c| said.contains(**c)));
                    }
                    has.sort_unstable();
                    has.dedup();
                    assert!(has.len() <= 2, "{genre} {n}: {has:?}");
                }
            }
        }
    }

    /// **A near silence before the drop is dark, and takes the strobe's
    /// place.**
    #[test]
    fn a_hush_before_the_drop_is_dark() {
        let mut map = house();
        map.sections[4].hush = Some(4.0);
        let of: Vec<(f64, &str)> = plan(&map)
            .unwrap()
            .iter()
            .filter(|s| (400.0..420.0).contains(&s.beat))
            .map(|s| (s.beat, s.look.name()))
            .collect();
        assert_eq!(of, [(412.0, "dark"), (416.0, "the drop")]);
        assert!(plan(&map)
            .unwrap()
            .iter()
            .all(|s| s.look.name() != "strobe"));
    }

    /// **Two loud parts running look like two**: neither goes on with the
    /// look the one before it ended on.
    #[test]
    fn loud_parts_running_change_look() {
        let loud = |kind: &str, beat: f64| SectionMap {
            kind: kind.into(),
            beat,
            beats: Some(64.0),
            ..SectionMap::default()
        };
        let map = SongMap {
            genre: Some("pop".into()),
            sections: vec![
                loud("chorus", 0.0),
                loud("drop", 64.0),
                loud("chorus", 128.0),
            ],
            ..house()
        };
        let slices = plan(&map).unwrap();
        assert!(
            slices.windows(2).all(|w| w[0].look != w[1].look),
            "{slices:?}"
        );
    }

    /// **A loop held for hours is lit, and never struck.**
    #[test]
    fn a_loop_held_is_not_struck() {
        let map = SongMap {
            sections: vec![SectionMap {
                kind: "drop".into(),
                beats: Some(4096.0),
                ..SectionMap::default()
            }],
            ..house()
        };
        let slices = plan(&map).unwrap();
        assert!(slices
            .iter()
            .all(|s| !["the drop", "strobe"].contains(&s.look.name())));
        assert_eq!(slices.iter().map(|s| s.beats).sum::<f64>(), 4096.0);
    }

    /// A 128 BPM house track: a beat is 468.75 ms. Intro 32 bars, build 16,
    /// drop 32, breakdown 16, build 8, drop 32, outro 16.
    fn house() -> SongMap {
        let at = |kind: &str, bar: f64| SectionMap {
            kind: kind.into(),
            beat: bar * 4.0,
            beats: None,
            energy: None,
            transition: None,
            ..SectionMap::default()
        };
        SongMap {
            bpm: 128.0,
            first_beat_ms: 1_000_000.0,
            genre: Some("Tech House".into()),
            key: Some("8A".into()),
            track: Some("track-1".into()),
            transitions: BTreeMap::new(),
            sections: vec![
                at("Intro", 0.0),
                at("Up", 32.0),
                at("drop", 48.0),
                at("Down", 80.0),
                at("up", 96.0),
                at("drop", 104.0),
                at("Outro", 136.0),
            ],
        }
    }

    fn start(p: &Planned) -> f64 {
        match p.when {
            When::At { ms } => ms,
            other => panic!("not scheduled: {other:?}"),
        }
    }

    /// **The feed's transitions win**: for a kind, and for one section over
    /// that.
    #[test]
    fn the_feeds_transitions_win() {
        let mut map = house();
        map.transitions
            .insert("drop".into(), Transition::Black(1.0));
        map.sections[5].transition = Some(Transition::Cut);
        let plan = arrange(&map).unwrap();
        let second_drop = 1_000_000.0 + 104.0 * 4.0 * 468.75;
        let first_drop = 1_000_000.0 + 48.0 * 4.0 * 468.75;
        let into = |at: f64| plan.iter().find(|p| start(p) == at).unwrap().transition;
        assert_eq!(into(first_drop), Transition::Black(1.0));
        assert_eq!(into(second_drop), Transition::Cut);
    }

    /// **The same track is arranged the same way every time it plays**, and
    /// another track differently somewhere.
    #[test]
    fn a_track_is_arranged_the_same_each_time() {
        let names = |m: &SongMap| {
            arrange(m)
                .unwrap()
                .into_iter()
                .map(|p| p.name)
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&house()), names(&house()));
        let differs = (2..12).any(|n| {
            let mut other = house();
            other.track = Some(format!("track-{n}"));
            names(&other) != names(&house())
        });
        assert!(differs);
    }

    /// **A track is new when it is another, or the same one moved on its
    /// grid; a reading a few milliseconds off is the same track playing on.**
    #[test]
    fn a_new_song_is_another_or_moved() {
        let h = house();
        assert!(new_song(None, &h));
        let mut drift = h.clone();
        drift.first_beat_ms += 20.0;
        assert!(!new_song(Some(&h), &drift), "20 ms of reading jitter");
        let mut looped = h.clone();
        looped.first_beat_ms += 7_500.0;
        assert!(new_song(Some(&h), &looped), "a loop moves the grid");
        let mut pushed = h.clone();
        pushed.bpm = 130.0;
        assert!(new_song(Some(&h), &pushed));
        let mut other = h.clone();
        other.track = Some("track-2".into());
        assert!(new_song(Some(&h), &other));
    }

    /// **A feed travels as its JSON.**
    #[test]
    fn a_feed_is_its_json() {
        assert_eq!(
            serde_json::to_string(&Feed::Silent).unwrap(),
            r#"{"feed":"silent"}"#
        );
        let m = Feed::Mood {
            mood: Mood {
                bpm: Some(90.0),
                energy: 0.5,
                genre: None,
                key: None,
            },
        };
        let json = serde_json::to_string(&m).unwrap();
        assert_eq!(
            json,
            r#"{"feed":"mood","mood":{"bpm":90.0,"energy":0.5,"genre":null,"key":null}}"#
        );
        assert_eq!(serde_json::from_str::<Feed>(&json).unwrap(), m);
    }

    /// **A map with no tempo, no sections or a section of no kind is
    /// refused.**
    #[test]
    fn a_bad_map_is_refused() {
        let mut m = house();
        m.bpm = 0.0;
        assert_eq!(arrange(&m).unwrap_err(), "`0` is no tempo");
        let mut m = house();
        m.sections.clear();
        assert_eq!(arrange(&m).unwrap_err(), "the track has no sections");
        let mut m = house();
        m.sections[0].kind = "solo".into();
        assert!(arrange(&m).unwrap_err().starts_with("`solo` is no section"));
    }

    /// **A mood plays one repeating script, interrupting and faded in; it
    /// moves on a new band, genre or tempo, not on a wobble.**
    #[test]
    fn a_mood_plays_and_moves() {
        let calm = Mood {
            bpm: Some(90.0),
            energy: 0.2,
            genre: None,
            key: None,
        };
        let p = for_mood(&calm, 1);
        assert!(p.repeat && p.when == When::Interrupt && p.transition == Transition::Fade(4.0));
        assert!(p.score.starts_with("tempo 90\n"));
        let wobble = Mood {
            energy: 0.25,
            bpm: Some(92.0),
            ..calm.clone()
        };
        assert!(!moved(&calm, &wobble));
        let louder = Mood {
            energy: 0.6,
            ..calm.clone()
        };
        assert!(moved(&calm, &louder));
        let faster = Mood {
            bpm: Some(100.0),
            ..calm.clone()
        };
        assert!(moved(&calm, &faster));
        let rnb = Mood {
            genre: Some("R&B".into()),
            ..calm.clone()
        };
        assert!(moved(&calm, &rnb));
        let peak = for_mood(
            &Mood {
                bpm: None,
                energy: 0.95,
                genre: Some("techno".into()),
                key: Some("5A".into()),
            },
            2,
        );
        assert!(
            peak.score.starts_with("tempo 132\n"),
            "techno's tempo when none is heard"
        );
    }
}
