//! Music turned into asks of the conductor (`docs/house_lights.md` §6.9).
//!
//! - **A DJ track** is known ahead: its tempo, the instant of its first
//!   beat, its key and genre, and its phrase map. A quiet
//!   phase holds the house in one colour and a loud one plays patterns, each
//!   scheduled `at` its first beat and faded in,
//!   or handed to by the transition the feed gives for that section or kind.
//!   Which drop is struck is `super::chain`'s.
//! - **Live music** is known only by its mood now. A mood plays one
//!   repeating script, faded in over what played; a mood that moves to
//!   another band interrupts it for the next.

use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use serde::{Deserialize, Serialize};

use super::chain::{drops, struck, Link, Place, BAR};
use super::conductor::When;
use super::library::{hold, pattern, Entry, Genre, Section};
use super::palette::of_track;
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

/// The transition into a section of `kind`, when the feed names none: always
/// a fade, quicker into what hits and slower into what eases.
pub fn transition_into(kind: Section) -> Transition {
    match kind {
        Section::Drop
        | Section::Dark
        | Section::Chorus
        | Section::Peak
        | Section::Impact
        | Section::Fill => Transition::Fade(2.0),
        Section::Build
        | Section::Pre
        | Section::Vocal
        | Section::Verse
        | Section::Bridge
        | Section::Acapella => Transition::Fade(2.0),
        Section::Intro
        | Section::Breakdown
        | Section::Outro
        | Section::Ambient
        | Section::Still => Transition::Fade(4.0),
    }
}

/// Whether a section of `kind` is a phase of patterns; in any other the house
/// holds one colour.
fn is_loud(kind: Section) -> bool {
    matches!(
        kind,
        Section::Chorus | Section::Drop | Section::Dark | Section::Peak
    )
}

/// How many beats a pattern (`moving`) or a hold lasts in a phase that goes
/// on: a loud one is mostly patterns, a quiet one mostly held.
fn lasts(loud: bool, moving: bool) -> f64 {
    match (loud, moving) {
        (true, true) => 64.0,
        (false, false) => 128.0,
        (true, false) | (false, true) => 32.0,
    }
}

/// The most looks one section is given: a loop held is a section with no end.
const LOOKS: usize = 32;

fn seed_of(track: Option<&str>, i: usize) -> u64 {
    let mut h = DefaultHasher::new();
    track.unwrap_or("").hash(&mut h);
    i.hash(&mut h);
    h.finish()
}

/// `map` arranged: an ask for each section, in order. Refused for a map with
/// no tempo or no sections, or a section of no kind the library knows.
pub fn arrange(map: &SongMap) -> Result<Vec<Planned>, String> {
    if !(map.bpm.is_finite() && map.bpm > 0.0) {
        return Err(format!("`{}` is no tempo", map.bpm));
    }
    if map.sections.is_empty() {
        return Err("the track has no sections".into());
    }
    let genre = map.genre.as_deref().and_then(Genre::parse);
    let palette = of_track(map.key.as_deref(), genre);
    let ms_a_beat = 60_000.0 / map.bpm;
    let mut sections: Vec<&SectionMap> = map.sections.iter().collect();
    sections.sort_by(|a, b| a.beat.total_cmp(&b.beat));
    let mut links = Vec::new();
    for (i, s) in sections.iter().enumerate() {
        let kind = Section::parse(&s.kind)
            .ok_or_else(|| format!("`{}` is no section: intro, verse, pre, chorus, build (up), drop, breakdown (down), bridge, outro", s.kind))?;
        links.push(Link {
            kind,
            beat: s.beat,
            beats: s
                .beats
                .or_else(|| sections.get(i + 1).map(|n| n.beat - s.beat))
                .unwrap_or(64.0)
                .max(1.0),
            energy: s.energy.unwrap_or(kind.energy()).clamp(0.0, 1.0),
        });
    }
    let struck = struck(genre);
    let places = match struck {
        true => drops(&links),
        false => vec![None; links.len()],
    };
    let mut out: Vec<Planned> = Vec::new();
    let mut played: Vec<&'static str> = Vec::new();
    // What the house is doing: whether the music is loud, whether a pattern
    // plays or the house holds, and since which beat.
    let mut on: Option<(bool, bool, f64)> = None;
    // Every other look goes the other way.
    let mut looks = 0;
    for (i, s) in sections.iter().enumerate() {
        let Link {
            kind,
            beats,
            energy,
            ..
        } = links[i];
        let (of, hard) = match places[i] {
            Some(Place { peak: true, .. }) => (Section::Peak, 1.0),
            Some(_) => (Section::Drop, energy),
            _ => (kind, energy),
        };
        let given = s.transition.or_else(|| {
            map.transitions
                .iter()
                .find(|(k, _)| Section::parse(k) == Some(kind))
                .map(|(_, t)| *t)
        });
        let loud = is_loud(of);
        let goes_on = given.is_none() && on.is_some_and(|(was, ..)| was == loud);
        // A pattern while `moving`, and the house held when not.
        let look = |moving: bool, seed: u64, played: &[&'static str]| match moving {
            true => pattern(of, hard, genre, seed, played).or_else(|| hold(of, seed, played)),
            false => hold(of, seed, played),
        };
        let seed = seed_of(map.track.as_deref(), i);
        let start = map.first_beat_ms + s.beat * ms_a_beat;
        let mut planned = |e: &Entry, at: f64, transition: Transition| {
            if e.repeat {
                looks += 1;
            }
            Planned {
                name: e.name.to_string(),
                score: e.score_lit(map.bpm, palette, e.repeat && looks % 2 == 0),
                when: When::At { ms: at },
                repeat: e.repeat,
                transition,
            }
        };
        if !goes_on {
            let entry = look(loud, seed, &played)
                .ok_or_else(|| format!("the library has nothing for a {} section", s.kind))?;
            let strikes = places[i].is_some_and(|p| p.peak && p.into == 0.0) && beats >= 2.0 * BAR;
            let impact = strikes
                .then(|| hold(Section::Impact, seed, &played))
                .flatten();
            match impact {
                Some(impact) => {
                    out.push(planned(impact, start, given.unwrap_or(Transition::Cut)));
                    out.push(planned(entry, start + BAR * ms_a_beat, Transition::Cut));
                }
                None => out.push(planned(entry, start, given.unwrap_or(transition_into(kind)))),
            }
            played.push(entry.name);
            on = Some((loud, loud, s.beat));
        }
        // A phase that goes on: a pattern gives way to the house held, and
        // the house held to a pattern, while there is half a phrase to run.
        for _ in 0..LOOKS {
            let Some((_, moving, since)) = on else { break };
            let at = (since + lasts(loud, moving)).max(s.beat);
            if at + 16.0 > s.beat + beats {
                break;
            }
            let Some(next) = look(!moving, seed ^ at.to_bits(), &played) else {
                break;
            };
            let ms = map.first_beat_ms + at * ms_a_beat;
            out.push(planned(next, ms, transition_into(kind)));
            played.push(next.name);
            on = Some((loud, !moving, at));
        }
    }
    Ok(out)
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

/// The one repeating script a mood plays, interrupting what played and faded
/// in over it.
pub fn for_mood(m: &Mood, seed: u64) -> Result<Planned, String> {
    let genre = m.genre.as_deref().and_then(Genre::parse);
    let energy = m.energy.clamp(0.0, 1.0);
    let kind = match band(energy) {
        0 => Section::Ambient,
        1 => Section::Verse,
        2 => Section::Chorus,
        _ => Section::Drop,
    };
    let tempo = m
        .bpm
        .filter(|b| b.is_finite() && *b > 0.0)
        .unwrap_or_else(|| genre.map_or(110.0, Genre::tempo))
        .clamp(40.0, 200.0);
    let entry = match is_loud(kind) {
        true => pattern(kind, energy, genre, seed, &[]),
        false => hold(kind, seed, &[]),
    }
        .ok_or("the library has nothing to play to it")?;
    Ok(Planned {
        name: entry.name.to_string(),
        score: entry.score_lit(tempo, of_track(m.key.as_deref(), genre), false),
        when: When::Interrupt,
        repeat: true,
        transition: Transition::Fade(4.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::library::named;
    use crate::show::score::parse;

    /// **The house holds one colour until the song changes phase**, then a
    /// pattern plays: a verse, a voice and a build are one hold, two choruses
    /// one pattern.
    #[test]
    fn the_house_holds_until_the_phase_changes() {
        let at = |kind: &str, beat: f64| SectionMap {
            kind: kind.into(),
            beat,
            beats: Some(16.0),
            energy: None,
            transition: None,
        };
        let map = SongMap {
            sections: vec![
                at("verse", 0.0),
                at("vocal", 16.0),
                at("up", 32.0),
                at("chorus", 48.0),
                at("chorus", 64.0),
                at("verse", 80.0),
            ],
            first_beat_ms: 0.0,
            ..house()
        };
        let plan = arrange(&map).unwrap();
        let begins: Vec<When> = plan.iter().map(|p| p.when).collect();
        assert_eq!(
            begins,
            [0.0, 22_500.0, 37_500.0].map(|ms| When::At { ms }),
            "verse, chorus, verse"
        );
        let held: Vec<bool> = plan.iter().map(|p| p.name.starts_with("hold-")).collect();
        assert_eq!(held, [true, false, true]);
    }

    /// **A long drop has its stable stretches**, and a loop held for ever is
    /// given only so many looks.
    #[test]
    fn a_long_drop_holds_between_patterns() {
        let drop = |beats| SongMap {
            sections: vec![SectionMap {
                kind: "chorus".into(),
                beat: 0.0,
                beats: Some(beats),
                energy: None,
                transition: None,
            }],
            first_beat_ms: 0.0,
            ..house()
        };
        let long = arrange(&drop(160.0)).unwrap();
        let begins: Vec<When> = long.iter().map(|p| p.when).collect();
        assert_eq!(begins, [0.0, 30_000.0, 45_000.0].map(|ms| When::At { ms }));
        assert!(long[1].name.starts_with("hold-"));
        assert!(arrange(&drop(1e6)).unwrap().len() <= LOOKS + 1);
    }

    fn section_of(p: &Planned) -> Vec<Section> {
        named(&p.name).unwrap().sections.to_vec()
    }

    /// **One white burst a song**: the first drop fades in, in colour; the
    /// biggest bursts for a bar and plays the look kept for it to its end.
    #[test]
    fn only_the_big_drop_is_struck() {
        let plan = arrange(&house()).unwrap();
        let at = |bar: f64| {
            plan.iter()
                .find(|p| (start(p) - 1_000_000.0 - bar * 1_875.0).abs() < 1e-6)
                .unwrap_or_else(|| panic!("nothing at bar {bar}: {plan:#?}"))
        };
        assert_eq!(at(48.0).transition, Transition::Fade(2.0));
        assert!(section_of(at(48.0)).contains(&Section::Drop));
        assert_eq!(at(104.0).transition, Transition::Cut);
        assert_eq!(section_of(at(104.0)), [Section::Impact]);
        assert_eq!(section_of(at(105.0)), [Section::Peak]);
        assert_eq!(plan.len(), 12, "the phases, their stretches, and the burst");
        let bursts = plan.iter().filter(|p| p.name == "one-burst");
        assert_eq!(bursts.count(), 1, "white is kept for one moment");
        let turned: Vec<bool> = plan
            .iter()
            .filter(|p| p.repeat)
            .map(|p| p.score.contains("\nturned\n"))
            .collect();
        assert!(turned.windows(2).all(|w| w[0] != w[1]), "{turned:?}");
    }

    /// **An R&B song is never struck**: no white hit, no fill, whatever its
    /// sections are called.
    #[test]
    fn an_rnb_song_is_never_struck() {
        let mut map = house();
        map.genre = Some("R&B".into());
        for p in arrange(&map).unwrap() {
            assert_ne!(p.transition, Transition::Hit);
            let of = section_of(&p);
            assert!(
                ![Section::Fill, Section::Impact, Section::Peak].contains(&of[0]),
                "{}",
                p.name
            );
        }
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

    /// **Every section is scheduled on its first beat, in the key's colours
    /// at the track's tempo, each faded in**, the biggest drop alone cut to.
    #[test]
    fn a_track_is_scheduled_on_its_sections() {
        let plan = arrange(&house()).unwrap();
        let bars: Vec<f64> = plan
            .iter()
            .map(|p| (start(p) - 1_000_000.0) / (4.0 * 468.75))
            .collect();
        // A pattern after thirty-two bars held; each drop, a stretch held in
        // it; the breakdown and the build after it one hold.
        assert_eq!(
            bars,
            [0.0, 32.0, 40.0, 48.0, 64.0, 72.0, 80.0, 104.0, 105.0, 120.0, 128.0, 136.0]
        );
        assert_eq!(start(&plan[0]), 1_000_000.0);
        assert_eq!(plan[0].transition, Transition::Fade(4.0));
        for p in &plan {
            assert!(p.score.starts_with("tempo 128\n"), "{}", p.name);
            assert!(parse(&p.score).is_ok(), "{}", p.name);
            assert!(!p.score.contains('{'), "{}: every colour filled", p.name);
        }
        let times: Vec<f64> = plan.iter().map(start).collect();
        assert!(times.windows(2).all(|w| w[0] <= w[1]), "in order");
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

    /// **An R&B track is lit as one**: wide and slow, no strobe in a verse
    /// or a chorus.
    #[test]
    fn an_rnb_track_is_lit_as_one() {
        let map = SongMap {
            bpm: 72.0,
            first_beat_ms: 0.0,
            genre: Some("R&B".into()),
            key: Some("Eb".into()),
            track: Some("slow".into()),
            transitions: BTreeMap::new(),
            sections: [
                "intro", "verse", "pre", "chorus", "verse", "chorus", "bridge", "chorus", "outro",
            ]
            .iter()
            .enumerate()
            .map(|(i, k)| SectionMap {
                kind: k.to_string(),
                beat: i as f64 * 32.0,
                beats: None,
                energy: None,
                transition: None,
            })
            .collect(),
        };
        let plan = arrange(&map).unwrap();
        assert!(
            plan.iter().all(|p| !p.score.contains("strobe")),
            "{plan:#?}"
        );
        assert!(plan.iter().all(|p| p.score.starts_with("tempo 72\n")));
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
        let p = for_mood(&calm, 1).unwrap();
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
        )
        .unwrap();
        assert!(
            peak.score.starts_with("tempo 132\n"),
            "techno's tempo when none is heard"
        );
    }
}
