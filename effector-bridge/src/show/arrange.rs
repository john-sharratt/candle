//! Music turned into asks of the conductor (`docs/house_lights.md` §6.9).
//!
//! - **A DJ track** is known ahead: its tempo, the instant of its first
//!   beat, its key and genre, and its phrase map. Each section gets a library
//!   script for its kind, energy and genre, scheduled `at` the section's
//!   first beat with the transition the boundary calls for — or the one the
//!   feed gives for that section or kind. A once-only script (a build) is
//!   placed to end with its section, a loop of the section's kind before it.
//!   How one look hands on to the next is `super::chain`'s.
//! - **Live music** is known only by its mood now. A mood plays one
//!   repeating script, faded in over what played; a mood that moves to
//!   another band interrupts it for the next.

use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use serde::{Deserialize, Serialize};

use super::chain::{drops, struck, Link, Place, BAR, PEAK};
use super::conductor::When;
use super::library::catalog::ALL;
use super::library::{pick, Entry, Genre, Section};
use super::palette::{of_track, DEFAULT};
use super::score::parse;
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

/// The transition into a section of `kind`, when the feed names none: a cut
/// onto a drop (the build before it has gone dark) or a chorus, fades
/// everywhere the music eases.
pub fn transition_into(kind: Section) -> Transition {
    match kind {
        Section::Drop
        | Section::Dark
        | Section::Chorus
        | Section::Peak
        | Section::Impact
        | Section::Fill => Transition::Cut,
        Section::Build | Section::Pre | Section::Vocal => Transition::Fade(1.0),
        Section::Verse | Section::Bridge | Section::Acapella => Transition::Fade(2.0),
        Section::Intro
        | Section::Breakdown
        | Section::Outro
        | Section::Ambient
        | Section::Still => Transition::Fade(4.0),
    }
}

/// The look that loops, of those that suit the section: [`pick`], passing
/// over the once-only ones.
fn pick_loop(
    kind: Section,
    energy: f32,
    genre: Option<Genre>,
    seed: u64,
    played: &[&'static str],
) -> Option<&'static Entry> {
    let mut played = played.to_vec();
    (0..8).find_map(|_| {
        let e = pick(kind, energy, genre, seed, &played)?;
        played.push(e.name);
        e.repeat.then_some(e)
    })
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
    // Every other look goes the other way.
    let mut looks = 0;
    for (i, s) in sections.iter().enumerate() {
        let Link {
            kind,
            beats,
            energy,
            ..
        } = links[i];
        let place = places[i];
        // What a look `at` beats into the section is a look of.
        let part = |at: f64| match place {
            Some(Place { into, peak: true }) if kind == Section::Drop && into + at < PEAK => {
                (Section::Peak, 1.0)
            }
            _ => (kind, energy),
        };
        let given = s.transition.or_else(|| {
            map.transitions
                .iter()
                .find(|(k, _)| Section::parse(k) == Some(kind))
                .map(|(_, t)| *t)
        });
        let transition = given.unwrap_or(transition_into(kind));
        let seed = seed_of(map.track.as_deref(), i);
        let (of, hard) = part(0.0);
        // A drop is a look that holds from its first beat; what plays once is
        // for what leads somewhere.
        let entry = match place {
            Some(_) => pick_loop(of, hard, genre, seed, &played),
            None => pick(of, hard, genre, seed, &played),
        }
        .ok_or_else(|| format!("the library has nothing for a {} section", s.kind))?;
        let start = map.first_beat_ms + s.beat * ms_a_beat;
        let mut planned = |e: &Entry, at: f64, transition: Transition| {
            if e.repeat {
                looks += 1;
            }
            Planned {
                name: e.name.to_string(),
                score: match e.repeat && looks % 2 == 0 {
                    true => e.score_turned(map.bpm, palette),
                    false => e.score(map.bpm, palette),
                },
                when: When::At { ms: at },
                repeat: e.repeat,
                transition,
            }
        };
        // A bar that ends a look, its last beat dark, `at` beats in.
        let fill = |at: f64, played: &mut Vec<&'static str>| {
            let e = pick(Section::Fill, 1.0, genre, seed ^ at as u64, played)?;
            played.push(e.name);
            Some((e, start + (at - BAR) * ms_a_beat))
        };
        if entry.repeat {
            let strikes = place.is_some_and(|p| p.peak && p.into == 0.0) && beats >= 2.0 * BAR;
            let impact = strikes
                .then(|| pick(Section::Impact, 1.0, genre, seed, &played))
                .flatten();
            match impact {
                Some(impact) => {
                    let struck = given.unwrap_or(Transition::Hit);
                    played.push(impact.name);
                    out.push(planned(impact, start, struck));
                    out.push(planned(entry, start + BAR * ms_a_beat, Transition::Cut));
                }
                None => out.push(planned(entry, start, transition)),
            }
            // A long section does not hold one look: another that suits it
            // takes over on each phrase, while there is half a phrase to run.
            let holds = kind.holds();
            let mut at = holds;
            let mut last = entry;
            while at + holds / 2.0 <= beats && at < holds * LOOKS as f64 {
                played.push(last.name);
                let seed = seed ^ (at as u64).wrapping_mul(0x9E37_79B9);
                let (of, hard) = part(at);
                match pick_loop(of, hard, genre, seed, &played) {
                    Some(next) => {
                        if place.is_some() {
                            if let Some((e, from)) = fill(at, &mut played) {
                                out.push(planned(e, from, Transition::Cut));
                            }
                        }
                        out.push(planned(next, start + at * ms_a_beat, transition));
                        last = next;
                    }
                    None => break,
                }
                at += holds;
            }
            // A drop with no build before it still lands on the dark.
            let drops_next = places
                .get(i + 1)
                .copied()
                .flatten()
                .is_some_and(|p| p.into == 0.0);
            if drops_next && place.is_none() && beats >= 2.0 * BAR {
                if let Some((e, from)) = fill(beats, &mut played) {
                    out.push(planned(e, from, Transition::Cut));
                }
            }
        } else {
            let len = script_beats(entry);
            let lead = (beats - len).max(0.0);
            if lead > 0.0 {
                // A build shorter than its section: a loop of the section's
                // kind until the build has just room to land on the drop.
                let bed = pick(kind, energy * 0.8, genre, seed ^ 1, &played)
                    .filter(|e| e.repeat)
                    .or_else(|| pick(Section::Verse, energy * 0.8, genre, seed, &played));
                if let Some(bed) = bed {
                    played.push(bed.name);
                    out.push(planned(bed, start, transition));
                    out.push(planned(
                        entry,
                        start + lead * ms_a_beat,
                        Transition::Fade(1.0),
                    ));
                } else {
                    out.push(planned(entry, start + lead * ms_a_beat, transition));
                }
            } else {
                out.push(planned(entry, start, transition));
            }
        }
        played.push(entry.name);
    }
    Ok(out)
}

/// How many beats a library script lasts, once through.
pub fn script_beats(e: &Entry) -> f64 {
    parse(&e.score(120.0, DEFAULT)).map_or(0.0, |s| s.beats())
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
    let entry = pick(kind, energy, genre, seed, &[])
        .filter(|e| e.repeat)
        .or_else(|| ALL.iter().find(|e| e.repeat && e.sections.contains(&kind)))
        .ok_or("the library has nothing to play to it")?;
    Ok(Planned {
        name: entry.name.to_string(),
        score: entry.score(tempo, of_track(m.key.as_deref(), genre)),
        when: When::Interrupt,
        repeat: true,
        transition: Transition::Fade(4.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::library::named;

    /// **A long section changes its look on the phrase**, a fill before each,
    /// and no look follows itself; a loop held for ever is given only so
    /// many.
    #[test]
    fn a_long_section_changes_its_look() {
        let drop = |beats| SongMap {
            sections: vec![SectionMap {
                kind: "drop".into(),
                beat: 0.0,
                beats: Some(beats),
                energy: None,
                transition: None,
            }],
            first_beat_ms: 0.0,
            ..house()
        };
        let plan = arrange(&drop(128.0)).unwrap();
        let at: Vec<When> = plan.iter().map(|p| p.when).collect();
        assert_eq!(
            at,
            [0.0, 1_875.0, 13_125.0, 15_000.0, 28_125.0, 30_000.0, 43_125.0, 45_000.0]
                .map(|ms| When::At { ms })
        );
        assert!(plan.windows(2).all(|w| w[0].name != w[1].name));
        assert!(arrange(&drop(4096.0)).unwrap().len() <= 2 * LOOKS);
    }

    fn section_of(p: &Planned) -> Vec<Section> {
        named(&p.name).unwrap().sections.to_vec()
    }

    /// **The first drop is held back and the second is struck**: a cut in
    /// colour, then white, a bar's impact and the looks kept for it, each
    /// look's last bar a fill and each look the other way from the last.
    #[test]
    fn the_big_drop_is_struck() {
        let plan = arrange(&house()).unwrap();
        let at = |bar: f64| {
            plan.iter()
                .find(|p| (start(p) - 1_000_000.0 - bar * 1_875.0).abs() < 1e-6)
                .unwrap_or_else(|| panic!("nothing at bar {bar}: {plan:#?}"))
        };
        assert_eq!(at(48.0).transition, Transition::Cut);
        assert!(section_of(at(48.0)).contains(&Section::Drop));
        assert_eq!(section_of(at(55.0)), [Section::Fill]);
        assert!(section_of(at(56.0)).contains(&Section::Drop));
        assert_eq!(at(104.0).transition, Transition::Hit);
        assert_eq!(section_of(at(104.0)), [Section::Impact]);
        assert_eq!(section_of(at(105.0)), [Section::Peak]);
        assert_eq!(section_of(at(111.0)), [Section::Fill]);
        assert_eq!(section_of(at(112.0)), [Section::Peak]);
        assert!(section_of(at(120.0)).contains(&Section::Drop));
        let hits = plan.iter().filter(|p| p.transition == Transition::Hit);
        assert_eq!(hits.count(), 1, "white is kept for one moment");
        let turned: Vec<bool> = plan
            .iter()
            .filter(|p| p.repeat)
            .map(|p| p.score.contains("\nturned\n"))
            .collect();
        assert!(turned.windows(2).all(|w| w[0] != w[1]), "{turned:?}");
    }

    /// **A drop with no build before it lands on the dark.**
    #[test]
    fn a_drop_with_no_build_lands_on_the_dark() {
        let mut map = house();
        map.sections[4].kind = "Down".into();
        let plan = arrange(&map).unwrap();
        let fill = plan
            .iter()
            .find(|p| (start(p) - 1_000_000.0 - 103.0 * 1_875.0).abs() < 1e-6)
            .unwrap();
        assert_eq!(section_of(fill), [Section::Fill]);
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
    /// at the track's tempo, each with its boundary's transition** — a cut
    /// into each drop, white into the biggest, fades where the music eases.
    #[test]
    fn a_track_is_scheduled_on_its_sections() {
        let plan = arrange(&house()).unwrap();
        let bars: Vec<f64> = plan
            .iter()
            .map(|p| (start(p) - 1_000_000.0) / (4.0 * 468.75))
            .collect();
        for section in [0.0, 32.0, 48.0, 80.0, 96.0, 104.0, 136.0] {
            assert!(bars.contains(&section), "{bars:?}");
        }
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

    /// **A build shorter than its section lands on the drop**: a loop of the
    /// section until the build has just room, so the build's dark bar is the
    /// bar before the drop.
    #[test]
    fn a_build_lands_on_the_drop() {
        let plan = arrange(&house()).unwrap();
        let drop_at = 1_000_000.0 + 48.0 * 4.0 * 468.75;
        let build = plan
            .iter()
            .rfind(|p| !p.repeat && start(p) < drop_at)
            .unwrap();
        let entry = named(&build.name).unwrap();
        assert!(entry.sections.contains(&Section::Build), "{}", build.name);
        let ends = start(build) + script_beats(entry) * 468.75;
        assert!(
            (ends - drop_at).abs() < 1e-6,
            "{} ends at the drop",
            build.name
        );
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

    /// **The looks under an R&B track's builds take turns**: rekordbox calls
    /// its verses builds, and four in a row are four looks.
    #[test]
    fn the_looks_under_the_builds_take_turns() {
        let mut map = house();
        map.genre = Some("R&B".into());
        map.sections = (0..4)
            .map(|i| SectionMap {
                kind: "Up".into(),
                beat: f64::from(i) * 128.0,
                beats: Some(128.0),
                energy: Some(0.6),
                transition: None,
            })
            .collect();
        let plan = arrange(&map).unwrap();
        let mut beds: Vec<&str> = plan
            .iter()
            .filter(|p| p.repeat)
            .map(|p| p.name.as_str())
            .collect();
        beds.sort_unstable();
        assert_eq!(beds, ["head-nod", "rnb-sway", "slow-jam", "velvet"]);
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
