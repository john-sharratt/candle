//! Scenarios (`docs/house_lights.md` §6.9): short shows that try one idea of
//! the lights each, with no music playing, so a person in the room can say
//! what works. Each says what it is, and what to watch for.

use std::collections::BTreeMap;

use super::arrange::{arrange, Planned, SectionMap, SongMap};
use super::conductor::When;
use super::library::{named, Genre};
use super::palette::of_track;
use super::transition::Transition;

/// One scenario.
#[derive(Debug, Clone, Copy)]
pub struct Scenario {
    pub name: &'static str,
    /// What it stands for.
    pub about: &'static str,
    /// What to watch for.
    pub watch: &'static str,
    parts: &'static [Part],
}

/// One stretch of a scenario: music there is none of, and how it is lit.
#[derive(Debug, Clone, Copy)]
struct Part {
    bpm: f64,
    genre: &'static str,
    key: &'static str,
    play: Play,
}

#[derive(Debug, Clone, Copy)]
enum Play {
    /// These library looks, each for so many beats.
    Looks(&'static [(&'static str, f64)]),
    /// A track of these sections — each its kind, its beats and how hard it
    /// hits — lit as any track is.
    Track(&'static [(&'static str, f64, f32)]),
}

use Play::{Looks, Track};

const fn part(bpm: f64, genre: &'static str, key: &'static str, play: Play) -> Part {
    Part {
        bpm,
        genre,
        key,
        play,
    }
}

/// How many beats one part's colours take to cross the floor over
/// another's.
const CROSSES: f64 = 8.0;

/// Every scenario, in the order they are walked through.
pub const ALL: &[Scenario] = &[
    Scenario {
        name: "lines",
        about: "a groove running light to light down the rows, in house at 124",
        watch: "whether each row reads as one light moving, first against its neighbour, then row after row, then bouncing",
        parts: &[part(124.0, "house", "8A", Looks(&[("line-runner", 32.0), ("cascade", 32.0), ("bounce", 24.0)]))],
    },
    Scenario {
        name: "neighbours",
        about: "lights side by side taking turns, then one dark light walking down lit rows",
        watch: "whether the swap feels on the beat, and whether the moving hole reads as movement",
        parts: &[part(124.0, "house", "3A", Looks(&[("neighbours", 24.0), ("gap-walk", 32.0)]))],
    },
    Scenario {
        name: "spins",
        about: "light going round the whole house, slowed so every light is seen",
        watch: "whether it goes smoothly round the house, and whether it is comfortable to stand in",
        parts: &[part(126.0, "dance", "8B", Looks(&[("spin-pulse", 16.0), ("chase-drop", 16.0), ("vortex", 32.0)]))],
    },
    Scenario {
        name: "builds",
        about: "two ways up to a drop: the rows closing on their middles, then the rows filling up",
        watch: "whether the tension climbs, and whether the dark beat at the end is long enough",
        parts: &[part(128.0, "dance", "5A", Looks(&[("closing-lines", 32.0), ("supernova", 8.0), ("stack-up", 28.0), ("avalanche", 8.0)]))],
    },
    Scenario {
        name: "big-drop",
        about: "one whole big moment in dance music: build, the drop, then the peak and the come-down",
        watch: "the drop landing on its beat, and whether the house after it stays bright and easy on the eye",
        parts: &[part(128.0, "dance", "8A", Track(&[("up", 32.0, 0.8), ("drop", 96.0, 1.0), ("down", 32.0, 0.2)]))],
    },
    Scenario {
        name: "two-drops",
        about: "a house track with two drops: the first held back in colour, the second the big one",
        watch: "whether the second clearly beats the first",
        parts: &[part(124.0, "house", "10A", Track(&[("up", 32.0, 0.7), ("drop", 32.0, 0.8), ("down", 24.0, 0.2), ("up", 32.0, 0.8), ("drop", 64.0, 0.8)]))],
    },
    Scenario {
        name: "rnb",
        about: "slow R&B: warm, low and wide, nothing struck",
        watch: "whether it feels like the start of the evening, and whether it is too dim or too busy",
        parts: &[part(78.0, "r&b", "4A", Track(&[("verse", 32.0, 0.45), ("chorus", 32.0, 0.7)]))],
    },
    Scenario {
        name: "hip-hop",
        about: "hip hop at 94: two bold colours, the snare on two and four, and a beat of nothing",
        watch: "whether two and four land, and whether the stops feel deliberate",
        parts: &[part(94.0, "hip hop", "9A", Looks(&[("backbeat", 16.0), ("boom-bap", 16.0), ("stop-time", 16.0)]))],
    },
    Scenario {
        name: "disco",
        about: "disco at 118: a mirror ball, a lit floor, then piano stabs",
        watch: "whether the glints feel like a mirror ball",
        parts: &[part(118.0, "disco", "8B", Looks(&[("mirror-ball", 32.0), ("dance-floor", 24.0), ("piano-stabs", 16.0)]))],
    },
    Scenario {
        name: "techno",
        about: "techno at 132: red, white and mostly dark, hard edges",
        watch: "whether the dark between is strong rather than empty",
        parts: &[part(132.0, "techno", "1A", Looks(&[("red-room", 32.0), ("piston", 32.0), ("assembly", 32.0)]))],
    },
    Scenario {
        name: "trance",
        about: "trance at 138: a long slow breakdown, the build, then everything opening",
        watch: "whether the slow part holds you, and the release after it",
        parts: &[part(138.0, "trance", "11B", Track(&[("down", 64.0, 0.3), ("up", 32.0, 0.8), ("drop", 64.0, 1.0)]))],
    },
    Scenario {
        name: "song-change",
        about: "one song handing over to the next: warm R&B, then house coming across the room over it",
        watch: "whether the new song's colours are seen travelling across the house",
        parts: &[
            part(100.0, "r&b", "4A", Track(&[("verse", 24.0, 0.5)])),
            part(100.0, "house", "9B", Track(&[("verse", 32.0, 0.6)])),
        ],
    },
];

/// The scenario called `name`.
pub fn scenario(name: &str) -> Option<&'static Scenario> {
    ALL.iter()
        .find(|s| s.name.eq_ignore_ascii_case(name.trim()))
}

impl Scenario {
    /// Its asks, begun at `start` (Unix ms), and when it is over.
    pub fn plan(&self, start: f64) -> Result<(Vec<Planned>, f64), String> {
        let mut at = start;
        let mut out = Vec::new();
        for (n, p) in self.parts.iter().enumerate() {
            let (mut asks, end) = p.plan(self.name, n, at)?;
            if let Some(first) = asks.first_mut() {
                first.transition = match n {
                    0 => Transition::Fade(1.0),
                    _ => Transition::Sweep(CROSSES),
                };
            }
            out.append(&mut asks);
            at = end;
        }
        Ok((out, at))
    }

    /// How long it is, in seconds.
    pub fn seconds(&self) -> f64 {
        self.parts
            .iter()
            .map(|p| p.beats() * 60.0 / p.bpm)
            .sum::<f64>()
    }
}

impl Part {
    fn beats(&self) -> f64 {
        match self.play {
            Looks(looks) => looks.iter().map(|l| l.1).sum(),
            Track(sections) => sections.iter().map(|s| s.1).sum(),
        }
    }

    fn plan(&self, name: &str, n: usize, start: f64) -> Result<(Vec<Planned>, f64), String> {
        let ms_a_beat = 60_000.0 / self.bpm;
        let end = start + self.beats() * ms_a_beat;
        let mut beat = 0.0;
        let asks = match self.play {
            Looks(looks) => {
                let palette = of_track(Some(self.key), Genre::parse(self.genre));
                let mut asks = Vec::new();
                for (look, beats) in looks {
                    let e = named(look).ok_or_else(|| format!("there is no look called {look}"))?;
                    asks.push(Planned {
                        name: e.name.to_string(),
                        score: e.score(self.bpm, palette),
                        when: When::At {
                            ms: start + beat * ms_a_beat,
                        },
                        repeat: e.repeat,
                        transition: Transition::Cut,
                    });
                    beat += beats;
                }
                asks
            }
            Track(sections) => arrange(&SongMap {
                bpm: self.bpm,
                first_beat_ms: start,
                genre: Some(self.genre.to_string()),
                key: Some(self.key.to_string()),
                track: Some(format!("scenario {name} {n}")),
                transitions: BTreeMap::new(),
                sections: sections
                    .iter()
                    .map(|(kind, beats, energy)| {
                        let s = SectionMap {
                            kind: kind.to_string(),
                            beat,
                            beats: Some(*beats),
                            energy: Some(*energy),
                            transition: None,
                            ..SectionMap::default()
                        };
                        beat += beats;
                        s
                    })
                    .collect(),
            })?,
        };
        Ok((asks, end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::library::Entry;
    use crate::show::light::tests::house;
    use crate::show::palette::DEFAULT;
    use crate::show::score::parse;
    use crate::show::timeline::Timeline;

    /// How many beats a library script lasts, once through.
    fn script_beats(e: &Entry) -> f64 {
        parse(&e.score(120.0, DEFAULT)).unwrap().beats()
    }

    /// **Every scenario plays on the house**, in order, inside a minute and a
    /// half, and says what it is and what to watch for.
    #[test]
    fn every_scenario_plays() {
        for s in ALL {
            let (asks, end) = s.plan(1_000.0).unwrap();
            let mut t = Timeline::default();
            let mut last = 0.0;
            for a in &asks {
                let at = t.ask(0.0, a, &house()).unwrap();
                assert!(at >= last && at < end, "{}: {}", s.name, a.name);
                last = at;
            }
            assert!((end - 1_000.0 - s.seconds() * 1_000.0).abs() < 1e-6);
            assert!(
                (15.0..=90.0).contains(&s.seconds()),
                "{}: {}",
                s.name,
                s.seconds()
            );
            assert!(!s.about.is_empty() && !s.watch.is_empty());
        }
    }

    /// **A once-only look is given its whole length**: a build cut short
    /// would lose its dark, one left short would hand the room back.
    #[test]
    fn a_build_is_given_its_length() {
        for s in ALL {
            for p in s.parts {
                let Looks(looks) = p.play else { continue };
                for (look, beats) in looks {
                    let e = named(look).unwrap();
                    assert!(e.repeat || script_beats(e) == *beats, "{look}");
                }
            }
        }
    }

    /// **The big drop falls once, from its first beat.**
    #[test]
    fn the_big_drop_bursts_once() {
        let (asks, _) = scenario("big-drop").unwrap().plan(0.0).unwrap();
        let hits: Vec<When> = asks
            .iter()
            .filter(|a| a.name == "the drop")
            .map(|a| a.when)
            .collect();
        assert_eq!(hits, [When::At { ms: 15_000.0 }]);
    }

    /// **A song change crosses the floor.**
    #[test]
    fn a_song_change_crosses_the_floor() {
        let (asks, _) = scenario("song-change").unwrap().plan(0.0).unwrap();
        let sweeps = asks
            .iter()
            .filter(|a| a.transition == Transition::Sweep(8.0));
        assert_eq!(
            sweeps.map(|a| a.when).collect::<Vec<_>>(),
            [When::At { ms: 14_400.0 }]
        );
    }
}
