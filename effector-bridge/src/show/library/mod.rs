//! The library (`docs/house_lights.md` §6.9): the scripts the house plays
//! without being written one, each for a section of a song, the energies and
//! genres it suits, and whether it loops. A script's colours are the
//! palette's (`{a}`, `{b}`, `{c}`); its tempo is the track's, prepended when
//! it is played.
//!
//! | Module | |
//! |---|---|
//! | [`catalog`] | the scripts a person or the schedule asks for by name |
//! | [`steady`] | the looks the lights follow music with |

pub mod catalog;
pub mod steady;

use serde::{Deserialize, Serialize};

use super::palette::Palette;
use catalog::ALL;
use steady::{under, STEADY};

/// A section of a song.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Section {
    Intro,
    Verse,
    /// The pre-chorus: the lift into a chorus.
    Pre,
    Chorus,
    /// A dance track's build, rekordbox's `Up`.
    Build,
    Drop,
    /// rekordbox's `Down`: light taken away.
    Breakdown,
    Bridge,
    Outro,
    /// Music with no sections known: what the room is in.
    Ambient,
    /// A voice over the beat.
    Vocal,
    /// A voice with no beat under it.
    Acapella,
    /// Instruments with no beat under them.
    Still,
    /// A drop that is all bass and nothing bright over it.
    Dark,
    /// The song's biggest drop, of those it has.
    Peak,
    /// The first bar of the biggest drop.
    Impact,
    /// The last bar of a phrase that another look follows.
    Fill,
}

impl Section {
    /// A section as a phrase map names it: ours, and rekordbox's (`Up`,
    /// `Down`).
    pub fn parse(s: &str) -> Option<Section> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "intro" => Section::Intro,
            "verse" => Section::Verse,
            "pre" | "pre-chorus" | "prechorus" => Section::Pre,
            "chorus" | "hook" => Section::Chorus,
            "build" | "up" | "buildup" | "build-up" | "riser" => Section::Build,
            "drop" => Section::Drop,
            "breakdown" | "down" | "break" => Section::Breakdown,
            "bridge" => Section::Bridge,
            "outro" => Section::Outro,
            "ambient" => Section::Ambient,
            "vocal" => Section::Vocal,
            "acapella" => Section::Acapella,
            "still" => Section::Still,
            "dark" => Section::Dark,
            "peak" => Section::Peak,
            _ => return None,
        })
    }

    /// How hard a section usually hits, when the feed does not say.
    pub fn energy(self) -> f32 {
        match self {
            Section::Intro => 0.25,
            Section::Verse => 0.45,
            Section::Pre => 0.6,
            Section::Build => 0.7,
            Section::Chorus => 0.75,
            Section::Drop => 0.9,
            Section::Breakdown => 0.25,
            Section::Bridge => 0.5,
            Section::Outro => 0.3,
            Section::Ambient => 0.3,
            Section::Vocal => 0.55,
            Section::Acapella => 0.25,
            Section::Still => 0.25,
            Section::Dark => 0.85,
            Section::Peak | Section::Impact | Section::Fill => 1.0,
        }
    }
}

/// A family of music.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Genre {
    House,
    Techno,
    Trance,
    DrumAndBass,
    Dubstep,
    HipHop,
    Rnb,
    Afro,
    Latin,
    Pop,
    /// Dance pop and big-room EDM: a build, a dark beat and a drop.
    Dance,
    Disco,
}

impl Genre {
    /// A genre as a feed or a tag names it; `None` for one the library has no
    /// scripts for.
    pub fn parse(s: &str) -> Option<Genre> {
        let s = s.trim().to_ascii_lowercase();
        let has = |w: &str| s.contains(w);
        Some(if has("tech house") || has("house") || has("garage") {
            Genre::House
        } else if has("techno") || has("minimal") {
            Genre::Techno
        } else if has("trance") || has("progressive") {
            Genre::Trance
        } else if has("drum") || has("dnb") || has("d&b") || has("jungle") {
            Genre::DrumAndBass
        } else if has("dubstep") || has("bass") || has("halftime") {
            Genre::Dubstep
        } else if has("hip") || has("rap") || has("trap") || has("drill") {
            Genre::HipHop
        } else if has("r&b") || has("rnb") || has("soul") || has("neo") || has("slow jam") {
            Genre::Rnb
        } else if has("afro") || has("amapiano") || has("dancehall") {
            Genre::Afro
        } else if has("reggaeton") || has("latin") || has("dembow") || has("salsa") {
            Genre::Latin
        } else if has("disco") || has("funk") || has("nu-disco") {
            Genre::Disco
        } else if has("pop") {
            Genre::Pop
        } else if has("dance") || has("edm") || has("big room") || has("electro") {
            Genre::Dance
        } else {
            return None;
        })
    }

    /// The tempo a track of the genre usually has, when the feed gives none.
    pub fn tempo(self) -> f64 {
        match self {
            Genre::House => 124.0,
            Genre::Techno => 132.0,
            Genre::Trance => 138.0,
            Genre::DrumAndBass => 174.0,
            Genre::Dubstep => 140.0,
            Genre::HipHop => 92.0,
            Genre::Rnb => 80.0,
            Genre::Afro => 110.0,
            Genre::Latin => 95.0,
            Genre::Pop => 118.0,
            Genre::Dance => 128.0,
            Genre::Disco => 120.0,
        }
    }
}

/// One script of the library.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Entry {
    pub name: &'static str,
    /// What it looks like, in a line.
    pub about: &'static str,
    pub sections: &'static [Section],
    /// The energies it suits, `0..=1`.
    pub energy: (f32, f32),
    /// The genres it is written for; empty for any.
    pub genres: &'static [Genre],
    /// Whether it loops for as long as its section lasts; a once-only script
    /// is placed to end with its section.
    pub repeat: bool,
    /// The script, in the dialect, without its tempo.
    pub text: &'static str,
}

impl Entry {
    /// Its score at `tempo` in `palette`'s colours.
    pub fn score(&self, tempo: f64, palette: Palette) -> String {
        format!("tempo {tempo}\n{}", palette.fill(self.text))
    }


    /// [`Self::score`] over the light that lies under every look the music
    /// plays, going the other way round when `turned`.
    pub fn score_lit(&self, tempo: f64, palette: Palette, turned: bool) -> String {
        let way = if turned { "turned\n" } else { "" };
        format!("tempo {tempo}\n{way}{}", palette.fill(&under(self.text)))
    }

    /// Whether the music may play it as a pattern: it loops, and neither
    /// strobes, blacks the house out, runs the whole colour wheel nor changes
    /// on the sixteenths.
    fn eases(&self) -> bool {
        self.repeat
            && !["strobe", "black", "spectrum", "1/4", "#"]
                .iter()
                .any(|w| self.text.contains(w))
    }

    /// How well it suits a section of `kind` at `energy` in `genre`: `None`
    /// when it is not for that section at all; more is better.
    fn fit(&self, kind: Section, energy: f32, genre: Option<Genre>) -> Option<f32> {
        if !self.sections.contains(&kind) {
            return None;
        }
        let (lo, hi) = self.energy;
        let off = if energy < lo {
            lo - energy
        } else if energy > hi {
            energy - hi
        } else {
            0.0
        };
        let genre_fit = match (genre, self.genres.is_empty()) {
            // Slow R&B keeps to the looks written for it where it has any.
            (Some(Genre::Rnb), true) => 0.5,
            (_, true) => 0.9,
            (Some(g), false) if self.genres.contains(&g) => 1.0,
            _ => 0.0,
        };
        Some(genre_fit - 2.0 * off)
    }
}

/// Every script, by any name it can be asked for.
pub fn all() -> impl Iterator<Item = &'static Entry> {
    STEADY.iter().chain(ALL)
}

/// The pattern for a section of `kind` at `energy` in `genre`: of the best
/// fits, one of those `played` least, by `seed`, and not the one played last
/// when another fits as well — so every look that suits a track comes round
/// before one comes back. `None` when nothing in the library is for that
/// section.
pub fn pattern(
    kind: Section,
    energy: f32,
    genre: Option<Genre>,
    seed: u64,
    played: &[&str],
) -> Option<&'static Entry> {
    let eased = ALL.iter().filter(|e| e.eases());
    pick(eased, kind, energy, genre, seed, played)
}

/// The look the house holds between patterns in a section of `kind`, chosen
/// as [`pattern`] is; for `Impact`, the burst.
pub fn hold(kind: Section, seed: u64, played: &[&str]) -> Option<&'static Entry> {
    pick(STEADY.iter(), kind, kind.energy(), None, seed, played)
}

fn pick(
    of: impl Iterator<Item = &'static Entry>,
    kind: Section,
    energy: f32,
    genre: Option<Genre>,
    seed: u64,
    played: &[&str],
) -> Option<&'static Entry> {
    let fits: Vec<(&'static Entry, f32)> = of
        .filter_map(|e| e.fit(kind, energy, genre).map(|f| (e, f)))
        .collect();
    let best = fits.iter().map(|(_, f)| *f).fold(f32::MIN, f32::max);
    let mut top: Vec<&'static Entry> = fits
        .iter()
        .filter(|(_, f)| *f >= best - 0.15)
        .map(|(e, _)| *e)
        .collect();
    if top.len() > 1 {
        top.retain(|e| Some(&e.name) != played.last());
    }
    let times = |e: &Entry| played.iter().filter(|n| **n == e.name).count();
    let least = top.iter().map(|e| times(e)).min();
    top.retain(|e| Some(times(e)) == least);
    if top.is_empty() {
        return None;
    }
    Some(top[(seed % top.len() as u64) as usize])
}

/// The script called `name`.
pub fn named(name: &str) -> Option<&'static Entry> {
    all().find(|e| e.name.eq_ignore_ascii_case(name.trim()))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::*;
    use crate::proto::wiz::Pilot;
    use crate::show::colour::Glow;
    use crate::show::light::Light;
    use crate::show::palette::{of_key, DEFAULT};
    use crate::show::render::{render, steps, Frame};
    use crate::show::score::{parse, Kind};

    /// The thirteen lights of a room like the house's: four on a lounge
    /// track, four on a desk track, three in a kitchen, two by an entrance,
    /// round the room's middle.
    fn room() -> Vec<Light> {
        let runs = [
            "lounge", "lounge", "lounge", "lounge", "kitchen", "kitchen", "kitchen", "entrance",
            "entrance", "desk", "desk", "desk", "desk",
        ];
        runs.iter()
            .enumerate()
            .map(|(i, run)| Light {
                name: format!("wiz_{i:06}"),
                angle: i as f64 * 360.0 / 13.0,
                depth: (i % 5) as f64 / 4.0,
                run: run.to_string(),
                at: {
                    let (sin, cos) = (i as f64 * TAU / 13.0).sin_cos();
                    [500.0 * sin, -500.0 * cos]
                },
            })
            .collect()
    }

    /// The most changes any one light is asked for in any second of
    /// `frames`, played twice over as a repeating script is.
    fn busiest_second(frames: &[Frame], lights: usize) -> usize {
        let len = frames.last().map_or(0.0, |f| f.at_ms) + frames.get(1).map_or(0.0, |f| f.at_ms);
        let twice: Vec<(f64, &Vec<Option<Pilot>>)> = frames
            .iter()
            .map(|f| (f.at_ms, &f.lights))
            .chain(frames.iter().map(|f| (f.at_ms + len, &f.lights)))
            .collect();
        let mut worst = 0;
        for i in 0..lights {
            let changes: Vec<f64> = twice
                .windows(2)
                .filter(|w| w[0].1[i] != w[1].1[i])
                .map(|w| w[1].0)
                .collect();
            for (k, &t) in changes.iter().enumerate() {
                let within = changes[k..]
                    .iter()
                    .take_while(|&&u| u < t + 1_000.0)
                    .count();
                worst = worst.max(within);
            }
        }
        worst
    }

    /// **Every script of the library reads, draws on a room of thirteen at
    /// every tempo the library plays, in every palette, and never asks a
    /// bulb for more than the 17 changes a second the room's bulbs keep up
    /// with.**
    #[test]
    fn every_script_plays_on_the_room() {
        let lights = room();
        for e in all() {
            for tempo in [70.0, 92.0, 124.0, 140.0, 174.0] {
                for palette in [DEFAULT, of_key(Some("8A")), of_key(Some("3B"))] {
                    let score = parse(&e.score(tempo, palette))
                        .unwrap_or_else(|why| panic!("{}: {why}", e.name));
                    let frames =
                        render(&score, &lights).unwrap_or_else(|why| panic!("{}: {why}", e.name));
                    assert!(!frames.is_empty(), "{}", e.name);
                    let worst = busiest_second(&frames, lights.len());
                    assert!(
                        worst <= 17,
                        "{} at {tempo}: {worst} changes in a second",
                        e.name
                    );
                }
            }
            assert!(e.energy.0 <= e.energy.1, "{}", e.name);
            assert!(!e.sections.is_empty(), "{}", e.name);
        }
    }

    /// **The zones leave the room dark between them**: on every step of a look
    /// made of zones some light is out, over it whole at least a quarter are,
    /// and every light of the room has its turn.
    #[test]
    fn the_zones_leave_the_room_dark_between_them() {
        let lights = room();
        for name in [
            "zone-walk",
            "two-rooms",
            "zones-meet",
            "zone-pockets",
            "crossfire",
            "four-corners",
            "drop-out",
        ] {
            let score = parse(&named(name).unwrap().score(138.0, of_key(Some("8A")))).unwrap();
            let frames = render(&score, &lights).unwrap();
            let lit = |p: &Option<Pilot>| *p != Some(Glow::DARK.pilot());
            let out: usize = frames
                .iter()
                .map(|f| f.lights.iter().filter(|p| !lit(p)).count())
                .sum();
            let all = frames.len() * lights.len();
            assert!(out * 4 >= all, "{name}: {out} of {all} dark");
            for i in 0..lights.len() {
                assert!(frames.iter().any(|f| lit(&f.lights[i])), "{name}: {i}");
            }
        }
    }

    /// **Nothing goes round the room in under two beats or across it in under
    /// one**: drawn on the sixteenths, it would skip the lights it passes.
    #[test]
    fn nothing_outruns_the_room() {
        for e in all() {
            for p in parse(&e.score(128.0, DEFAULT)).unwrap().phrases {
                for l in &p.layers {
                    let (least, takes) = match &l.kind {
                        Kind::Beam { turn, accel, .. } | Kind::Orbit { turn, accel, .. } => {
                            let bars = ((p.beats / 4.0).ceil() - 1.0).max(0.0);
                            (2.0, turn / if *accel { bars.exp2() } else { 1.0 })
                        }
                        Kind::Counter { turn, .. } | Kind::Spectrum { turn } => (2.0, *turn),
                        Kind::Wave { over, .. }
                        | Kind::Ripple { over, .. }
                        | Kind::Tide { over, .. }
                        | Kind::Meet { over, .. } => (1.0, *over),
                        Kind::Chase { every, .. } => (0.25, *every),
                        _ => continue,
                    };
                    assert!(takes >= least, "{}: {takes} beats", e.name);
                }
            }
        }
    }

    /// **Only the biggest drop spins the house fast**: a look that holds
    /// anywhere else takes a bar at least to go round it.
    #[test]
    fn only_the_biggest_drop_spins_fast() {
        for e in all() {
            if !e.repeat || e.sections.contains(&Section::Peak) {
                continue;
            }
            for l in parse(&e.score(128.0, DEFAULT))
                .unwrap()
                .phrases
                .iter()
                .flat_map(|p| &p.layers)
            {
                let turn = match &l.kind {
                    Kind::Beam { turn, .. }
                    | Kind::Orbit { turn, .. }
                    | Kind::Counter { turn, .. }
                    | Kind::Spectrum { turn }
                    | Kind::Half {
                        turn: Some(turn), ..
                    } => *turn,
                    _ => continue,
                };
                assert!(turn >= 4.0, "{}: a turn in {turn} beats", e.name);
            }
        }
    }

    /// **The room never flashes more than four times a second**, whatever
    /// plays at whatever tempo: a flash is most of the house going from dark
    /// to bright.
    #[test]
    fn the_room_flashes_four_times_a_second_at_most() {
        let lights = room();
        for e in all() {
            for tempo in [70.0, 92.0, 128.0, 138.0, 174.0] {
                let score = parse(&e.score(tempo, DEFAULT)).unwrap();
                let drawn = steps(&score, &lights).unwrap();
                let bright: Vec<f64> = drawn
                    .iter()
                    .map(|s| {
                        s.cells.iter().map(|c| c.glow().level()).sum::<f64>() / lights.len() as f64
                    })
                    .collect();
                let ms = 15_000.0 / tempo;
                let mut flashes: Vec<f64> = Vec::new();
                let mut low = true;
                for (k, b) in bright.iter().enumerate() {
                    if low && *b >= 0.75 {
                        flashes.push(k as f64 * ms);
                        low = false;
                    } else if *b <= 0.35 {
                        low = true;
                    }
                }
                for w in flashes.windows(5) {
                    assert!(w[4] - w[0] >= 1_000.0 - 1e-6, "{} at {tempo}", e.name);
                }
            }
        }
    }

    /// **The library covers every section, and every genre has scripts of
    /// its own**, and no two scripts share a name.
    #[test]
    fn the_library_covers_every_section_and_genre() {
        use Section::*;
        for s in [
            Intro, Verse, Pre, Chorus, Build, Drop, Breakdown, Bridge, Outro, Ambient, Vocal,
            Acapella, Still, Dark, Peak, Impact, Fill,
        ] {
            assert!(
                catalog::ALL.iter().any(|e| e.sections.contains(&s)),
                "{s:?}"
            );
        }
        use Genre::*;
        for g in [
            House,
            Techno,
            Trance,
            DrumAndBass,
            Dubstep,
            HipHop,
            Rnb,
            Afro,
            Latin,
            Pop,
            Dance,
            Disco,
        ] {
            assert!(catalog::ALL.iter().any(|e| e.genres.contains(&g)), "{g:?}");
        }
        let mut names: Vec<&str> = all().map(|e| e.name).collect();
        names.sort_unstable();
        let n = names.len();
        names.dedup();
        assert_eq!(names.len(), n, "a name twice");
        assert!(n >= 45, "an extensive library: {n} scripts");
    }

    /// Every look the music plays: the holds, the burst and the patterns.
    fn followed() -> impl Iterator<Item = &'static Entry> {
        STEADY.iter().chain(ALL.iter().filter(|e| e.eases()))
    }

    /// **Following music, no light is ever low, and the kitchen is white**:
    /// on every step of every look every light is over half, and the kitchen's
    /// are at least nine tenths of the way to white, in any key.
    #[test]
    fn a_followed_look_is_bright_and_the_kitchen_white() {
        let lights = room();
        for e in followed() {
            for (key, turned) in [("8A", false), ("3B", true), ("12A", false)] {
                let text = e.score_lit(128.0, of_key(Some(key)), turned);
                let drawn = steps(&parse(&text).unwrap(), &lights).unwrap();
                for (k, s) in drawn.iter().enumerate() {
                    for (l, c) in lights.iter().zip(&s.cells) {
                        let g = c.glow();
                        let white = g.0.into_iter().fold(1.0, f64::min);
                        assert!(g.level() >= 0.5, "{} step {k} {}: {g:?}", e.name, l.run);
                        assert!(
                            l.run != "kitchen" || white >= 0.89,
                            "{} step {k}: {g:?}",
                            e.name
                        );
                    }
                }
            }
        }
    }

    /// **Every section has a hold of one colour, and every loud one has three
    /// patterns at least for any music.**
    #[test]
    fn every_section_has_a_hold_and_a_loud_one_patterns() {
        use Section::*;
        for s in [
            Intro, Verse, Pre, Chorus, Build, Drop, Breakdown, Bridge, Outro, Ambient, Vocal,
            Acapella, Still, Dark, Peak,
        ] {
            let e = hold(s, 1, &[]).unwrap();
            assert!(!e.text.contains("{b}") && !e.text.contains("{c}"), "{}", e.name);
        }
        for s in [Chorus, Drop, Peak] {
            let of: Vec<&str> = ALL
                .iter()
                .filter(|e| e.eases() && e.sections.contains(&s))
                .map(|e| e.name)
                .collect();
            assert!(of.len() >= 3, "{s:?}: {of:?}");
        }
    }

    /// **The seed varies the pick, and every look that suits a section comes
    /// round before one comes back**: an R&B verse has
    /// four of its own.
    #[test]
    fn every_look_comes_round_before_one_comes_back() {
        let picks: std::collections::BTreeSet<&str> = (0..30)
            .map(|s| {
                pattern(Section::Drop, 0.9, Some(Genre::House), s, &[])
                    .unwrap()
                    .name
            })
            .collect();
        assert!(picks.len() > 1, "{picks:?}");
        for seed in 0..10 {
            let mut played: Vec<&str> = Vec::new();
            for i in 0..8 {
                let rnb = Some(Genre::Rnb);
                played.push(
                    pattern(Section::Verse, 0.5, rnb, seed + i, &played)
                        .unwrap()
                        .name,
                );
            }
            let mut first = played[..4].to_vec();
            first.sort_unstable();
            assert_eq!(first, ["head-nod", "rnb-sway", "slow-jam", "velvet"]);
            assert_ne!(played[3], played[4]);
        }
    }

    /// **A section or genre reads as a phrase map or a tag names it.**
    #[test]
    fn sections_and_genres_read() {
        assert_eq!(Section::parse("Up"), Some(Section::Build));
        assert_eq!(Section::parse("down"), Some(Section::Breakdown));
        assert_eq!(Section::parse("Chorus"), Some(Section::Chorus));
        assert_eq!(Section::parse("solo"), None);
        assert_eq!(Genre::parse("Tech House"), Some(Genre::House));
        assert_eq!(Genre::parse("Contemporary R&B"), Some(Genre::Rnb));
        assert_eq!(Genre::parse("Amapiano"), Some(Genre::Afro));
        assert_eq!(Genre::parse("Liquid Drum & Bass"), Some(Genre::DrumAndBass));
        assert_eq!(Genre::parse("dance pop"), Some(Genre::Pop));
        assert_eq!(Genre::parse("dance"), Some(Genre::Dance));
        assert_eq!(Genre::parse("dancehall"), Some(Genre::Afro));
        assert_eq!(Genre::parse("Classical"), None);
        assert_eq!(named("HANDBACK").map(|e| e.name), Some("handback"));
        assert!(named("nothing").is_none());
    }
}
