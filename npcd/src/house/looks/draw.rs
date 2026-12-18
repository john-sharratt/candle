//! A look chosen and drawn (`docs/house_lights.md` §4.1, §4.5, §4.7): which
//! look the mode calls for over the schedule's, each light's white in it, and
//! the score the show's machinery plays it as.
//!
//! | Mode | Look |
//! |---|---|
//! | away | off |
//! | asleep | night |
//! | home, or none set yet | the schedule's |
//! | listening | the schedule's, a step warmer and lower |
//! | watching | watching |
//! | party | evening — the show takes the room while the music plays |
//!
//! Three rules hold in every look: the world's settings tune it (brightness
//! scaled, white shifted), a light that falls on a face is never warmer than
//! neutral, and in the watching look a light aimed across the screen is off.
//! A light the house cannot reach is left out and said.

use std::collections::BTreeMap;

use effector_bridge::show::plan::{Fixture, Rect};

use super::day::fill;
use super::glare::crosses;
use super::roles::{any, pick};
use super::settings::Tuned;
use super::sun::elevation;
use super::table::Looks;
use super::target::{Target, NEUTRAL};
use crate::house::Mode;

/// What a look is drawn at: a beat a second, so a fade's beats are seconds.
pub const TEMPO: f64 = 60.0;

/// The look the room is in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Look {
    /// The day's fill, drawn from the sun.
    Day,
    /// A look the file writes, by its name.
    Written(String),
    /// Every light off.
    Off,
}

impl Look {
    /// The look called `name`: `day`, `off`, or one the file writes.
    pub fn named(name: &str) -> Look {
        match name {
            "day" => Look::Day,
            "off" => Look::Off,
            n => Look::Written(n.to_string()),
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Look::Day => "day",
            Look::Written(n) => n,
            Look::Off => "off",
        }
    }
}

/// A look chosen: which, and whether it is a step warmer and lower — the
/// listening mode's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chosen {
    pub look: Look,
    pub softer: bool,
}

impl Chosen {
    /// Its name, as the house says it: `evening`, `listening evening`.
    pub fn name(&self) -> String {
        match self.softer {
            true => format!("listening {}", self.look.name()),
            false => self.look.name().to_string(),
        }
    }
}

/// Whether `mode` follows the schedule: home and listening do, and a house
/// whose mode was never set; away, asleep, watching and a party do not.
pub fn follows_schedule(mode: Option<Mode>) -> bool {
    matches!(mode, None | Some(Mode::Home) | Some(Mode::Listening))
}

/// The look `mode` calls for, the schedule's look being `scheduled`.
pub fn choose(mode: Option<Mode>, scheduled: Look) -> Chosen {
    let plain = |look| Chosen {
        look,
        softer: false,
    };
    match mode {
        Some(Mode::Away) => plain(Look::Off),
        Some(Mode::Asleep) => plain(Look::named("night")),
        Some(Mode::Watching) => plain(Look::named("watching")),
        Some(Mode::Party) => plain(Look::named("evening")),
        Some(Mode::Listening) => Chosen {
            look: scheduled,
            softer: true,
        },
        Some(Mode::Home) | None => plain(scheduled),
    }
}

/// What a look is drawn on.
pub struct Room<'a> {
    pub fixtures: &'a [Fixture],
    pub items: &'a BTreeMap<String, Rect>,
    /// The lights the house can reach, by name.
    pub reached: &'a [String],
}

/// A look drawn on the room.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Drawn {
    pub name: String,
    /// Each light's white, by its name.
    pub targets: BTreeMap<String, Target>,
    /// The lights the look names that the house cannot reach.
    pub unreached: Vec<String>,
}

/// `chosen` drawn on `room` at `now_ms`, tuned by `tuned`; the day lifted
/// when `brighter`.
pub fn draw(
    chosen: &Chosen,
    looks: &Looks,
    tuned: &Tuned,
    room: &Room,
    now_ms: f64,
    brighter: bool,
) -> Drawn {
    let p = &looks.place;
    let sun = elevation(p.lat, p.lon, now_ms);
    let screen = looks.screen.as_ref().and_then(|s| room.items.get(s));
    let watching = chosen.look == Look::named("watching");
    let mut targets = BTreeMap::new();
    let mut unreached = Vec::new();
    for f in room.fixtures {
        if !room.reached.contains(&f.light.name) {
            unreached.push(f.light.name.clone());
            continue;
        }
        let mut t = match &chosen.look {
            Look::Day => fill(f.light.depth, sun, brighter),
            Look::Off => Target::OFF,
            Look::Written(_) if watching && screen.is_some_and(|s| crosses(f, *s)) => Target::OFF,
            Look::Written(name) => looks
                .looks
                .get(name)
                .and_then(|roles| pick(f, roles))
                .copied()
                .unwrap_or(Target::OFF),
        };
        if chosen.softer && !t.is_off() {
            t = Target::new(f64::from(t.kelvin) - 300.0, f64::from(t.level) * 0.0075);
        }
        t = tuned.tune(t);
        if any(f, &looks.faces) && !t.is_off() && t.kelvin < NEUTRAL {
            t.kelvin = NEUTRAL;
        }
        targets.insert(f.light.name.clone(), t);
    }
    Drawn {
        name: chosen.name(),
        targets,
        unreached,
    }
}

/// The score a drawn look plays as: every light its white, held — a light
/// the look leaves dark switched off.
pub fn score(drawn: &Drawn) -> String {
    let layers: Vec<String> = drawn
        .targets
        .iter()
        .map(|(light, t)| t.layer(light))
        .collect();
    format!("tempo {TEMPO}\n4 beats: {}", layers.join(" + "))
}

#[cfg(test)]
pub mod tests {
    use effector_bridge::show::score::parse;

    use super::super::roles::tests::spot;
    use super::super::schedule::tests::{darwin, looks};
    use super::super::settings::Settings;
    use super::*;

    /// A made-up room: a desk light by the glass, a lounge light aimed at
    /// the television, the dining table's light at the far end, a kitchen
    /// light, and a light the house cannot reach.
    pub fn fixtures() -> Vec<Fixture> {
        let mut desk = spot("5", "desk", (285.0, 152.0), Some(120.0));
        desk.light.depth = 0.1;
        let mut tv = spot("2", "lounge", (785.0, 595.0), Some(70.0));
        tv.light.depth = 0.5;
        let mut table = spot("4", "lounge", (770.0, 1208.0), None);
        table.aim_target = Some("dining-table".into());
        table.light.depth = 1.0;
        let mut kitchen = spot("12", "kitchen", (-180.0, 710.0), Some(0.0));
        kitchen.light.depth = 0.6;
        let gone = spot("10", "entrance", (140.0, 1215.0), None);
        vec![desk, tv, table, kitchen, gone]
    }

    pub fn items() -> BTreeMap<String, Rect> {
        BTreeMap::from([(
            "tv".to_string(),
            Rect {
                x: 1050.0,
                y: 230.0,
                w: 44.0,
                h: 320.0,
            },
        )])
    }

    pub fn reached() -> Vec<String> {
        ["wiz_5", "wiz_2", "wiz_4", "wiz_12"]
            .map(String::from)
            .to_vec()
    }

    fn t(kelvin: u16, level: u8) -> Target {
        Target { kelvin, level }
    }

    fn drawn_with(name: &str, softer: bool, at: f64, settings: &Settings) -> Drawn {
        let l = looks();
        let (f, i, r) = (fixtures(), items(), reached());
        let room = Room {
            fixtures: &f,
            items: &i,
            reached: &r,
        };
        let chosen = Chosen {
            look: Look::named(name),
            softer,
        };
        draw(&chosen, &l, &settings.tuned(&l), &room, at, false)
    }

    fn drawn(name: &str, softer: bool, at: f64) -> Drawn {
        drawn_with(name, softer, at, &Settings::default())
    }

    /// **Each mode names its look over the schedule's**: away off, asleep the
    /// night, watching its own, a party the evening; home the schedule's and
    /// listening the schedule's softer.
    #[test]
    fn each_mode_names_its_look() {
        let kind = |m| choose(m, Look::named("reading")).name();
        assert_eq!(kind(Some(Mode::Away)), "off");
        assert_eq!(kind(Some(Mode::Asleep)), "night");
        assert_eq!(kind(Some(Mode::Watching)), "watching");
        assert_eq!(kind(Some(Mode::Party)), "evening");
        assert_eq!(kind(Some(Mode::Home)), "reading");
        assert_eq!(kind(Some(Mode::Listening)), "listening reading");
        assert_eq!(kind(None), "reading");
        let following: Vec<Option<Mode>> = [None]
            .into_iter()
            .chain(Mode::ALL.map(Some))
            .filter(|m| follows_schedule(*m))
            .collect();
        assert_eq!(following, [None, Some(Mode::Home), Some(Mode::Listening)]);
    }

    /// **The evening pools where it is written, the face lit neutral, the
    /// rest off**; the light the house cannot reach is said, not drawn.
    #[test]
    fn the_evening_pools() {
        let d = drawn("evening", false, darwin(0, 21, 0));
        assert_eq!(
            d.targets,
            BTreeMap::from([
                ("wiz_12".to_string(), Target::OFF),
                ("wiz_2".to_string(), t(2700, 20)),
                ("wiz_4".to_string(), t(2700, 50)),
                ("wiz_5".to_string(), t(4000, 35)),
            ])
        );
        assert_eq!(d.unreached, ["wiz_10"]);
    }

    /// **A look the file writes beyond the three is drawn the same way.**
    #[test]
    fn any_written_look_is_drawn() {
        let d = drawn("reading", false, darwin(0, 21, 0));
        assert_eq!(d.targets["wiz_4"], t(4000, 60), "the lounge's track");
        assert_eq!(d.targets["wiz_5"], Target::OFF);
    }

    /// **Listening is a step warmer and lower — but a face is still lit
    /// neutral.**
    #[test]
    fn listening_is_softer_but_faces_stay_neutral() {
        let d = drawn("evening", true, darwin(0, 21, 0));
        assert_eq!(d.name, "listening evening");
        assert_eq!(d.targets["wiz_4"], t(2400, 38));
        assert_eq!(d.targets["wiz_5"], t(4000, 26));
    }

    /// **The settings tune every look** — brightness scaled, white shifted —
    /// and a face is still never warmer than neutral.
    #[test]
    fn the_settings_tune_every_look() {
        let s = Settings {
            brightness: Some(0.5),
            warmth: Some(200),
            ..Settings::default()
        };
        let d = drawn_with("evening", false, darwin(0, 21, 0), &s);
        assert_eq!(d.targets["wiz_4"], t(2500, 25));
        assert_eq!(d.targets["wiz_5"], t(4000, 18));
        assert_eq!(d.targets["wiz_12"], Target::OFF);
    }

    /// **Watching leaves the light aimed across the screen off**, whatever
    /// the look writes for its track.
    #[test]
    fn watching_leaves_the_screen_dark() {
        let d = drawn("watching", false, darwin(0, 21, 0));
        assert_eq!(d.targets["wiz_2"], Target::OFF, "aimed at the TV");
        assert_eq!(d.targets["wiz_4"], t(2700, 40), "the lounge's backlight");
        assert_eq!(d.targets["wiz_5"], t(4000, 15));
    }

    /// **The night is the kitchen alone; off is everything off.**
    #[test]
    fn the_night_is_the_kitchen_alone() {
        let d = drawn("night", false, darwin(1, 2, 0));
        let lit: Vec<&str> = d
            .targets
            .iter()
            .filter(|(_, t)| !t.is_off())
            .map(|(n, _)| n.as_str())
            .collect();
        assert_eq!(lit, ["wiz_12"]);
        assert!(drawn("off", false, 0.0)
            .targets
            .values()
            .all(|t| t.is_off()));
    }

    /// **The day fills away from the glass**: the desk by the glass off, the
    /// far table brightest.
    #[test]
    fn the_day_fills_away_from_the_glass() {
        let d = drawn("day", false, darwin(0, 17, 30));
        assert_eq!(d.targets["wiz_5"].level, 0, "by the glass");
        assert!(d.targets["wiz_4"].level > d.targets["wiz_12"].level);
        assert!(d.targets["wiz_12"].level > 0);
    }

    /// **A look is a score of whites, a light each, held**: the show's
    /// dialect reads it back.
    #[test]
    fn a_look_is_a_score() {
        let d = drawn("evening", false, darwin(0, 21, 0));
        let s = score(&d);
        assert_eq!(
            s,
            "tempo 60\n4 beats: white 2700 @0 on wiz_12 + white 2700 @0.2 on wiz_2 + \
             white 2700 @0.5 on wiz_4 + white 4000 @0.35 on wiz_5"
        );
        let parsed = parse(&s).unwrap();
        assert_eq!((parsed.tempo, parsed.beats()), (60.0, 4.0));
    }
}
