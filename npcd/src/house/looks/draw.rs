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
//! Three rules hold in every look: the world's settings tune it (white
//! shifted and brightness scaled, but the day's, which the daylight sets), a
//! light that falls on a face is never warmer than
//! neutral, and in the watching look a light aimed across the screen is off.
//! A light the house cannot reach is left out and said.

use std::collections::BTreeMap;

use effector_bridge::show::plan::{Fixture, Rect};

use super::day::{fill, Sky};
use super::glare::crosses;
use super::roles::{any, pick};
use super::settings::Tuned;
use super::sun::sun;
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

/// What a mode does to the look it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Touch {
    /// Shown as it is.
    Plain,
    /// A step warmer and lower: listening.
    Softer,
    /// The lights the `watching` look names no brighter than it writes them,
    /// one aimed across the screen off, and every other as it is.
    Watching,
}

/// A look chosen: which, and what the mode does to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chosen {
    pub look: Look,
    pub touch: Touch,
}

impl Chosen {
    /// Its name, as the house says it: `evening`, `listening evening`.
    pub fn name(&self) -> String {
        match self.touch {
            Touch::Plain => self.look.name().to_string(),
            Touch::Softer => format!("listening {}", self.look.name()),
            Touch::Watching => format!("watching {}", self.look.name()),
        }
    }
}

/// Whether `mode` follows the schedule: home and listening do, and a house
/// whose mode was never set. Watching is lit by the schedule's look too, but
/// no scheduled script plays over it; away, asleep and a party have their own.
pub fn follows_schedule(mode: Option<Mode>) -> bool {
    matches!(mode, None | Some(Mode::Home) | Some(Mode::Listening))
}

/// The look `mode` calls for, the schedule's look being `scheduled`.
pub fn choose(mode: Option<Mode>, scheduled: Look) -> Chosen {
    let plain = |look| Chosen {
        look,
        touch: Touch::Plain,
    };
    match mode {
        Some(Mode::Away) => plain(Look::Off),
        Some(Mode::Asleep) => plain(Look::named("night")),
        Some(Mode::Watching) => Chosen {
            look: scheduled,
            touch: Touch::Watching,
        },
        Some(Mode::Party) => plain(Look::named("evening")),
        Some(Mode::Listening) => Chosen {
            look: scheduled,
            touch: Touch::Softer,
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

/// `chosen` drawn on `room` at `now_ms`, tuned by `tuned`; the day drawn
/// under `sky`.
pub fn draw(
    chosen: &Chosen,
    looks: &Looks,
    tuned: &Tuned,
    room: &Room,
    now_ms: f64,
    sky: Sky,
) -> Drawn {
    let p = &looks.place;
    let sun = sun(p.lat, p.lon, now_ms);
    let tuned = match chosen.look {
        Look::Day => Tuned {
            brightness: 1.0,
            ..*tuned
        },
        _ => *tuned,
    };
    let screen = looks.screen.as_ref().and_then(|s| room.items.get(s));
    let dimmed = looks.looks.get("watching");
    let mut targets = BTreeMap::new();
    let mut unreached = Vec::new();
    for f in room.fixtures {
        if !room.reached.contains(&f.light.name) {
            unreached.push(f.light.name.clone());
            continue;
        }
        let mut t = match &chosen.look {
            Look::Day => pick(f, &looks.day.keep)
                .copied()
                .unwrap_or_else(|| fill(f.light.depth, sun, &looks.day.windows, sky)),
            Look::Off => Target::OFF,

            Look::Written(name) => looks
                .looks
                .get(name)
                .and_then(|roles| pick(f, roles))
                .copied()
                .unwrap_or(Target::OFF),
        };
        if chosen.touch == Touch::Softer && !t.is_off() {
            t = Target::new(f64::from(t.kelvin) - 300.0, f64::from(t.level) * 0.0075);
        }
        t = tuned.tune(t);
        if chosen.touch == Touch::Watching && !t.is_off() {
            // The dimmed levels are what a watcher sees by, so the settings'
            // brightness does not scale them.
            if screen.is_some_and(|s| crosses(f, *s)) {
                t = Target::OFF;
            } else if let Some(low) = dimmed.and_then(|roles| pick(f, roles)) {
                t.level = t.level.min(low.level);
            }
        }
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

    fn drawn_with(name: &str, touch: Touch, at: f64, settings: &Settings) -> Drawn {
        drawn_from(&looks(), name, touch, at, settings, Sky::default())
    }

    fn drawn_from(
        l: &Looks,
        name: &str,
        touch: Touch,
        at: f64,
        settings: &Settings,
        sky: Sky,
    ) -> Drawn {
        let (f, i, r) = (fixtures(), items(), reached());
        let room = Room {
            fixtures: &f,
            items: &i,
            reached: &r,
        };
        let chosen = Chosen {
            look: Look::named(name),
            touch,
        };
        draw(&chosen, l, &settings.tuned(l), &room, at, sky)
    }

    fn drawn(name: &str, touch: Touch, at: f64) -> Drawn {
        drawn_with(name, touch, at, &Settings::default())
    }

    /// **Each mode names its look over the schedule's**: away off, asleep the
    /// night, a party the evening; home the schedule's, listening the
    /// schedule's softer and watching the schedule's dimmed round the screen.
    #[test]
    fn each_mode_names_its_look() {
        let kind = |m| choose(m, Look::named("reading")).name();
        assert_eq!(kind(Some(Mode::Away)), "off");
        assert_eq!(kind(Some(Mode::Asleep)), "night");
        assert_eq!(kind(Some(Mode::Watching)), "watching reading");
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
        let d = drawn("evening", Touch::Plain, darwin(0, 21, 0));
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
        let d = drawn("reading", Touch::Plain, darwin(0, 21, 0));
        assert_eq!(d.targets["wiz_4"], t(4000, 60), "the lounge's track");
        assert_eq!(d.targets["wiz_5"], Target::OFF);
    }

    /// **Listening is a step warmer and lower — but a face is still lit
    /// neutral.**
    #[test]
    fn listening_is_softer_but_faces_stay_neutral() {
        let d = drawn("evening", Touch::Softer, darwin(0, 21, 0));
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
        let d = drawn_with("evening", Touch::Plain, darwin(0, 21, 0), &s);
        assert_eq!(d.targets["wiz_4"], t(2500, 25));
        assert_eq!(d.targets["wiz_5"], t(4000, 18));
        assert_eq!(d.targets["wiz_12"], Target::OFF);
    }

    /// **Watching dims the lights round the screen and leaves the rest of the
    /// house as it was**: a light aimed across the screen off, the ones the
    /// watching look names no brighter than it writes them however bright the
    /// settings make a look, the others the look in force; and it lights
    /// nothing the look leaves off.
    #[test]
    fn watching_dims_round_the_screen_alone() {
        let bright = Settings {
            brightness: Some(2.0),
            ..Settings::default()
        };
        let at = darwin(0, 21, 0);
        let d = drawn_with("evening", Touch::Watching, at, &bright);
        assert_eq!(d.name, "watching evening");
        assert_eq!(d.targets["wiz_2"], Target::OFF, "aimed at the TV");
        assert_eq!(d.targets["wiz_4"], t(2700, 40), "from 100");
        assert_eq!(d.targets["wiz_5"], t(4000, 15), "from 70");
        let night = drawn_with("night", Touch::Watching, at, &bright);
        assert_eq!(night.targets["wiz_12"], t(2700, 24), "as it was");
        assert_eq!(night.targets["wiz_4"], Target::OFF);
    }

    /// **The night is the kitchen alone; off is everything off.**
    #[test]
    fn the_night_is_the_kitchen_alone() {
        let d = drawn("night", Touch::Plain, darwin(1, 2, 0));
        let lit: Vec<&str> = d
            .targets
            .iter()
            .filter(|(_, t)| !t.is_off())
            .map(|(n, _)| n.as_str())
            .collect();
        assert_eq!(lit, ["wiz_12"]);
        assert!(drawn("off", Touch::Plain, 0.0)
            .targets
            .values()
            .all(|t| t.is_off()));
    }

    /// **The day fills away from the glass**: the desk by the glass off, the
    /// far table brightest.
    #[test]
    fn the_day_fills_away_from_the_glass() {
        let d = drawn("day", Touch::Plain, darwin(0, 17, 30));
        assert_eq!(d.targets["wiz_5"].level, 0, "by the glass");
        assert!(d.targets["wiz_4"].level > d.targets["wiz_12"].level);
        assert!(d.targets["wiz_12"].level > 0);
    }

    /// **On a clear late afternoon the sun through the west window puts the
    /// day's lights out but the kept**; the settings' brightness scales
    /// neither the fill nor the kept.
    #[test]
    fn the_sun_in_the_window_leaves_the_kept_alone() {
        let mut l = looks();
        l.day.windows = vec![270.0];
        l.day.keep = BTreeMap::from([("kitchen".to_string(), t(4000, 20))]);
        let bright = Settings {
            brightness: Some(2.0),
            ..Settings::default()
        };
        let at = |h, cloud| {
            let sky = Sky {
                cloud: Some(cloud),
                brighter: false,
            };
            let when = darwin(0, h, 0);
            drawn_from(&l, "day", Touch::Plain, when, &bright, sky).targets
        };
        let clear = at(17, 0.1);
        assert_eq!(clear["wiz_4"].level, 0);
        assert_eq!(clear["wiz_12"], t(4000, 20));
        let morning = at(8, 0.1);
        assert!((20..=45).contains(&morning["wiz_4"].level), "{morning:?}");
        assert_eq!(morning["wiz_12"], t(4000, 20));
        assert!(at(17, 0.9)["wiz_4"].level > 20);
    }

    /// **A look is a score of whites, a light each, held**: the show's
    /// dialect reads it back.
    #[test]
    fn a_look_is_a_score() {
        let d = drawn("evening", Touch::Plain, darwin(0, 21, 0));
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
