//! A look chosen and drawn (`docs/house_lights.md` §4.1, §4.5): which look
//! the mode and the hour call for, each light's white in it, and the score
//! the show's machinery plays it as.
//!
//! | Mode | Look |
//! |---|---|
//! | away | off |
//! | asleep | night |
//! | home, or none set yet | day → evening at sunset → night at the night's hour, until sunrise |
//! | listening | as home, a step warmer and lower |
//! | watching | watching |
//! | party | evening — the show takes the room while the music plays |
//!
//! Two rules hold in every look: a light that falls on a face is never warmer
//! than neutral, and in the watching look a light aimed across the screen is
//! off. A light the house cannot reach is left out and said.

use std::collections::BTreeMap;

use effector_bridge::show::plan::{Fixture, Rect};

use super::day::fill;
use super::glare::crosses;
use super::roles::{any, pick};
use super::sun::{elevation, SET};
use super::table::{Looks, Written};
use super::target::{Target, NEUTRAL};
use crate::house::Mode;

/// What a look is drawn at: a beat a second, so a fade's beats are seconds.
pub const TEMPO: f64 = 60.0;

/// The look the room is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Day,
    Evening,
    Night,
    Watching,
    Off,
}

/// A look chosen: its kind, and whether it is a step warmer and lower — the
/// listening mode's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chosen {
    pub kind: Kind,
    pub softer: bool,
}

impl Chosen {
    /// Its name, as the house says it: `evening`, `listening evening`.
    pub fn name(self) -> String {
        let kind = match self.kind {
            Kind::Day => "day",
            Kind::Evening => "evening",
            Kind::Night => "night",
            Kind::Watching => "watching",
            Kind::Off => "off",
        };
        match self.softer {
            true => format!("listening {kind}"),
            false => kind.to_string(),
        }
    }
}

/// The part of the day at `now_ms`: day while the sun is up; night from the
/// night's hour until noon with the sun down; evening between.
pub fn part_of_day(looks: &Looks, now_ms: f64) -> Kind {
    let p = &looks.place;
    if elevation(p.lat, p.lon, now_ms) > SET {
        return Kind::Day;
    }
    let since = (p.minute(now_ms) + 1440 - looks.night_at) % 1440;
    let until_noon = (12 * 60 + 1440 - looks.night_at) % 1440;
    match since < until_noon {
        true => Kind::Night,
        false => Kind::Evening,
    }
}

/// The look `mode` calls for at `now_ms`.
pub fn choose(mode: Option<Mode>, looks: &Looks, now_ms: f64) -> Chosen {
    let plain = |kind| Chosen {
        kind,
        softer: false,
    };
    match mode {
        Some(Mode::Away) => plain(Kind::Off),
        Some(Mode::Asleep) => plain(Kind::Night),
        Some(Mode::Watching) => plain(Kind::Watching),
        Some(Mode::Party) => plain(Kind::Evening),
        Some(Mode::Listening) => Chosen {
            kind: part_of_day(looks, now_ms),
            softer: true,
        },
        Some(Mode::Home) | None => plain(part_of_day(looks, now_ms)),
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

/// `chosen` drawn on `room` at `now_ms`; the day lifted when `brighter`.
pub fn draw(chosen: Chosen, looks: &Looks, room: &Room, now_ms: f64, brighter: bool) -> Drawn {
    let p = &looks.place;
    let sun = elevation(p.lat, p.lon, now_ms);
    let screen = looks.screen.as_ref().and_then(|s| room.items.get(s));
    let mut targets = BTreeMap::new();
    let mut unreached = Vec::new();
    for f in room.fixtures {
        if !room.reached.contains(&f.light.name) {
            unreached.push(f.light.name.clone());
            continue;
        }
        let written = |w: Written| {
            looks
                .looks
                .get(&w)
                .and_then(|roles| pick(f, roles))
                .copied()
                .unwrap_or(Target::OFF)
        };
        let mut t = match chosen.kind {
            Kind::Day => fill(f.light.depth, sun, brighter),
            Kind::Evening => written(Written::Evening),
            Kind::Night => written(Written::Night),
            Kind::Watching if screen.is_some_and(|s| crosses(f, *s)) => Target::OFF,
            Kind::Watching => written(Written::Watching),
            Kind::Off => Target::OFF,
        };
        if chosen.softer && !t.is_off() {
            t = Target::new(f64::from(t.kelvin) - 300.0, f64::from(t.level) * 0.0075);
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
mod tests {
    use effector_bridge::show::score::parse;

    use super::super::roles::tests::spot;
    use super::super::table::parse as parse_looks;
    use super::super::table::tests::LOOKS;
    use super::*;

    fn looks() -> Looks {
        parse_looks("looks.yaml", LOOKS).unwrap()
    }

    /// Unix milliseconds of a time in Darwin (UTC+9:30), the made-up
    /// house's zone, on 2024-01-15.
    fn darwin(h: u32, m: u32) -> f64 {
        let midnight_utc = 1_705_276_800_000.0;
        midnight_utc + (f64::from(h * 60 + m) - 570.0) * 60_000.0
    }

    /// A made-up room: a desk light by the glass, a lounge light aimed at
    /// the television, the dining table's light at the far end, a kitchen
    /// light, and a light the house cannot reach.
    fn fixtures() -> Vec<Fixture> {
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

    fn items() -> BTreeMap<String, Rect> {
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

    fn reached() -> Vec<String> {
        ["wiz_5", "wiz_2", "wiz_4", "wiz_12"]
            .map(String::from)
            .to_vec()
    }

    fn t(kelvin: u16, level: u8) -> Target {
        Target { kelvin, level }
    }

    fn drawn(kind: Kind, softer: bool, at: f64) -> Drawn {
        let (f, i, r) = (fixtures(), items(), reached());
        let room = Room {
            fixtures: &f,
            items: &i,
            reached: &r,
        };
        draw(Chosen { kind, softer }, &looks(), &room, at, false)
    }

    /// **The hour chooses the part of the day**: day while the sun is up,
    /// evening after it sets, night from the night's hour until morning.
    #[test]
    fn the_hour_chooses_the_part_of_the_day() {
        let l = looks();
        assert_eq!(part_of_day(&l, darwin(13, 0)), Kind::Day);
        assert_eq!(part_of_day(&l, darwin(21, 0)), Kind::Evening);
        assert_eq!(part_of_day(&l, darwin(23, 29)), Kind::Evening);
        assert_eq!(
            part_of_day(&l, darwin(23, 30)),
            Kind::Night,
            "the night's hour"
        );
        assert_eq!(part_of_day(&l, darwin(3, 0)), Kind::Night);
        assert_eq!(part_of_day(&l, darwin(9, 0)), Kind::Day, "the sun is up");
    }

    /// **Each mode names its look**: away off, asleep the night, watching
    /// its own, a party the evening, home and listening the hour's — the
    /// listening one softer.
    #[test]
    fn each_mode_names_its_look() {
        let l = looks();
        let at = darwin(21, 0);
        let kind = |m| choose(Some(m), &l, at);
        assert_eq!(kind(Mode::Away).name(), "off");
        assert_eq!(kind(Mode::Asleep).name(), "night");
        assert_eq!(kind(Mode::Watching).name(), "watching");
        assert_eq!(kind(Mode::Party).name(), "evening");
        assert_eq!(kind(Mode::Home).name(), "evening");
        assert_eq!(kind(Mode::Listening).name(), "listening evening");
        assert_eq!(choose(None, &l, darwin(13, 0)).name(), "day");
    }

    /// **The evening pools where it is written, the face lit neutral, the
    /// rest off**; the light the house cannot reach is said, not drawn.
    #[test]
    fn the_evening_pools() {
        let d = drawn(Kind::Evening, false, darwin(21, 0));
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

    /// **Listening is a step warmer and lower — but a face is still lit
    /// neutral.**
    #[test]
    fn listening_is_softer_but_faces_stay_neutral() {
        let d = drawn(Kind::Evening, true, darwin(21, 0));
        assert_eq!(d.name, "listening evening");
        assert_eq!(d.targets["wiz_4"], t(2400, 38));
        assert_eq!(d.targets["wiz_5"], t(4000, 26));
    }

    /// **Watching leaves the light aimed across the screen off**, whatever
    /// the look writes for its track.
    #[test]
    fn watching_leaves_the_screen_dark() {
        let d = drawn(Kind::Watching, false, darwin(21, 0));
        assert_eq!(d.targets["wiz_2"], Target::OFF, "aimed at the TV");
        assert_eq!(d.targets["wiz_4"], t(2700, 40), "the lounge's backlight");
        assert_eq!(d.targets["wiz_5"], t(4000, 15));
    }

    /// **The night is the kitchen alone; away is everything off.**
    #[test]
    fn the_night_is_the_kitchen_alone() {
        let d = drawn(Kind::Night, false, darwin(2, 0));
        let lit: Vec<&str> = d
            .targets
            .iter()
            .filter(|(_, t)| !t.is_off())
            .map(|(n, _)| n.as_str())
            .collect();
        assert_eq!(lit, ["wiz_12"]);
        assert!(drawn(Kind::Off, false, 0.0)
            .targets
            .values()
            .all(|t| t.is_off()));
    }

    /// **The day fills away from the glass**: the desk by the glass off, the
    /// far table brightest, the face's light never warmer than neutral.
    #[test]
    fn the_day_fills_away_from_the_glass() {
        let d = drawn(Kind::Day, false, darwin(17, 30));
        assert_eq!(d.targets["wiz_5"].level, 0, "by the glass");
        assert!(d.targets["wiz_4"].level > d.targets["wiz_12"].level);
        assert!(d.targets["wiz_12"].level > 0);
    }

    /// **A look is a score of whites, a light each, held**: the show's
    /// dialect reads it back.
    #[test]
    fn a_look_is_a_score() {
        let d = drawn(Kind::Evening, false, darwin(21, 0));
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
