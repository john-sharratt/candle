//! The house's looks as the mind writes them (`docs/house_lights.md` §4):
//! `house/looks.yaml`, read like the house's table and refused whole for one
//! fault.
//!
//! ```yaml
//! place: {lat: -12.5, lon: 130.8, tz: Australia/Darwin}
//! night_at: "00:00"
//! faces: [desk]
//! screen: tv
//! brightness: 1.0          # optional: every look's brightness, scaled
//! warmth: 0                # optional: kelvin taken off every white
//! fades: {day: 60, change: 4}   # optional: seconds
//! day:                     # optional
//!   windows: [45, 135]
//!   keep:
//!     kitchen: {white: 4000, level: 0.2}
//! looks:
//!   evening:
//!     desk: {white: 4000, level: 0.35}
//!     dining-table: {white: 2700, level: 0.5}
//!   night:
//!     kitchen: {white: 2700, level: 0.12}
//!   watching:
//!     desk: {white: 4000, level: 0.15}
//!   reading:
//!     lounge: {white: 4000, level: 0.6}
//! ```
//!
//! - **`place`** is where the house is, for the sun (`sun.rs`), and its time
//!   zone, for the house's own clock. It is the mind's alone.
//! - **`night_at`** is the hour the house goes to bed, on its own clock: the
//!   schedule's `night`.
//! - **`faces`** names the lights that fall on a face — the desks — which are
//!   never warmer than neutral (4000 K), whatever the look or the hour.
//! - **`screen`** is the plan's item the watchers watch: in the watching look
//!   a light aimed across it is off.
//! - **`brightness`**, **`warmth`** and **`fades`** are the defaults the
//!   world's settings override (`settings.rs`).
//! - **`day`** is what the day's look, drawn from the sun, takes from the
//!   house: `windows`, the way each window the sun can shine in through
//!   faces, in degrees clockwise from true north — a house that names one has
//!   the cloud over it read (`cloud.rs`) — and `keep`, the lights held at a
//!   white of their own all day, by role.
//! - **`looks`** names the looks written by hand, each a white and a
//!   brightness per role. A role is what the room's plan calls a light: its
//!   bulb, its spot's id, the item it is aimed at, or its track
//!   ([`super::roles`]). A light a look does not name is off. `evening`,
//!   `night` and `watching` must be written — the modes and the schedule's
//!   first entries name them — and any other may be, for the schedule to
//!   name. `day` and `off` are not written: the day is drawn from the sun
//!   (`day.rs`), and off is every light off.

use std::collections::BTreeMap;

use chrono::{DateTime, Timelike};
use chrono_tz::Tz;
use serde::Deserialize;

use super::settings::{BRIGHTNESS, FADE_CHANGE, FADE_DAY, WARMTH};
use super::target::{Target, NEUTRAL};
use crate::mind::files::MindFiles;

/// Where the looks stand in the mind.
pub const PATH: &str = "house/looks.yaml";

/// The looks the modes and the schedule's first entries name.
pub const NEEDED: [&str; 3] = ["evening", "night", "watching"];

/// The looks no file writes: the day's, drawn from the sun, and off.
pub const DRAWN: [&str; 2] = ["day", "off"];

/// Where the house is.
#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    pub lat: f64,
    pub lon: f64,
    pub tz: Tz,
}

impl Place {
    /// The minute of the house's own day at `unix_ms`: 0 at midnight.
    pub fn minute(&self, unix_ms: f64) -> u32 {
        let at = DateTime::from_timestamp_millis(unix_ms as i64)
            .unwrap_or_default()
            .with_timezone(&self.tz);
        at.hour() * 60 + at.minute()
    }

    /// `unix_ms` on the house's clock, `HH:MM`.
    pub fn clock(&self, unix_ms: f64) -> String {
        let at = DateTime::from_timestamp_millis(unix_ms as i64)
            .unwrap_or_default()
            .with_timezone(&self.tz);
        at.format("%H:%M").to_string()
    }
}

/// What the day's look takes from the house.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Day {
    /// The way each window the sun can shine in through faces, in degrees
    /// clockwise from true north.
    pub windows: Vec<f64>,
    /// The lights held at a white of their own all day, by role.
    pub keep: BTreeMap<String, Target>,
}

/// The house's looks, as the mind writes them.
#[derive(Clone, Debug, PartialEq)]
pub struct Looks {
    pub place: Place,
    /// The minute of the day the night begins.
    pub night_at: u32,
    pub faces: Vec<String>,
    pub screen: Option<String>,
    /// Every look's brightness, scaled.
    pub brightness: f64,
    /// Kelvin taken off every white: warmer when more.
    pub warmth: i32,
    /// Seconds a look fades as the day moves it.
    pub fade_day: f64,
    /// Seconds a look fades when the mode or the schedule changes it.
    pub fade_change: f64,
    pub day: Day,
    /// Each look written by hand, by name: each light's white by role.
    pub looks: BTreeMap<String, BTreeMap<String, Target>>,
}

impl Looks {
    /// Whether `name` is a look the house can show: one written, the day's
    /// or off.
    pub fn knows(&self, name: &str) -> bool {
        self.looks.contains_key(name) || DRAWN.contains(&name)
    }

    /// Every look the house can show, by name.
    pub fn names(&self) -> Vec<String> {
        DRAWN
            .iter()
            .map(|s| s.to_string())
            .chain(self.looks.keys().cloned())
            .collect()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    place: PlaceFile,
    night_at: String,
    #[serde(default)]
    faces: Vec<String>,
    #[serde(default)]
    screen: Option<String>,
    #[serde(default)]
    brightness: Option<f64>,
    #[serde(default)]
    warmth: Option<i32>,
    #[serde(default)]
    fades: Option<FadesFile>,
    #[serde(default)]
    day: DayFile,
    #[serde(default)]
    looks: BTreeMap<String, BTreeMap<String, TargetFile>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlaceFile {
    lat: f64,
    lon: f64,
    tz: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FadesFile {
    #[serde(default)]
    day: Option<f64>,
    #[serde(default)]
    change: Option<f64>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct DayFile {
    #[serde(default)]
    windows: Vec<f64>,
    #[serde(default)]
    keep: BTreeMap<String, TargetFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetFile {
    white: f64,
    level: f64,
}

/// `HH:MM` as the minute of the day.
pub fn minute_of(s: &str) -> Option<u32> {
    let (h, m) = s.trim().split_once(':')?;
    let (h, m): (u32, u32) = (h.parse().ok()?, m.parse().ok()?);
    (h < 24 && m < 60).then_some(h * 60 + m)
}

/// The minute of the day as `HH:MM`.
pub fn hhmm(minute: u32) -> String {
    format!("{:02}:{:02}", minute / 60, minute % 60)
}

/// Whether `name` is written as a look's name is: lower case letters, digits
/// and dashes, a letter first.
pub fn is_name(name: &str) -> bool {
    name.chars().next().is_some_and(|c| c.is_ascii_lowercase())
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

/// Look `name`'s whites by role, checked; one that falls on `faces` is
/// refused warmer than neutral.
fn whites(
    file: &str,
    name: &str,
    roles: BTreeMap<String, TargetFile>,
    faces: &[String],
) -> Result<BTreeMap<String, Target>, String> {
    let mut out = BTreeMap::new();
    for (role, t) in roles {
        if !(2200.0..=6500.0).contains(&t.white) {
            return Err(format!(
                "{file}: {name}'s `{role}` is no white: kelvin from 2200 to 6500"
            ));
        }
        if !(0.0..=1.0).contains(&t.level) {
            return Err(format!(
                "{file}: {name}'s `{role}` is no brightness: a number from 0 to 1"
            ));
        }
        let target = Target::new(t.white, t.level);
        if faces.contains(&role) && target.kelvin < NEUTRAL && !target.is_off() {
            return Err(format!(
                "{file}: {name}'s `{role}` falls on faces, and {} K is warmer than the \
                 {NEUTRAL} K a face is lit at",
                target.kelvin
            ));
        }
        out.insert(role, target);
    }
    Ok(out)
}

/// Parse and check the looks, whole.
pub fn parse(file: &str, yaml: &str) -> Result<Looks, String> {
    let f: File = serde_yaml::from_str(yaml).map_err(|e| format!("{file}: {e}"))?;
    let PlaceFile { lat, lon, tz } = f.place;
    if !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
        return Err(format!(
            "{file}: the place {lat}, {lon} is no latitude and longitude"
        ));
    }
    let tz: Tz = tz
        .parse()
        .map_err(|_| format!("{file}: `{tz}` is no time zone: `Area/City`"))?;
    let night_at = minute_of(&f.night_at)
        .ok_or_else(|| format!("{file}: night_at `{}` is no hour: `HH:MM`", f.night_at))?;
    let brightness = f.brightness.unwrap_or(1.0);
    BRIGHTNESS
        .check(brightness)
        .map_err(|e| format!("{file}: {e}"))?;
    let warmth = f.warmth.unwrap_or(0);
    WARMTH
        .check(f64::from(warmth))
        .map_err(|e| format!("{file}: {e}"))?;
    let fades = f.fades.unwrap_or(FadesFile {
        day: None,
        change: None,
    });
    let fade_day = fades.day.unwrap_or(60.0);
    FADE_DAY
        .check(fade_day)
        .map_err(|e| format!("{file}: {e}"))?;
    let fade_change = fades.change.unwrap_or(4.0);
    FADE_CHANGE
        .check(fade_change)
        .map_err(|e| format!("{file}: {e}"))?;
    if let Some(w) = f
        .day
        .windows
        .iter()
        .find(|w| !(0.0..360.0).contains(*w))
    {
        return Err(format!(
            "{file}: the day's window {w} faces no way: degrees from true north, 0 to 360"
        ));
    }
    let day = Day {
        windows: f.day.windows,
        keep: whites(file, "day", f.day.keep, &f.faces)?,
    };
    let mut looks = BTreeMap::new();
    for (name, roles) in f.looks {
        if DRAWN.contains(&name.as_str()) {
            return Err(format!(
                "{file}: `{name}` is not written: the day is drawn from the sun and off is \
                 every light off"
            ));
        }
        if !is_name(&name) {
            return Err(format!(
                "{file}: `{name}` is no look's name: lower case letters, digits and dashes"
            ));
        }
        let roles = whites(file, &name, roles, &f.faces)?;
        looks.insert(name, roles);
    }
    if let Some(missing) = NEEDED.into_iter().find(|w| !looks.contains_key(*w)) {
        return Err(format!(
            "{file}: the {missing} look is not written: the modes need evening, night and \
             watching"
        ));
    }
    Ok(Looks {
        place: Place { lat, lon, tz },
        night_at,
        faces: f.faces,
        screen: f.screen.filter(|s| !s.trim().is_empty()),
        brightness,
        warmth,
        fade_day,
        fade_change,
        day,
        looks,
    })
}

/// The house's looks — `None` for a mind that writes none.
pub fn load(mind: &MindFiles) -> Result<Option<Looks>, String> {
    match mind.read(PATH) {
        Some(text) => parse(PATH, &text).map(Some),
        None if mind.is_file(PATH) => Err(format!("{PATH} is not UTF-8")),
        None => Ok(None),
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Made-up looks for a made-up house.
    pub const LOOKS: &str = "\
place: {lat: -12.5, lon: 130.8, tz: Australia/Darwin}
night_at: \"23:30\"
faces: [desk]
screen: tv
looks:
  evening:
    desk: {white: 4000, level: 0.35}
    dining-table: {white: 2700, level: 0.5}
    lounge: {white: 2700, level: 0.2}
  night:
    kitchen: {white: 2700, level: 0.12}
  watching:
    desk: {white: 4000, level: 0.15}
    lounge: {white: 2700, level: 0.4}
  reading:
    lounge: {white: 4000, level: 0.6}
";

    /// **The looks read as the house, its night, its faces, its screen, its
    /// defaults and each look's whites by role.**
    #[test]
    fn the_looks_read() {
        let l = parse("looks.yaml", LOOKS).unwrap();
        assert_eq!((l.place.lat, l.place.lon), (-12.5, 130.8));
        assert_eq!(l.place.tz, chrono_tz::Australia::Darwin);
        assert_eq!(l.night_at, 23 * 60 + 30);
        assert_eq!(l.faces, ["desk"]);
        assert_eq!(l.screen.as_deref(), Some("tv"));
        assert_eq!(
            (l.brightness, l.warmth, l.fade_day, l.fade_change),
            (1.0, 0, 60.0, 4.0),
            "the defaults when none are written"
        );
        assert_eq!(
            l.looks["evening"]["dining-table"],
            Target {
                kelvin: 2700,
                level: 50
            }
        );
        assert_eq!(l.looks["night"].len(), 1);
        assert_eq!(
            l.names(),
            ["day", "off", "evening", "night", "reading", "watching"]
        );
        assert!(l.knows("reading") && l.knows("day") && !l.knows("disco"));
        let tuned = parse(
            "f",
            &LOOKS.replace(
                "screen: tv\n",
                "screen: tv\nbrightness: 0.8\nwarmth: 200\nfades: {day: 90}\n",
            ),
        )
        .unwrap();
        assert_eq!(
            (
                tuned.brightness,
                tuned.warmth,
                tuned.fade_day,
                tuned.fade_change
            ),
            (0.8, 200, 90.0, 4.0)
        );
    }

    /// **The day's windows and kept lights read**, and are refused for a
    /// window that faces no way or a face kept warm.
    #[test]
    fn the_days_part_reads() {
        assert_eq!(parse("f", LOOKS).unwrap().day, Day::default());
        let with = |day: &str| parse("f", &format!("{LOOKS}day: {day}\n"));
        let l = with("{windows: [45, 135], keep: {kitchen: {white: 4000, level: 0.2}}}").unwrap();
        assert_eq!(l.day.windows, [45.0, 135.0]);
        assert_eq!(
            l.day.keep["kitchen"],
            Target {
                kelvin: 4000,
                level: 20
            }
        );
        assert_eq!(
            with("{windows: [400]}").unwrap_err(),
            "f: the day's window 400 faces no way: degrees from true north, 0 to 360"
        );
        assert_eq!(
            with("{keep: {desk: {white: 2700, level: 0.2}}}").unwrap_err(),
            "f: day's `desk` falls on faces, and 2700 K is warmer than the 4000 K a face is \
             lit at"
        );
    }

    /// **The house's minute is its own clock's**: Darwin is 9½ hours ahead
    /// of UTC, with no summer time.
    #[test]
    fn the_minute_is_the_houses_own() {
        let l = parse("looks.yaml", LOOKS).unwrap();
        // 2024-01-01 14:30 UTC is midnight in Darwin.
        assert_eq!(l.place.minute(1_704_119_400_000.0), 0);
        assert_eq!(l.place.minute(1_704_119_400_000.0 + 90.0 * 60_000.0), 90);
        assert_eq!(
            l.place.clock(1_704_119_400_000.0 + 90.0 * 60_000.0),
            "01:30"
        );
        assert_eq!(
            (hhmm(0), hhmm(23 * 60 + 5)),
            ("00:00".into(), "23:05".into())
        );
    }

    /// **The looks are refused whole for one fault, naming it.**
    #[test]
    fn wrong_looks_are_refused() {
        let fault = |from: &str, to: &str| parse("f", &LOOKS.replace(from, to)).unwrap_err();
        assert_eq!(
            fault("lat: -12.5", "lat: -120"),
            "f: the place -120, 130.8 is no latitude and longitude"
        );
        assert_eq!(
            fault("Australia/Darwin", "Darwin"),
            "f: `Darwin` is no time zone: `Area/City`"
        );
        assert_eq!(
            fault("\"23:30\"", "\"late\""),
            "f: night_at `late` is no hour: `HH:MM`"
        );
        assert_eq!(
            fault("  reading:\n", "  day:\n"),
            "f: `day` is not written: the day is drawn from the sun and off is every light off"
        );
        assert_eq!(
            fault("  reading:\n", "  Reading Nook:\n"),
            "f: `Reading Nook` is no look's name: lower case letters, digits and dashes"
        );
        assert_eq!(
            fault("white: 2700, level: 0.5", "white: 1800, level: 0.5"),
            "f: evening's `dining-table` is no white: kelvin from 2200 to 6500"
        );
        assert_eq!(
            fault("level: 0.5", "level: 5"),
            "f: evening's `dining-table` is no brightness: a number from 0 to 1"
        );
        assert_eq!(
            fault(
                "desk: {white: 4000, level: 0.35}",
                "desk: {white: 2700, level: 0.35}"
            ),
            "f: evening's `desk` falls on faces, and 2700 K is warmer than the 4000 K a face \
             is lit at"
        );
        assert_eq!(
            fault("screen: tv\n", "screen: tv\nbrightness: 3\n"),
            "f: brightness 3 is out of its range: 0.2 to 2"
        );
        assert_eq!(
            fault("screen: tv\n", "screen: tv\nfades: {change: 120}\n"),
            "f: fade_change 120 is out of its range: 0 to 60"
        );
        let no_watching = LOOKS.split("  watching:").next().unwrap();
        assert_eq!(
            parse("f", no_watching).unwrap_err(),
            "f: the watching look is not written: the modes need evening, night and watching"
        );
        assert!(parse("f", &format!("{LOOKS}colour: red\n")).is_err());
    }
}
