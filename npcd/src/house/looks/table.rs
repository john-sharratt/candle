//! The house's looks as the mind writes them (`docs/house_lights.md` §4):
//! `house/looks.yaml`, read like the house's table and refused whole for one
//! fault.
//!
//! ```yaml
//! place: {lat: -12.5, lon: 130.8, tz: Australia/Darwin}
//! night_at: "00:00"
//! faces: [desk]
//! screen: tv
//! looks:
//!   evening:
//!     desk: {white: 4000, level: 0.35}
//!     dining-table: {white: 2700, level: 0.5}
//!   night:
//!     kitchen: {white: 2700, level: 0.12}
//!   watching:
//!     desk: {white: 2700, level: 0.15}
//! ```
//!
//! - **`place`** is where the house is, for the sun (`sun.rs`), and its time
//!   zone, for the hour the night begins. It is the mind's alone.
//! - **`night_at`** is the hour the house goes to bed, on its own clock.
//! - **`faces`** names the lights that fall on a face — the desks — which are
//!   never warmer than neutral (4000 K), whatever the look or the hour.
//! - **`screen`** is the plan's item the watchers watch: in the watching look
//!   a light aimed across it is off.
//! - **`looks`** gives the three looks written by hand — `evening`, `night`,
//!   `watching` — each a white and a brightness per role. A role is what the
//!   room's plan calls a light: its bulb, its spot's id, the item it is aimed
//!   at, or its track ([`super::roles`]). A light a look does not name is off.
//!   The day is not written: it is drawn from the sun (`day.rs`).

use std::collections::BTreeMap;

use chrono::{DateTime, Timelike};
use chrono_tz::Tz;
use serde::Deserialize;

use super::target::{Target, NEUTRAL};
use crate::mind::files::MindFiles;

/// Where the looks stand in the mind.
pub const PATH: &str = "house/looks.yaml";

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
}

/// A look written by hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Written {
    Evening,
    Night,
    Watching,
}

impl Written {
    pub const ALL: [Written; 3] = [Written::Evening, Written::Night, Written::Watching];

    pub fn name(self) -> &'static str {
        match self {
            Written::Evening => "evening",
            Written::Night => "night",
            Written::Watching => "watching",
        }
    }
}

/// The house's looks, as the mind writes them.
#[derive(Clone, Debug, PartialEq)]
pub struct Looks {
    pub place: Place,
    /// The minute of the day the night begins.
    pub night_at: u32,
    pub faces: Vec<String>,
    pub screen: Option<String>,
    pub looks: BTreeMap<Written, BTreeMap<String, Target>>,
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
struct TargetFile {
    white: f64,
    level: f64,
}

/// `HH:MM` as the minute of the day.
fn minute_of(s: &str) -> Option<u32> {
    let (h, m) = s.trim().split_once(':')?;
    let (h, m): (u32, u32) = (h.parse().ok()?, m.parse().ok()?);
    (h < 24 && m < 60).then_some(h * 60 + m)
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
    let mut looks = BTreeMap::new();
    for (name, roles) in f.looks {
        let written = Written::ALL
            .into_iter()
            .find(|w| w.name() == name)
            .ok_or_else(|| {
                format!(
                    "{file}: `{name}` is no look written by hand: evening, night or watching \
                     (the day is drawn from the sun)"
                )
            })?;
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
            if f.faces.contains(&role) && target.kelvin < NEUTRAL && !target.is_off() {
                return Err(format!(
                    "{file}: {name}'s `{role}` falls on faces, and {} K is warmer than the \
                     {NEUTRAL} K a face is lit at",
                    target.kelvin
                ));
            }
            out.insert(role, target);
        }
        looks.insert(written, out);
    }
    if let Some(missing) = Written::ALL.into_iter().find(|w| !looks.contains_key(w)) {
        return Err(format!(
            "{file}: the {} look is not written: the modes need evening, night and watching",
            missing.name()
        ));
    }
    Ok(Looks {
        place: Place { lat, lon, tz },
        night_at,
        faces: f.faces,
        screen: f.screen.filter(|s| !s.trim().is_empty()),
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
";

    /// **The looks read as the house, its night, its faces, its screen and
    /// each look's whites by role.**
    #[test]
    fn the_looks_read() {
        let l = parse("looks.yaml", LOOKS).unwrap();
        assert_eq!((l.place.lat, l.place.lon), (-12.5, 130.8));
        assert_eq!(l.place.tz, chrono_tz::Australia::Darwin);
        assert_eq!(l.night_at, 23 * 60 + 30);
        assert_eq!(l.faces, ["desk"]);
        assert_eq!(l.screen.as_deref(), Some("tv"));
        assert_eq!(
            l.looks[&Written::Evening]["dining-table"],
            Target {
                kelvin: 2700,
                level: 50
            }
        );
        assert_eq!(l.looks[&Written::Night].len(), 1);
    }

    /// **The house's minute is its own clock's**: Darwin is 9½ hours ahead
    /// of UTC, with no summer time.
    #[test]
    fn the_minute_is_the_houses_own() {
        let l = parse("looks.yaml", LOOKS).unwrap();
        // 2024-01-01 14:30 UTC is midnight in Darwin.
        assert_eq!(l.place.minute(1_704_119_400_000.0), 0);
        assert_eq!(l.place.minute(1_704_119_400_000.0 + 90.0 * 60_000.0), 90);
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
            fault("  night:\n", "  day:\n"),
            "f: `day` is no look written by hand: evening, night or watching (the day is drawn \
             from the sun)"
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
        let no_watching = LOOKS.split("  watching:").next().unwrap();
        assert_eq!(
            parse("f", no_watching).unwrap_err(),
            "f: the watching look is not written: the modes need evening, night and watching"
        );
        assert!(parse("f", &format!("{LOOKS}colour: red\n")).is_err());
    }
}
