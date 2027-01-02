//! The lights' schedule, the world's (`docs/house_lights.md` §4.7): what the
//! lights do through the day, every day, so a mind or a person changes it
//! through the lights terminal rather than the mind's files.
//!
//! An entry fires at a time on its days and does one thing:
//!
//! | Field | Takes |
//! |---|---|
//! | `id` | its name: lower case letters, digits, `-` and `_` |
//! | `at` | `HH:MM`; `sunrise` or `sunset`, `+N` or `-N` minutes from it; or `night`, the house's bedtime |
//! | `days` | `every`, `weekdays`, `weekends`, or days by name: `mon,wed,fri` |
//! | `look` | a look from then on: one `looks.yaml` writes, `day` or `off` |
//! | `over` | with a look: the minutes before then it comes in over ([`super::ramp`]) |
//! | `script` + `minutes` | a library script played for that long, the look in force after |
//!
//! The look in force is the latest look entry fired before now, over the
//! week, so a weekday's morning entry reaches back to Friday's on a Monday
//! before dawn. Times are the house's own clock, its zone's summer time and
//! all; a time a clock change skips is the hour after.

use std::collections::BTreeMap;
use std::fmt;

use chrono::{DateTime, Datelike, Duration, NaiveDate, TimeZone};
use effector_bridge::show::library::named;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::draw::Look;
use super::ramp::Ramp;
use super::sun::rise_and_set;
use super::table::{hhmm, minute_of, Looks, Place};

/// The furthest an entry may stand from the sunrise or sunset it is set by.
pub const MAX_OFFSET: i32 = 720;
/// The longest a scheduled script plays.
pub const MAX_MINUTES: u32 = 480;
/// The longest a look comes in over, in minutes.
pub const MAX_OVER: u32 = 180;

/// When an entry fires in its day.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    /// The minute of the day.
    Clock(u32),
    /// Minutes from the sunrise.
    Sunrise(i32),
    /// Minutes from the sunset.
    Sunset(i32),
    /// The house's bedtime: the settings' `night_at`, else the file's.
    Night,
}

impl At {
    pub fn parse(s: &str) -> Result<At, String> {
        let t = s.trim().to_ascii_lowercase();
        let bad = || {
            format!(
                "`{s}` is no time: `HH:MM`, `sunrise` or `sunset` (and `+N` or `-N` minutes), or \
                 `night`"
            )
        };
        if t == "night" {
            return Ok(At::Night);
        }
        for (word, sun) in [
            ("sunrise", At::Sunrise as fn(i32) -> At),
            ("sunset", At::Sunset),
        ] {
            if let Some(rest) = t.strip_prefix(word) {
                let rest = rest.trim().replace(' ', "");
                let offset = match rest.as_str() {
                    "" => 0,
                    r if r.starts_with('+') || r.starts_with('-') => {
                        r.parse::<i32>().map_err(|_| bad())?
                    }
                    _ => return Err(bad()),
                };
                if offset.abs() > MAX_OFFSET {
                    return Err(format!(
                        "`{s}` is too far from the {word}: {MAX_OFFSET} minutes at most"
                    ));
                }
                return Ok(sun(offset));
            }
        }
        minute_of(&t).map(At::Clock).ok_or_else(bad)
    }
}

impl fmt::Display for At {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sun = |f: &mut fmt::Formatter<'_>, word: &str, o: i32| match o {
            0 => write!(f, "{word}"),
            o => write!(f, "{word}{o:+}"),
        };
        match *self {
            At::Clock(m) => write!(f, "{}", hhmm(m)),
            At::Sunrise(o) => sun(f, "sunrise", o),
            At::Sunset(o) => sun(f, "sunset", o),
            At::Night => write!(f, "night"),
        }
    }
}

impl Serialize for At {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for At {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<At, D::Error> {
        let s = String::deserialize(d)?;
        At::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// The days of the week by name, Monday first.
pub const DAY_NAMES: [&str; 7] = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];

/// The days of the week written out, Monday first.
const FULL_NAMES: [&str; 7] = [
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
];

/// The days an entry fires on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Days {
    Every,
    Weekdays,
    Weekends,
    /// Days by number, Monday 0, in order.
    On(Vec<u8>),
}

impl Days {
    pub fn parse(s: &str) -> Result<Days, String> {
        let t = s.trim().to_ascii_lowercase();
        match t.as_str() {
            "every" | "daily" | "every day" => return Ok(Days::Every),
            "weekdays" => return Ok(Days::Weekdays),
            "weekends" => return Ok(Days::Weekends),
            _ => {}
        }
        let mut days = Vec::new();
        for word in t.split(|c: char| c == ',' || c.is_whitespace()) {
            if word.is_empty() {
                continue;
            }
            let d = (0..7)
                .find(|&i| DAY_NAMES[i] == word || FULL_NAMES[i] == word)
                .ok_or_else(|| {
                    format!(
                        "`{word}` is no day: every, weekdays, weekends, or days by name: \
                         mon,tue,wed,thu,fri,sat,sun"
                    )
                })?;
            days.push(d as u8);
        }
        if days.is_empty() {
            return Err(format!(
                "`{s}` names no days: every, weekdays, weekends, or days by name: mon,wed,fri"
            ));
        }
        days.sort_unstable();
        days.dedup();
        Ok(Days::On(days))
    }

    /// Whether it fires on the day `d` from Monday.
    pub fn includes(&self, d: u8) -> bool {
        match self {
            Days::Every => true,
            Days::Weekdays => d < 5,
            Days::Weekends => d >= 5,
            Days::On(ds) => ds.contains(&d),
        }
    }
}

impl fmt::Display for Days {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Days::Every => write!(f, "every"),
            Days::Weekdays => write!(f, "weekdays"),
            Days::Weekends => write!(f, "weekends"),
            Days::On(ds) => {
                let names: Vec<&str> = ds.iter().map(|d| DAY_NAMES[*d as usize]).collect();
                write!(f, "{}", names.join(","))
            }
        }
    }
}

impl Serialize for Days {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Days {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Days, D::Error> {
        let s = String::deserialize(d)?;
        Days::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// What an entry does when it fires.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "does", rename_all = "snake_case")]
pub enum Does {
    /// The look from then on, come in over the `over` minutes before.
    Look {
        look: String,
        #[serde(default)]
        over: u32,
    },
    /// A library script for `minutes`, then the look in force.
    Script { script: String, minutes: u32 },
}

/// One entry of the schedule.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    pub id: String,
    pub at: At,
    pub days: Days,
    #[serde(flatten)]
    pub does: Does,
}

/// Whether `id` is written as an entry's is.
pub fn is_id(id: &str) -> bool {
    (1..=32).contains(&id.len())
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
}

fn text(args: &Map<String, Value>, key: &str) -> Option<String> {
    let s = match args.get(key)? {
        Value::String(s) => s.trim().to_string(),
        Value::Number(n) => n.to_string(),
        _ => return None,
    };
    (!s.is_empty()).then_some(s)
}

impl Entry {
    /// The entry `args` give, checked against the looks the house can show
    /// and the library's scripts; refused, naming the fault, when wrong.
    pub fn from_args(args: &Map<String, Value>, looks: &Looks) -> Result<Entry, String> {
        let id = text(args, "id")
            .ok_or("Give the entry an id: `evening`, `weekend-morning`.")?
            .to_ascii_lowercase();
        if !is_id(&id) {
            return Err(format!(
                "`{id}` is no id: up to 32 lower case letters, digits, `-` and `_`"
            ));
        }
        let at = At::parse(&text(args, "at").ok_or("Say when it fires: `at`.")?)?;
        let days = match text(args, "days") {
            Some(d) => Days::parse(&d)?,
            None => Days::Every,
        };
        let does = match (text(args, "look"), text(args, "script")) {
            (Some(look), None) => {
                let look = look.to_ascii_lowercase();
                if !looks.knows(&look) {
                    return Err(format!(
                        "There is no look called {look}: {}.",
                        looks.names().join(", ")
                    ));
                }
                let over = match text(args, "over") {
                    None => 0,
                    Some(m) => m
                        .parse::<u32>()
                        .ok()
                        .filter(|m| *m <= MAX_OVER)
                        .ok_or_else(|| {
                            format!("`{m}` is no time to come in over: 0 to {MAX_OVER} minutes")
                        })?,
                };
                Does::Look { look, over }
            }
            (None, Some(_)) if args.get("over").is_some_and(|v| !v.is_null()) => {
                return Err("`over` is how long a look comes in: a script has none.".into())
            }
            (None, Some(script)) => {
                let e = named(&script).ok_or_else(|| {
                    format!("There is no script called {script}: `lights_library` lists them.")
                })?;
                let minutes = text(args, "minutes")
                    .and_then(|m| m.parse::<u32>().ok())
                    .filter(|m| (1..=MAX_MINUTES).contains(m))
                    .ok_or_else(|| {
                        format!("Say how long the script plays: `minutes`, 1 to {MAX_MINUTES}.")
                    })?;
                Does::Script {
                    script: e.name.to_string(),
                    minutes,
                }
            }
            (Some(_), Some(_)) => return Err("Give a look or a script, not both.".into()),
            (None, None) => return Err("Say what it does: a `look`, or a `script`.".into()),
        };
        Ok(Entry { id, at, days, does })
    }

    /// It in a line: `evening: at sunset, every day — the evening look`.
    pub fn line(&self) -> String {
        let days = match &self.days {
            Days::Every => "every day".to_string(),
            d => format!("on {d}"),
        };
        let does = match &self.does {
            Does::Look { look, over: 0 } => format!("the {look} look"),
            Does::Look { look, over } => {
                format!("the {look} look, coming in over the {over} minutes before")
            }
            Does::Script { script, minutes } => {
                format!("the {script} script for {minutes} minutes")
            }
        };
        format!("`{}`: at {}, {days} — {does}", self.id, self.at)
    }
}

/// The schedule a world begins with: today's lights, from the file — the
/// day at sunrise, the evening whole at sunset and coming in over the hour
/// before, the night at the house's bedtime.
pub fn seed() -> Vec<Entry> {
    let look = |id: &str, at: At, over: u32| Entry {
        id: id.into(),
        at,
        days: Days::Every,
        does: Does::Look {
            look: id.into(),
            over,
        },
    };
    vec![
        look("day", At::Sunrise(0), 0),
        look("evening", At::Sunset(0), 60),
        look("night", At::Night, 0),
    ]
}

/// An entry fired at an instant (Unix ms).
#[derive(Clone, Debug, PartialEq)]
pub struct Fire<'a> {
    pub at: f64,
    pub entry: &'a Entry,
}

impl Fire<'_> {
    /// When what it does begins to show: for a look coming in, its minutes
    /// before.
    pub fn begins(&self) -> f64 {
        match self.entry.does {
            Does::Look { over, .. } => self.at - f64::from(over) * 60_000.0,
            Does::Script { .. } => self.at,
        }
    }
}

/// Where the schedule is read: the house, and its bedtime.
#[derive(Clone, Copy, Debug)]
pub struct Clock<'a> {
    pub place: &'a Place,
    pub night_at: u32,
}

impl Clock<'_> {
    /// The house's date at `ms`.
    pub fn date(&self, ms: f64) -> NaiveDate {
        DateTime::from_timestamp_millis(ms as i64)
            .unwrap_or_default()
            .with_timezone(&self.place.tz)
            .date_naive()
    }

    /// The instant of minute `m` of `date` on the house's clock; a minute a
    /// clock change skips is an hour later.
    fn at_minute(&self, date: NaiveDate, m: u32) -> Option<f64> {
        let local = date.and_hms_opt(0, 0, 0)? + Duration::minutes(i64::from(m));
        let tz = &self.place.tz;
        tz.from_local_datetime(&local)
            .earliest()
            .or_else(|| {
                tz.from_local_datetime(&(local + Duration::hours(1)))
                    .earliest()
            })
            .map(|t| t.timestamp_millis() as f64)
    }

    /// Every firing of `entries` on the days `from` to `to` from `now`'s
    /// (0 today, -1 yesterday), in order of their instants.
    pub fn fires<'a>(&self, entries: &'a [Entry], now: f64, from: i64, to: i64) -> Vec<Fire<'a>> {
        let today = self.date(now);
        let mut suns: BTreeMap<NaiveDate, (Option<f64>, Option<f64>)> = BTreeMap::new();
        let mut out = Vec::new();
        for d in from..=to {
            let date = today + Duration::days(d);
            let day = date.weekday().num_days_from_monday() as u8;
            for e in entries.iter().filter(|e| e.days.includes(day)) {
                let at = match e.at {
                    At::Clock(m) => self.at_minute(date, m),
                    At::Night => self.at_minute(date, self.night_at),
                    At::Sunrise(o) | At::Sunset(o) => {
                        let (rise, set) = *suns.entry(date).or_insert_with(|| {
                            self.at_minute(date, 0).map_or((None, None), |midnight| {
                                rise_and_set(self.place.lat, self.place.lon, midnight)
                            })
                        });
                        let sun = if matches!(e.at, At::Sunrise(_)) {
                            rise
                        } else {
                            set
                        };
                        sun.map(|t| t + f64::from(o) * 60_000.0)
                    }
                };
                if let Some(at) = at {
                    out.push(Fire { at, entry: e });
                }
            }
        }
        out.sort_by(|a, b| a.at.total_cmp(&b.at));
        out
    }

    /// The look entry in force at `now`: the latest fired before it over the
    /// week, of the looks `knows` names.
    pub fn in_force<'a>(
        &self,
        entries: &'a [Entry],
        now: f64,
        knows: impl Fn(&str) -> bool,
    ) -> Option<Fire<'a>> {
        self.fires(entries, now, -7, 0)
            .into_iter()
            .rfind(
                |f| f.at <= now && matches!(&f.entry.does, Does::Look { look, .. } if knows(look)),
            )
    }

    /// The look coming in at `now`, of the looks `looks` can show: the next
    /// to fire whose minutes before have begun. None where another look fired
    /// since they did: a look somebody set meanwhile holds until the firing.
    pub fn ramp(&self, entries: &[Entry], looks: &Looks, now: f64) -> Option<Ramp> {
        let coming = self.fires(entries, now, 0, 1).into_iter().find(|f| {
            f.at > now
                && f.begins() <= now
                && matches!(&f.entry.does, Does::Look { look, .. } if looks.knows(look))
        })?;
        let Does::Look { look, .. } = &coming.entry.does else {
            return None;
        };
        let (from, fired) = self.look(entries, looks, now);
        let start = coming.begins();
        if fired.is_some_and(|f| f.at > start) {
            return None;
        }
        Some(Ramp {
            from,
            to: Look::named(look),
            start,
            at: coming.at,
        })
    }

    /// The look the schedule has in force at `now` among the ones `looks`
    /// can show, and the firing that set it; off with none in force.
    pub fn look<'a>(
        &self,
        entries: &'a [Entry],
        looks: &Looks,
        now: f64,
    ) -> (Look, Option<Fire<'a>>) {
        match self.in_force(entries, now, |n| looks.knows(n)) {
            Some(f) => match &f.entry.does {
                Does::Look { look, .. } => (Look::named(look), Some(f)),
                Does::Script { .. } => (Look::Off, None),
            },
            None => (Look::Off, None),
        }
    }

    /// The script entry playing at `now`, and when it ends: the latest begun
    /// whose minutes have not run out.
    pub fn playing<'a>(&self, entries: &'a [Entry], now: f64) -> Option<(Fire<'a>, f64)> {
        self.fires(entries, now, -1, 0)
            .into_iter()
            .filter_map(|f| match f.entry.does {
                Does::Script { minutes, .. } => {
                    let end = f.at + f64::from(minutes) * 60_000.0;
                    (f.at <= now && now < end).then_some((f, end))
                }
                Does::Look { .. } => None,
            })
            .next_back()
    }

    /// The next entry to fire after `now`.
    pub fn next<'a>(&self, entries: &'a [Entry], now: f64) -> Option<Fire<'a>> {
        self.fires(entries, now, 0, 2)
            .into_iter()
            .find(|f| f.at > now)
    }
}

#[cfg(test)]
pub mod tests {
    use serde_json::json;

    use super::super::table::parse;
    use super::super::table::tests::LOOKS;
    use super::*;

    pub fn looks() -> Looks {
        parse("looks.yaml", LOOKS).unwrap()
    }

    /// Unix milliseconds of a time in Darwin (UTC+9:30, no summer time) on
    /// 2024-01-15, a Monday, `day` days later.
    pub fn darwin(day: i64, h: u32, m: u32) -> f64 {
        let midnight_utc = 1_705_276_800_000.0;
        midnight_utc + day as f64 * 86_400_000.0 + (f64::from(h * 60 + m) - 570.0) * 60_000.0
    }

    fn args(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    /// **A time reads as a clock, a sunrise or sunset and its offset, or the
    /// night, and is written back the same.**
    #[test]
    fn a_time_reads_and_writes_back() {
        for (written, at) in [
            ("07:30", At::Clock(450)),
            ("sunrise", At::Sunrise(0)),
            ("sunset-30", At::Sunset(-30)),
            ("sunrise+15", At::Sunrise(15)),
            ("night", At::Night),
        ] {
            assert_eq!(At::parse(written), Ok(at));
            assert_eq!(at.to_string(), written);
        }
        assert_eq!(At::parse(" Sunset - 45 "), Ok(At::Sunset(-45)));
        assert_eq!(
            At::parse("dusk"),
            Err(
                "`dusk` is no time: `HH:MM`, `sunrise` or `sunset` (and `+N` or `-N` minutes), \
                 or `night`"
                    .into()
            )
        );
        assert_eq!(
            At::parse("sunset+800"),
            Err("`sunset+800` is too far from the sunset: 720 minutes at most".into())
        );
        assert!(At::parse("25:00").is_err());
    }

    /// **Days read as every day, weekdays, weekends or days by name.**
    #[test]
    fn days_read() {
        assert_eq!(Days::parse("every"), Ok(Days::Every));
        assert_eq!(Days::parse("Weekends"), Ok(Days::Weekends));
        let some = Days::parse("fri, mon,Wednesday,mon").unwrap();
        assert_eq!(some, Days::On(vec![0, 2, 4]));
        assert_eq!(some.to_string(), "mon,wed,fri");
        assert!(some.includes(4) && !some.includes(5));
        assert!(Days::Weekdays.includes(4) && !Days::Weekdays.includes(5));
        assert!(Days::Weekends.includes(6));
        assert_eq!(
            Days::parse("someday"),
            Err(
                "`someday` is no day: every, weekdays, weekends, or days by name: \
                 mon,tue,wed,thu,fri,sat,sun"
                    .into()
            )
        );
        assert!(Days::parse(" , ").is_err());
    }

    /// **An entry is its id, its time, its days and what it does, refused
    /// whole and naming the fault when wrong.**
    #[test]
    fn an_entry_is_checked_whole() {
        let l = looks();
        let e = Entry::from_args(
            &args(json!({"id": "Reading", "at": "20:00", "days": "weekdays", "look": "reading"})),
            &l,
        )
        .unwrap();
        assert_eq!(
            e,
            Entry {
                id: "reading".into(),
                at: At::Clock(1200),
                days: Days::Weekdays,
                does: Does::Look {
                    look: "reading".into(),
                    over: 0
                }
            }
        );
        assert_eq!(
            e.line(),
            "`reading`: at 20:00, on weekdays — the reading look"
        );
        let s = Entry::from_args(
            &args(json!({"id": "fri-glow", "at": "sunset+30", "days": "fri", "script": "glow", "minutes": "90"})),
            &l,
        )
        .unwrap();
        assert_eq!(
            s.line(),
            "`fri-glow`: at sunset+30, on fri — the glow script for 90 minutes"
        );
        let fault = |v: Value| Entry::from_args(&args(v), &l).unwrap_err();
        assert_eq!(
            fault(json!({"at": "20:00", "look": "day"})),
            "Give the entry an id: `evening`, `weekend-morning`."
        );
        assert_eq!(
            fault(json!({"id": "a b", "at": "20:00", "look": "day"})),
            "`a b` is no id: up to 32 lower case letters, digits, `-` and `_`"
        );
        assert_eq!(
            fault(json!({"id": "x", "at": "20:00", "look": "disco"})),
            "There is no look called disco: day, off, evening, night, reading, watching."
        );
        assert_eq!(
            fault(json!({"id": "x", "at": "20:00", "script": "glow"})),
            "Say how long the script plays: `minutes`, 1 to 480."
        );
        assert_eq!(
            fault(json!({"id": "x", "at": "20:00", "script": "nope", "minutes": 5})),
            "There is no script called nope: `lights_library` lists them."
        );
        assert_eq!(
            fault(json!({"id": "x", "at": "20:00", "look": "day", "script": "glow"})),
            "Give a look or a script, not both."
        );
        assert_eq!(
            fault(json!({"id": "x", "at": "20:00"})),
            "Say what it does: a `look`, or a `script`."
        );
    }

    /// **The schedule is kept as JSON**, its times and days as they are
    /// written.
    #[test]
    fn the_schedule_is_its_json() {
        let json = serde_json::to_value(seed()).unwrap();
        assert_eq!(
            json,
            json!([
                {"id": "day", "at": "sunrise", "days": "every", "does": "look", "look": "day", "over": 0},
                {"id": "evening", "at": "sunset", "days": "every", "does": "look", "look": "evening", "over": 60},
                {"id": "night", "at": "night", "days": "every", "does": "look", "look": "night", "over": 0}
            ])
        );
        assert_eq!(serde_json::from_value::<Vec<Entry>>(json).unwrap(), seed());
        let none_said = json!({"id": "night", "at": "night", "days": "every", "does": "look", "look": "night"});
        assert_eq!(
            serde_json::from_value::<Entry>(none_said).unwrap(),
            seed()[2]
        );
    }

    /// **A look comes in over the minutes before it fires**: from the look in
    /// force, beginning an hour before the day's own sunset, whole at it, and
    /// gone from the ramp after it.
    #[test]
    fn a_look_comes_in_before_it_fires() {
        let l = looks();
        let clock = Clock {
            place: &l.place,
            night_at: l.night_at,
        };
        let entries = seed();
        for day in [0, 90, 180] {
            let set = clock
                .fires(&entries, darwin(day, 12, 0), 0, 0)
                .into_iter()
                .find(|f| f.entry.id == "evening")
                .unwrap()
                .at;
            let start = set - 3_600_000.0;
            assert_eq!(clock.ramp(&entries, &l, start - 1.0), None);
            let ramp = Ramp {
                from: Look::Day,
                to: Look::named("evening"),
                start,
                at: set,
            };
            for now in [start, start + 1_800_000.0, set - 1.0] {
                assert_eq!(clock.ramp(&entries, &l, now).as_ref(), Some(&ramp));
            }
            assert_eq!(clock.ramp(&entries, &l, set), None);
            assert_eq!(clock.look(&entries, &l, set).0, Look::named("evening"));
        }
    }

    /// **A look somebody sets while another comes in holds until it fires.**
    #[test]
    fn a_look_set_meanwhile_holds() {
        let l = looks();
        let clock = Clock {
            place: &l.place,
            night_at: l.night_at,
        };
        let mut entries = vec![
            Entry::from_args(
                &args(json!({"id": "day", "at": "06:00", "look": "day"})),
                &l,
            )
            .unwrap(),
            Entry::from_args(
                &args(json!({"id": "evening", "at": "19:00", "look": "evening", "over": 60})),
                &l,
            )
            .unwrap(),
        ];
        let now = darwin(0, 18, 31);
        assert!(clock.ramp(&entries, &l, now).is_some());
        entries.push(
            Entry::from_args(
                &args(json!({"id": "book", "at": "18:30", "look": "reading"})),
                &l,
            )
            .unwrap(),
        );
        assert_eq!(clock.ramp(&entries, &l, now), None);
        assert_eq!(clock.look(&entries, &l, now).0, Look::named("reading"));
        let fired = clock.look(&entries, &l, darwin(0, 19, 0)).0;
        assert_eq!(fired, Look::named("evening"));
    }

    /// **A look that fires after midnight comes in before it.**
    #[test]
    fn a_look_comes_in_across_midnight() {
        let l = looks();
        let clock = Clock {
            place: &l.place,
            night_at: 15,
        };
        let entries = vec![Entry::from_args(
            &args(json!({"id": "night", "at": "night", "look": "night", "over": "30"})),
            &l,
        )
        .unwrap()];
        let r = clock.ramp(&entries, &l, darwin(0, 23, 50)).unwrap();
        assert_eq!((r.start, r.at), (darwin(0, 23, 45), darwin(1, 0, 15)));
    }

    /// **How long a look comes in over is said and checked.**
    #[test]
    fn over_is_checked() {
        let l = looks();
        let of = |v: Value| Entry::from_args(&args(v), &l);
        assert_eq!(
            of(json!({"id": "evening", "at": "sunset", "look": "evening", "over": 60})).unwrap(),
            seed()[1]
        );
        assert_eq!(
            seed()[1].line(),
            "`evening`: at sunset, every day — the evening look, coming in over the 60 minutes \
             before"
        );
        assert_eq!(
            of(json!({"id": "x", "at": "sunset", "look": "evening", "over": 181})),
            Err("`181` is no time to come in over: 0 to 180 minutes".into())
        );
        assert_eq!(
            of(json!({"id": "x", "at": "20:00", "script": "glow", "minutes": 5, "over": 5})),
            Err("`over` is how long a look comes in: a script has none.".into())
        );
    }

    /// **The first schedule is today's lights**: the day while the sun is
    /// up, the evening after it sets, the night from the house's bedtime
    /// until the sun rises.
    #[test]
    fn the_first_schedule_is_todays_lights() {
        let l = looks();
        let clock = Clock {
            place: &l.place,
            night_at: l.night_at,
        };
        let entries = seed();
        let look_at = |t: f64| {
            clock
                .in_force(&entries, t, |n| l.knows(n))
                .map(|f| f.entry.id.clone())
        };
        assert_eq!(look_at(darwin(0, 13, 0)).as_deref(), Some("day"));
        assert_eq!(look_at(darwin(0, 21, 0)).as_deref(), Some("evening"));
        assert_eq!(look_at(darwin(0, 23, 29)).as_deref(), Some("evening"));
        assert_eq!(look_at(darwin(0, 23, 30)).as_deref(), Some("night"));
        assert_eq!(look_at(darwin(1, 3, 0)).as_deref(), Some("night"));
        assert_eq!(look_at(darwin(1, 9, 0)).as_deref(), Some("day"));
        let next = clock.next(&entries, darwin(0, 21, 0)).unwrap();
        assert_eq!(
            (next.entry.id.as_str(), next.at),
            ("night", darwin(0, 23, 30))
        );
        let night_later = Clock {
            night_at: 60,
            ..clock
        };
        assert_eq!(
            night_later
                .in_force(&entries, darwin(0, 23, 45), |n| l.knows(n))
                .unwrap()
                .entry
                .id,
            "evening",
            "the bedtime the settings move"
        );
    }

    /// **An entry fires on its days only**, and the look it set holds over
    /// the days it does not fire: a Monday before dawn is still Friday's.
    #[test]
    fn an_entry_fires_on_its_days() {
        let l = looks();
        let clock = Clock {
            place: &l.place,
            night_at: l.night_at,
        };
        let entries = vec![
            Entry::from_args(
                &args(json!({"id": "work", "at": "08:00", "days": "weekdays", "look": "reading"})),
                &l,
            )
            .unwrap(),
            Entry::from_args(
                &args(json!({"id": "wind-down", "at": "18:00", "days": "fri", "look": "evening"})),
                &l,
            )
            .unwrap(),
        ];
        // 2024-01-15 is a Monday; the 20th a Saturday; the 22nd a Monday.
        let id = |t: f64| {
            clock
                .in_force(&entries, t, |n| l.knows(n))
                .unwrap()
                .entry
                .id
                .clone()
        };
        assert_eq!(id(darwin(0, 9, 0)), "work");
        assert_eq!(id(darwin(5, 12, 0)), "wind-down", "Saturday, from Friday's");
        assert_eq!(id(darwin(7, 7, 0)), "wind-down", "Monday before eight");
        assert_eq!(id(darwin(7, 8, 0)), "work");
    }

    /// **A script plays for its minutes from when it fires**, the latest
    /// begun winning; a look entry is never one.
    #[test]
    fn a_script_plays_for_its_minutes() {
        let l = looks();
        let clock = Clock {
            place: &l.place,
            night_at: l.night_at,
        };
        let entries = vec![Entry::from_args(
            &args(json!({"id": "glow", "at": "20:00", "script": "glow", "minutes": 30})),
            &l,
        )
        .unwrap()];
        assert!(clock.playing(&entries, darwin(0, 19, 59)).is_none());
        let (f, end) = clock.playing(&entries, darwin(0, 20, 10)).unwrap();
        assert_eq!((f.at, end), (darwin(0, 20, 0), darwin(0, 20, 30)));
        assert!(clock.playing(&entries, darwin(0, 20, 30)).is_none());
        assert!(clock
            .in_force(&entries, darwin(0, 20, 10), |_| true)
            .is_none());
        assert_eq!(
            clock.look(&entries, &l, darwin(0, 20, 10)).0,
            Look::Off,
            "nothing in force is off"
        );
    }

    /// **A look the file no longer writes is passed over**, the entry before
    /// it in force instead.
    #[test]
    fn a_look_unknown_is_passed_over() {
        let l = looks();
        let clock = Clock {
            place: &l.place,
            night_at: l.night_at,
        };
        let mut entries = seed();
        entries.push(Entry {
            id: "late".into(),
            at: At::Clock(22 * 60),
            days: Days::Every,
            does: Does::Look {
                look: "gone".into(),
                over: 0,
            },
        });
        let f = clock
            .in_force(&entries, darwin(0, 22, 30), |n| l.knows(n))
            .unwrap();
        assert_eq!(f.entry.id, "evening");
    }
}
