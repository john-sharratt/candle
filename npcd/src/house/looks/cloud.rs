//! The cloud over the house (`docs/house_lights.md` §4.2), read from
//! Open-Meteo's forecast — free, no account — and kept with the world: what
//! was last read and when the next reading is due. **The service is asked
//! gently**: once every [`EVERY`] while the sun is up, and after a refusal or
//! a silence twice as long each time, up to [`LONGEST`], or as long as the
//! refusal asks. The due time is written before a reading is asked for, so a
//! restart, or the world moving to another member, asks no sooner.
//!
//! What it is told is a latitude and a longitude to a tenth of a degree: the
//! city, and nothing of whose house it is.

use serde::{Deserialize, Serialize};
use serde_json::Value;

const MINUTE: u64 = 60_000;

/// How often the cloud is read (ms): the service's own step.
pub const EVERY: u64 = 15 * MINUTE;

/// The longest wait after refusals (ms).
pub const LONGEST: u64 = 6 * 60 * MINUTE;

/// How long a reading says what the sky is (ms).
pub const HOLDS: u64 = 2 * 60 * MINUTE;

/// A reading: the share of the sky under cloud, and when it was read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reading {
    pub percent: u8,
    /// Unix ms.
    pub at: u64,
}

/// The cloud as the world keeps it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cloud {
    /// The last reading.
    #[serde(default)]
    pub read: Option<Reading>,
    /// When the next may be asked for (Unix ms).
    #[serde(default)]
    pub due: u64,
    /// The readings missed since the last one had.
    #[serde(default)]
    pub missed: u32,
}

impl Cloud {
    /// Take the turn to ask at `now`, if one is due.
    pub fn take_turn(&mut self, now: u64) -> bool {
        let due = now >= self.due;
        if due {
            self.due = now + EVERY;
        }
        due
    }

    /// A reading had at `now`.
    pub fn had(&mut self, percent: u8, now: u64) {
        self.read = Some(Reading { percent, at: now });
        self.missed = 0;
        self.due = now + EVERY;
    }

    /// A reading missed at `now`, the service asking for `wait_ms` when it
    /// said how long.
    pub fn missed(&mut self, now: u64, wait_ms: Option<u64>) {
        self.missed = self.missed.saturating_add(1);
        let doubled = EVERY.saturating_mul(1 << self.missed.min(10));
        self.due = now + doubled.min(LONGEST).max(wait_ms.unwrap_or(0));
    }

    /// The share of the sky under cloud at `now`, 0 to 1, while the last
    /// reading holds.
    pub fn now(&self, now: u64) -> Option<f64> {
        self.read
            .filter(|r| now.saturating_sub(r.at) < HOLDS)
            .map(|r| f64::from(r.percent) / 100.0)
    }
}

/// Where the cloud over `lat`, `lon` is read.
pub fn address(lat: f64, lon: f64) -> String {
    format!(
        "https://api.open-meteo.com/v1/forecast?latitude={lat:.1}&longitude={lon:.1}\
         &current=cloud_cover"
    )
}

/// The percent of the sky under cloud an answer says; `None` for one that
/// says none.
pub fn percent_of(answer: &Value) -> Option<u8> {
    let p = answer.get("current")?.get("cloud_cover")?.as_f64()?;
    (0.0..=100.0).contains(&p).then_some(p.round() as u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// **A turn is taken once every quarter of an hour**, whether or not the
    /// answer ever comes.
    #[test]
    fn a_turn_is_taken_every_quarter_hour() {
        let mut c = Cloud::default();
        assert!(c.take_turn(1_000_000));
        assert!(!c.take_turn(1_000_001));
        assert!(!c.take_turn(1_000_000 + 899_999));
        assert!(c.take_turn(1_000_000 + 900_000));
    }

    /// **Each miss waits twice as long, to six hours**, or as long as the
    /// service asks; a reading begins again.
    #[test]
    fn misses_wait_longer() {
        let mut c = Cloud::default();
        let waits: Vec<u64> = (0..6)
            .map(|_| {
                c.missed(0, None);
                c.due / MINUTE
            })
            .collect();
        assert_eq!(waits, [30, 60, 120, 240, 360, 360]);
        c.missed(0, Some(86_400_000));
        assert_eq!(c.due, 86_400_000);
        c.had(40, 5);
        assert_eq!((c.missed, c.due), (0, 900_005));
    }

    /// **A reading holds two hours**; after it the sky is unread.
    #[test]
    fn a_reading_holds_two_hours() {
        let mut c = Cloud::default();
        assert_eq!(c.now(0), None);
        c.had(75, 1_000);
        assert_eq!(c.now(1_000 + 7_199_999), Some(0.75));
        assert_eq!(c.now(1_000 + 7_200_000), None);
    }

    /// **The service is told the city alone, and its answer read.**
    #[test]
    fn the_answer_is_read() {
        assert_eq!(
            address(-12.4634, 130.8456),
            "https://api.open-meteo.com/v1/forecast?latitude=-12.5&longitude=130.8\
             &current=cloud_cover"
        );
        let said = json!({"current": {"time": "2024-01-15T06:45", "interval": 900,
            "cloud_cover": 11}});
        assert_eq!(percent_of(&said), Some(11));
        assert_eq!(percent_of(&json!({"error": true})), None);
        assert_eq!(percent_of(&json!({"current": {"cloud_cover": 400}})), None);
    }
}
