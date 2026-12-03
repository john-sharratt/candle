//! The night's volume against the clock, as the stereo's display reads it:
//! `{at: "00:00", db: -20}`. Between points the level moves in a straight
//! line, taken to the receiver's nearest half step; before the first point
//! the plan has not begun, and after the last it holds.

use chrono::{DateTime, Local, NaiveDate};
use effector_bridge::profile::receiver::Level;
use serde::Deserialize;

use crate::brain::curve::night_times;

/// One point as the config writes it: `{at: "00:00", db: -20}`.
#[derive(Debug, Clone, Deserialize)]
pub struct LevelCfg {
    pub at: String,
    /// Decibels as the display shows them: −30 the house's normal, −20 loud.
    pub db: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    points: Vec<(DateTime<Local>, f32)>,
}

impl Plan {
    /// The plan `points` describe for the night starting on `night`.
    pub fn of(night: NaiveDate, points: &[LevelCfg]) -> Result<Plan, String> {
        if points.is_empty() {
            return Err("a volume plan needs at least one point".into());
        }
        let times = night_times(night, points.iter().map(|p| p.at.as_str()))?;
        let top = Level::MAX.db();
        if let Some(p) = points.iter().find(|p| !(-82.0..=top).contains(&p.db)) {
            return Err(format!(
                "{}: a volume is -82 to {top} dB, not {}",
                p.at, p.db
            ));
        }
        Ok(Plan {
            points: times.into_iter().zip(points.iter().map(|p| p.db)).collect(),
        })
    }

    /// When the plan begins.
    pub fn start(&self) -> DateTime<Local> {
        self.points[0].0
    }

    /// The level at `at`, from the plan's start on.
    pub fn level(&self, at: DateTime<Local>) -> Level {
        let (first, last) = (self.points[0], self.points[self.points.len() - 1]);
        if at <= first.0 {
            return Level::of_db(first.1);
        }
        let db = match self.points.windows(2).find(|w| at <= w[1].0) {
            Some(w) => {
                let ((t0, d0), (t1, d1)) = (w[0], w[1]);
                let span = (t1 - t0).num_milliseconds().max(1) as f32;
                let into = (at - t0).num_milliseconds() as f32;
                d0 + (d1 - d0) * (into / span)
            }
            None => last.1,
        };
        Level::of_db(db)
    }

    /// The first point after `at`: where the plan next turns. None past its
    /// last.
    pub fn next_point(&self, at: DateTime<Local>) -> Option<DateTime<Local>> {
        self.points.iter().map(|p| p.0).find(|t| *t > at)
    }
}

#[cfg(test)]
pub mod tests {
    use chrono::TimeZone;

    use super::*;

    pub fn night() -> NaiveDate {
        NaiveDate::from_ymd_opt(2026, 12, 31).unwrap()
    }

    /// `h:m` on the night, or on new year's day when `day` is 1.
    pub fn at(day: u32, h: u32, m: u32) -> DateTime<Local> {
        let d = match day {
            31 => night(),
            _ => NaiveDate::from_ymd_opt(2027, 1, day).unwrap(),
        };
        Local
            .from_local_datetime(&d.and_hms_opt(h, m, 0).unwrap())
            .earliest()
            .unwrap()
    }

    /// The house's plan: −30 at the doors, creeping to −20 by midnight,
    /// held an hour, eased to −40 by two.
    pub fn house() -> Plan {
        let cfg: Vec<LevelCfg> = [
            ("20:00", -30.0),
            ("00:00", -20.0),
            ("01:00", -20.0),
            ("02:00", -40.0),
        ]
        .iter()
        .map(|(at, db)| LevelCfg {
            at: at.to_string(),
            db: *db,
        })
        .collect();
        Plan::of(night(), &cfg).unwrap()
    }

    /// **The plan runs through midnight in half steps**: −30 at the doors,
    /// a straight line to −20 at midnight taken to the nearest half
    /// decibel, held to one, down to −40 by two and held there.
    #[test]
    fn the_plan_runs_through_midnight_in_half_steps() {
        let p = house();
        assert_eq!(p.start(), at(31, 20, 0));
        assert_eq!(p.level(at(31, 19, 0)), Level::of_db(-30.0));
        assert_eq!(p.level(at(31, 20, 0)), Level(0x68));
        assert_eq!(p.level(at(31, 22, 0)), Level::of_db(-25.0));
        // 23:30 is 7/8 of the way: −21.25, its nearest half step −21.0.
        assert_eq!(p.level(at(31, 23, 30)).db(), -21.0);
        assert_eq!(p.level(at(1, 0, 0)), Level(0x7C));
        assert_eq!(p.level(at(1, 0, 40)), Level(0x7C));
        assert_eq!(p.level(at(1, 1, 30)), Level::of_db(-30.0));
        assert_eq!(p.level(at(1, 2, 0)), Level(0x54));
        assert_eq!(p.level(at(1, 5, 0)), Level(0x54));
    }

    #[test]
    fn the_plan_says_where_it_next_turns() {
        let p = house();
        assert_eq!(p.next_point(at(31, 19, 0)), Some(at(31, 20, 0)));
        assert_eq!(p.next_point(at(31, 22, 0)), Some(at(1, 0, 0)));
        assert_eq!(p.next_point(at(1, 0, 0)), Some(at(1, 1, 0)));
        assert_eq!(p.next_point(at(1, 2, 30)), None);
    }

    #[test]
    fn a_bad_plan_is_refused() {
        assert!(Plan::of(night(), &[]).is_err());
        let loud = [LevelCfg {
            at: "20:00".into(),
            db: 30.0,
        }];
        assert_eq!(
            Plan::of(night(), &loud).unwrap_err(),
            "20:00: a volume is -82 to 18 dB, not 30"
        );
    }
}
