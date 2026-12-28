//! The night's volume against the clock, as the stereo's display reads it.
//! The config writes the night's turns (`{at: "00:00", db: -20}`); a plan
//! is made from them when the decks take the stereo, beginning at that
//! moment at the level the decks start on ([`Plan::anchored`]), and made
//! again from wherever a person's hand leaves the volume. Between points
//! the level moves in a straight line, taken to the receiver's nearest half
//! step; after the last it holds.

use chrono::{DateTime, Duration, Local};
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

/// Refuse a level the display cannot show.
fn shown(at: &str, db: f32) -> Result<f32, String> {
    let top = Level::MAX.db();
    match (-82.0..=top).contains(&db) {
        true => Ok(db),
        false => Err(format!("{at}: a volume is -82 to {top} dB, not {db}")),
    }
}

impl Plan {
    /// The turns `points` describe for the night still to come at `now`:
    /// last night's, while its last point is ahead, else tonight's.
    pub fn tonight(now: DateTime<Local>, points: &[LevelCfg]) -> Result<Plan, String> {
        if points.is_empty() {
            return Err("a volume plan needs at least one point".into());
        }
        for p in points {
            shown(&p.at, p.db)?;
        }
        let ats = || points.iter().map(|p| p.at.as_str());
        let today = now.date_naive();
        let yesterday = (now - Duration::days(1)).date_naive();
        let mut times = night_times(yesterday, ats())?;
        if times.last().is_some_and(|last| *last <= now) {
            times = night_times(today, ats())?;
        }
        Ok(Plan {
            points: times.into_iter().zip(points.iter().map(|p| p.db)).collect(),
        })
    }

    /// The plan from `now` at `db`: a straight line from there to each of
    /// this plan's points still ahead.
    pub fn anchored(&self, now: DateTime<Local>, db: f32) -> Result<Plan, String> {
        let at = now.format("%H:%M").to_string();
        let mut points = vec![(now, shown(&at, db)?)];
        points.extend(self.points.iter().copied().filter(|(t, _)| *t > now));
        Ok(Plan { points })
    }

    /// A plan with no turns: `db` from `now` until a hand moves it.
    pub fn level_at(now: DateTime<Local>, db: f32) -> Result<Plan, String> {
        let at = now.format("%H:%M").to_string();
        let points = vec![(now, shown(&at, db)?)];
        Ok(Plan { points })
    }

    /// The level at `at`.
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

    /// The first point after `at` — where the plan heads next — and its
    /// level; none past its last.
    pub fn next(&self, at: DateTime<Local>) -> Option<(DateTime<Local>, f32)> {
        self.points.iter().copied().find(|(t, _)| *t > at)
    }

    /// The plan at `at`, said: its level, and where it heads.
    pub fn line(&self, at: DateTime<Local>) -> String {
        let now = self.level(at).db();
        match self.next(at) {
            Some((t, db)) => format!(
                "the plan is at {now:.1} dB, heading for {db:.1} dB at {}",
                t.format("%H:%M")
            ),
            None => format!("the plan holds at {now:.1} dB"),
        }
    }
}

#[cfg(test)]
pub mod tests {
    use chrono::{NaiveDate, TimeZone};

    use super::*;

    /// `h:m` on new year's eve, or on new year's day when `day` is 1.
    pub fn at(day: u32, h: u32, m: u32) -> DateTime<Local> {
        let d = match day {
            31 => NaiveDate::from_ymd_opt(2026, 12, 31).unwrap(),
            _ => NaiveDate::from_ymd_opt(2027, 1, day).unwrap(),
        };
        Local
            .from_local_datetime(&d.and_hms_opt(h, m, 0).unwrap())
            .earliest()
            .unwrap()
    }

    /// The house's turns: −30 at the doors, creeping to −20 by midnight,
    /// held an hour, eased to −40 by two.
    pub fn house() -> Vec<LevelCfg> {
        [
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
        .collect()
    }

    /// The plan the decks make taking the stereo at `now`, from −30.
    pub fn taken(now: DateTime<Local>) -> Plan {
        Plan::tonight(now, &house())
            .unwrap()
            .anchored(now, -30.0)
            .unwrap()
    }

    /// **The plan runs through midnight in half steps**: −30 from the
    /// doors, a straight line to −20 at midnight taken to the nearest half
    /// decibel, held to one, down to −40 by two and held there.
    #[test]
    fn the_plan_runs_through_midnight_in_half_steps() {
        let p = taken(at(31, 20, 0));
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

    /// **Taken in the afternoon, the plan holds −30 until the doors**, then
    /// runs the night; taken after two in the morning, the night past is
    /// done and the plan runs the night to come.
    #[test]
    fn the_plan_is_the_night_still_to_come() {
        let p = taken(at(31, 15, 0));
        assert_eq!(p.level(at(31, 19, 0)), Level::of_db(-30.0));
        assert_eq!(p.level(at(31, 22, 0)), Level::of_db(-25.0));
        assert_eq!(p.next(at(31, 15, 0)), Some((at(31, 20, 0), -30.0)));

        let p = Plan::tonight(at(1, 3, 0), &house()).unwrap();
        assert_eq!(p.next(at(1, 3, 0)).map(|(_, db)| db), Some(-30.0));
        assert_eq!(
            p.next(at(1, 3, 0))
                .map(|(t, _)| t.format("%d %H:%M").to_string()),
            Some("01 20:00".into())
        );

        let p = taken(at(1, 0, 30));
        assert_eq!(p.level(at(1, 0, 30)), Level::of_db(-30.0));
        assert_eq!(p.next(at(1, 0, 30)), Some((at(1, 1, 0), -20.0)));
    }

    /// **Anchored where a hand left it, the plan runs from there** to the
    /// same turns still ahead.
    #[test]
    fn a_plan_anchored_runs_from_the_anchor() {
        let p = taken(at(31, 20, 0)).anchored(at(31, 22, 0), -35.0).unwrap();
        assert_eq!(p.level(at(31, 22, 0)), Level::of_db(-35.0));
        assert_eq!(p.level(at(31, 23, 0)), Level::of_db(-27.5));
        assert_eq!(p.level(at(1, 0, 0)), Level::of_db(-20.0));
        assert_eq!(
            p.line(at(31, 23, 0)),
            "the plan is at -27.5 dB, heading for -20.0 dB at 00:00"
        );
        assert_eq!(p.line(at(1, 3, 0)), "the plan holds at -40.0 dB");
    }

    #[test]
    fn a_bad_plan_is_refused() {
        assert!(Plan::tonight(at(31, 20, 0), &[]).is_err());
        let loud = [LevelCfg {
            at: "20:00".into(),
            db: 30.0,
        }];
        assert_eq!(
            Plan::tonight(at(31, 20, 0), &loud).unwrap_err(),
            "20:00: a volume is -82 to 18 dB, not 30"
        );
        assert_eq!(
            taken(at(31, 20, 0))
                .anchored(at(31, 21, 0), -90.0)
                .unwrap_err(),
            "21:00: a volume is -82 to 18 dB, not -90"
        );
    }
}
