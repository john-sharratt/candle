//! The night's clock (`docs/zenj.md` §5.6): the true time ([`crate::ntp`]), or
//! in a rehearsal that time moved so that the night's own hours pass now.
//! Everything
//! the night reads the time for — the curve, the pace, the doors, midnight,
//! the countdown, the events' times — reads it here; what belongs to the
//! house, the stereo's plan, reads the wall. A restart ends a rehearsal.

use std::sync::{Mutex, MutexGuard};

use chrono::{DateTime, Local, NaiveDateTime, TimeDelta, TimeZone};

use crate::ntp;

/// A rehearsal under way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rehearsal {
    /// How far the night's clock is ahead of the wall's.
    ahead: TimeDelta,
    /// When it began, by the wall.
    began: DateTime<Local>,
}

static REHEARSAL: Mutex<Option<Rehearsal>> = Mutex::new(None);

fn held() -> MutexGuard<'static, Option<Rehearsal>> {
    REHEARSAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The night's time now.
pub fn now() -> DateTime<Local> {
    let wall = ntp::now();
    held().map_or(wall, |r| wall + r.ahead)
}

/// Rehearse from `from`: the night's clock stands there now and runs on.
pub fn rehearse(from: DateTime<Local>) {
    let began = ntp::now();
    *held() = Some(Rehearsal {
        ahead: from - began,
        began,
    });
}

/// How far this clock may be from the one it follows.
const NEAR: TimeDelta = TimeDelta::milliseconds(50);

/// Keep another ZenJ's time, which is `theirs` now: its rehearsal, and its
/// machine's clock where this one's is off.
pub fn follow(theirs: DateTime<Local>) {
    if (theirs - now()).abs() > NEAR {
        rehearse(theirs);
    }
}

impl Rehearsal {
    /// The night's time it began at.
    fn from(&self) -> DateTime<Local> {
        self.began + self.ahead
    }

    /// It begun again at `wall`: the night's clock back where it began.
    fn again(&self, wall: DateTime<Local>) -> Rehearsal {
        Rehearsal {
            ahead: self.from() - wall,
            began: wall,
        }
    }
}

/// The rehearsal under way begun again from the night's time it began at:
/// that time, or none when there is no rehearsal.
pub fn again() -> Option<DateTime<Local>> {
    let mut held = held();
    let r = held.as_mut()?;
    *r = r.again(ntp::now());
    Some(r.from())
}

/// The rehearsal over, the night's clock the wall's again; whether there was
/// one.
pub fn real() -> bool {
    held().take().is_some()
}

/// The rehearsal under way, named by when it began: `rehearsal-1224-2130`.
pub fn rehearsal() -> Option<String> {
    held().map(|r| format!("rehearsal-{}", r.began.format("%m%d-%H%M")))
}

/// The moment of the night that starts `starts` and ends `ends` at which the
/// clock says `hhmm`, or why there is none.
pub fn moment(
    hhmm: &str,
    starts: DateTime<Local>,
    ends: DateTime<Local>,
) -> Result<DateTime<Local>, String> {
    let days = [starts.date_naive(), ends.date_naive()];
    days.iter()
        .filter_map(|d| {
            let t = format!("{d} {}", hhmm.trim());
            let t = NaiveDateTime::parse_from_str(&t, "%Y-%m-%d %H:%M").ok()?;
            Local.from_local_datetime(&t).earliest()
        })
        .find(|t| (starts..ends).contains(t))
        .ok_or_else(|| {
            format!(
                "`{hhmm}` is no time of the night, {} to {}",
                starts.format("%H:%M"),
                ends.format("%H:%M")
            )
        })
}

/// The hour a set begun at `now` rehearses the night from, when the night,
/// from `starts` to `ends`, has not begun and has that hour: a set on an
/// evening before it plays that evening's songs, not its first afternoon's.
pub fn early(
    now: DateTime<Local>,
    starts: DateTime<Local>,
    ends: DateTime<Local>,
) -> Option<String> {
    let hhmm = now.format("%H:%M").to_string();
    (now < starts && moment(&hhmm, starts, ends).is_ok()).then_some(hhmm)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(s: &str) -> DateTime<Local> {
        let t = NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M").unwrap();
        Local.from_local_datetime(&t).earliest().unwrap()
    }

    /// **A rehearsal begun again is back where it began**: set to 20:00 at
    /// 19:00 and begun again at 19:40, it is at 20:00 again, 20 minutes ahead
    /// of the wall.
    #[test]
    fn a_rehearsal_begins_again_from_its_own_start() {
        let r = Rehearsal {
            ahead: TimeDelta::hours(1),
            began: at("2026-12-31 19:00"),
        };
        let again = r.again(at("2026-12-31 19:40"));
        assert_eq!(again.ahead, TimeDelta::minutes(20));
        assert_eq!(again.began, at("2026-12-31 19:40"));
        assert_eq!(again.from(), at("2026-12-31 20:00"));
    }

    /// **A set begun on an evening before the night is at that evening's
    /// hour**: from the night's start on, and at an hour it has not, it is not.
    #[test]
    fn a_set_begun_early_rehearses_its_hour() {
        let (starts, ends) = (at("2026-12-31 14:00"), at("2027-01-01 03:00"));
        let of = |t| early(at(t), starts, ends);
        assert_eq!(of("2026-12-30 21:52"), Some("21:52".into()));
        assert_eq!(of("2026-12-31 01:30"), Some("01:30".into()));
        assert_eq!(of("2026-12-31 11:00"), None);
        assert_eq!(of("2026-12-31 14:00"), None);
        assert_eq!(of("2026-12-31 22:00"), None);
    }

    /// **A time of day is the night's**: 21:30 on the eve, 00:10 on the new
    /// year's morning, and one outside the night is refused.
    #[test]
    fn a_time_of_day_is_the_nights() {
        let (starts, ends) = (at("2026-12-31 14:00"), at("2027-01-01 03:00"));
        let of = |t| moment(t, starts, ends);
        assert_eq!(of("21:30"), Ok(at("2026-12-31 21:30")));
        assert_eq!(of("00:10"), Ok(at("2027-01-01 00:10")));
        assert_eq!(
            of("09:00"),
            Err("`09:00` is no time of the night, 14:00 to 03:00".into())
        );
        assert!(of("soon").is_err());
    }
}
