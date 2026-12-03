//! The party's phases (`docs/zenj_simulation.md` §5): before the party, the
//! party, the wind-down, the end — each judged by its own expectations.

use std::fmt;

use chrono::{DateTime, Local};

/// Where in the night a moment is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Phase {
    /// Before the doors: the room filling, the music warm and low.
    BeforeParty,
    /// The party, to the wind-down.
    DuringParty,
    /// The wind-down to the set's end: the energy falling, never rising.
    WindDown,
    /// The set over: the last track rings out and nothing starts.
    End,
}

impl fmt::Display for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Phase::BeforeParty => "before the party",
            Phase::DuringParty => "the party",
            Phase::WindDown => "the wind-down",
            Phase::End => "the end",
        })
    }
}

/// The night's shape: when the doors open, when the wind-down starts, when
/// the set ends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Party {
    pub doors: DateTime<Local>,
    pub wind_down: DateTime<Local>,
    pub end: DateTime<Local>,
}

impl Party {
    pub fn phase(&self, at: DateTime<Local>) -> Phase {
        if at < self.doors {
            Phase::BeforeParty
        } else if at < self.wind_down {
            Phase::DuringParty
        } else if at < self.end {
            Phase::WindDown
        } else {
            Phase::End
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{NaiveDate, TimeZone};

    fn at(day: u32, h: u32, m: u32) -> DateTime<Local> {
        let d = match day {
            31 => NaiveDate::from_ymd_opt(2026, 12, 31),
            _ => NaiveDate::from_ymd_opt(2027, 1, day),
        };
        Local
            .from_local_datetime(&d.unwrap().and_hms_opt(h, m, 0).unwrap())
            .earliest()
            .unwrap()
    }

    #[test]
    fn a_moment_falls_in_its_phase() {
        let p = Party {
            doors: at(31, 20, 0),
            wind_down: at(1, 1, 30),
            end: at(1, 3, 0),
        };
        assert_eq!(p.phase(at(31, 19, 59)), Phase::BeforeParty);
        assert_eq!(p.phase(at(31, 20, 0)), Phase::DuringParty);
        assert_eq!(p.phase(at(1, 0, 0)), Phase::DuringParty);
        assert_eq!(p.phase(at(1, 1, 30)), Phase::WindDown);
        assert_eq!(p.phase(at(1, 3, 0)), Phase::End);
        assert_eq!(Phase::WindDown.to_string(), "the wind-down");
    }
}
