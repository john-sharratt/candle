//! What the party's television shows (`docs/zenj.md` §8.1): ZenJ's scenes, or
//! the game kept running behind them. The night's hours say which, and an
//! admin may switch it by hand, which stands until the hours next change it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use chrono::{DateTime, Local, NaiveTime, TimeDelta};
use serde::{Deserialize, Serialize};

/// From a time of the day until another, through midnight where the second is
/// the earlier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct Hours {
    pub from: NaiveTime,
    pub until: NaiveTime,
}

impl Hours {
    pub fn hold(&self, at: NaiveTime) -> bool {
        match self.from <= self.until {
            true => (self.from..self.until).contains(&at),
            false => at >= self.from || at < self.until,
        }
    }
}

/// The television switched by hand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Flip {
    /// To the scenes, or to what is behind them.
    pub scenes: bool,
    pub at: DateTime<Local>,
}

/// How long after `at` the clock next says `time`; a day when it says it now.
fn until(at: NaiveTime, time: NaiveTime) -> TimeDelta {
    let ahead = time - at;
    match ahead > TimeDelta::zero() {
        true => ahead,
        false => ahead + TimeDelta::days(1),
    }
}

impl Flip {
    /// Whether it stands at `now`: none of `hours` has begun or ended since.
    /// One made later than `now` is another clock's, a rehearsal's.
    fn stands(&self, hours: &[Hours], now: DateTime<Local>) -> bool {
        let since = now - self.at;
        let next = hours.iter().flat_map(|h| [h.from, h.until]);
        let next = next.map(|t| until(self.at.time(), t)).min();
        since >= TimeDelta::zero() && since < next.unwrap_or(TimeDelta::days(1))
    }
}

#[derive(Default)]
pub struct Shown {
    /// When the scenes are over what is behind them, by the night's clock.
    hours: Vec<Hours>,
    /// Whether the second machine's screens are to be up.
    screens: Arc<AtomicBool>,
    flip: Mutex<Option<Flip>>,
}

impl Shown {
    pub fn new(hours: Vec<Hours>, screens: Arc<AtomicBool>, flip: Option<Flip>) -> Shown {
        Shown {
            hours,
            screens,
            flip: Mutex::new(flip),
        }
    }

    fn flipped(&self) -> MutexGuard<'_, Option<Flip>> {
        self.flip.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Switched by hand, or by nobody.
    pub fn flip(&self, to: Option<Flip>) {
        *self.flipped() = to;
    }

    /// Whether the scenes are on the television at `now`: as it was last
    /// switched, while that stands, and else in their hours while a set has
    /// the screens up.
    pub fn scenes(&self, now: DateTime<Local>) -> bool {
        if let Some(f) = self.flipped().filter(|f| f.stands(&self.hours, now)) {
            return f.scenes;
        }
        self.screens.load(Ordering::SeqCst) && self.hours.iter().any(|h| h.hold(now.time()))
    }
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone;

    use super::*;

    fn t(h: u32, m: u32) -> NaiveTime {
        NaiveTime::from_hms_opt(h, m, 0).unwrap()
    }

    /// The night's: the scenes from eight, the game from eleven for half an
    /// hour, and the scenes again until six.
    fn hours() -> Vec<Hours> {
        let of = |from, until| Hours { from, until };
        vec![of(t(20, 0), t(23, 0)), of(t(23, 30), t(6, 0))]
    }

    fn at(day: u32, h: u32, m: u32) -> DateTime<Local> {
        let d = Local.with_ymd_and_hms(2026, 12, 30, h, m, 0).unwrap();
        d + TimeDelta::days(i64::from(day) - 30)
    }

    fn shown(set: bool) -> Shown {
        Shown::new(hours(), Arc::new(AtomicBool::new(set)), None)
    }

    /// **The hours say what is shown while a set is on**, through midnight,
    /// and with none on it is the game.
    #[test]
    fn the_hours_say_what_is_shown() {
        let s = shown(true);
        for (day, h, m, scenes) in [
            (31, 14, 0, false),
            (31, 19, 59, false),
            (31, 20, 0, true),
            (31, 22, 59, true),
            (31, 23, 0, false),
            (31, 23, 29, false),
            (31, 23, 30, true),
            (32, 0, 5, true),
            (32, 6, 0, false),
        ] {
            assert_eq!(s.scenes(at(day, h, m)), scenes, "{h}:{m}");
        }
        assert!(!shown(false).scenes(at(31, 21, 0)));
    }

    /// **A switch by hand stands until the hours next change it**, whichever
    /// way it was switched, with a set on or none.
    #[test]
    fn a_switch_stands_until_the_next_change() {
        let s = shown(true);
        let to = |scenes, at| s.flip(Some(Flip { scenes, at }));
        to(false, at(31, 21, 0));
        assert!(!s.scenes(at(31, 21, 0)) && !s.scenes(at(31, 22, 59)));
        assert!(!s.scenes(at(31, 23, 10)));
        assert!(s.scenes(at(31, 23, 30)), "the half past eleven's");
        to(true, at(31, 23, 10));
        assert!(s.scenes(at(31, 23, 10)));
        to(false, at(31, 23, 40));
        assert!(!s.scenes(at(32, 1, 0)), "through midnight");
        s.flip(None);
        assert!(s.scenes(at(32, 1, 0)));
        let none = shown(false);
        none.flip(Some(Flip {
            scenes: true,
            at: at(31, 14, 0),
        }));
        assert!(none.scenes(at(31, 15, 0)));
        assert!(!none.scenes(at(31, 20, 0)));
        assert!(!none.scenes(at(31, 13, 0)), "another clock's");
    }
}
