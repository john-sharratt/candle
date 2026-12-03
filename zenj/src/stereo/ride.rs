//! What to do to the stereo now, from what it says and the plan: once the
//! plan has begun, switch it on and to its input, once; then step its volume
//! toward the plan's level, a half decibel a move, so the room hears a slow
//! creep and never a jump.
//!
//! A person's hand wins. A volume that is not the one ZenJ last set was
//! turned by someone, and is left alone until the plan next turns (its next
//! point), or for the rest of the night past the plan's last. A stereo put
//! back in standby, or off its input, after ZenJ woke it is left so too.

use std::cmp::Ordering;

use chrono::{DateTime, Local};
use effector_bridge::profile::receiver::{Level, Status};

use super::plan::Plan;

/// One thing done to the stereo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Move {
    PowerOn,
    /// Its input switched to the one the night plays through.
    Input,
    Volume(Level),
}

/// A person's hand on the volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hand {
    /// Nobody's: ZenJ rides it.
    Free,
    /// Left alone until the plan turns at this point.
    Until(DateTime<Local>),
    /// Left alone for the rest of the night.
    Night,
}

pub struct Rider {
    plan: Plan,
    /// The input as a status shows it, `CD`.
    input: String,
    /// Whether ZenJ has switched it on and to its input this run.
    woken: bool,
    /// The level ZenJ last set, as the stereo confirmed it.
    set: Option<Level>,
    hand: Hand,
}

impl Rider {
    pub fn new(plan: Plan, input: String) -> Rider {
        Rider {
            plan,
            input,
            woken: false,
            set: None,
            hand: Hand::Free,
        }
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    pub fn hand(&self) -> Hand {
        self.hand
    }

    /// The move to make at `now`, the stereo saying `s`; none when there is
    /// nothing to do.
    pub fn next(&mut self, now: DateTime<Local>, s: &Status) -> Option<Move> {
        if now < self.plan.start() {
            return None;
        }
        let on = s.on == Some(true);
        let on_input = s
            .input
            .as_deref()
            .is_some_and(|i| i.eq_ignore_ascii_case(&self.input));
        if !self.woken {
            match (on, on_input) {
                (false, _) => return Some(Move::PowerOn),
                (true, false) => return Some(Move::Input),
                (true, true) => self.woken = true,
            }
        }
        if !on {
            return None;
        }
        let read = s.volume?;
        if self.set.is_some_and(|set| set != read) {
            self.hand = match self.plan.next_point(now) {
                Some(t) => Hand::Until(t),
                None => Hand::Night,
            };
            self.set = None;
        }
        match self.hand {
            Hand::Night => return None,
            Hand::Until(t) if now < t => return None,
            _ => self.hand = Hand::Free,
        }
        let target = self.plan.level(now);
        let step = match read.cmp(&target) {
            Ordering::Less => Level(read.0 + 1),
            Ordering::Greater => Level(read.0 - 1),
            Ordering::Equal => {
                self.set = Some(read);
                return None;
            }
        };
        Some(Move::Volume(step))
    }

    /// `m` made, the stereo saying `s` after it.
    pub fn done(&mut self, m: Move, s: &Status) {
        if let Move::Volume(_) = m {
            self.set = s.volume;
        }
    }

    /// The stereo and the plan at `now`, said.
    pub fn line(&self, now: DateTime<Local>, s: &Status) -> String {
        let mut line = s.line("stereo");
        if now < self.plan.start() {
            let begins = self.plan.start().format("%Y-%m-%d %H:%M");
            line.push_str(&format!(" The volume plan begins {begins}."));
            return line;
        }
        let plan = self.plan.level(now).db();
        line.push_str(&match self.hand {
            Hand::Free => format!(" The plan is at {plan:.1} dB."),
            Hand::Until(t) => format!(
                " The plan is at {plan:.1} dB; a hand turned it, so it is left until {}.",
                t.format("%H:%M")
            ),
            Hand::Night => {
                format!(" The plan is at {plan:.1} dB; a hand turned it, so it is left tonight.")
            }
        });
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stereo::plan::tests::{at, house};

    fn stereo(on: bool, input: &str, db: f32) -> Status {
        Status {
            on: Some(on),
            volume: Some(Level::of_db(db)),
            input: Some(input.into()),
            ..Status::default()
        }
    }

    fn rider() -> Rider {
        Rider::new(house(), "CD".into())
    }

    /// **Nothing is done before the plan begins**, whatever the stereo is.
    #[test]
    fn nothing_is_done_before_the_plan_begins() {
        let mut r = rider();
        assert_eq!(r.next(at(31, 19, 59), &stereo(false, "TV", -60.0)), None);
    }

    /// **At the plan's start it is woken once**: on, then to its input, then
    /// its volume stepped a half decibel at a time toward the plan's.
    #[test]
    fn at_the_start_it_is_woken_then_stepped_toward_the_plan() {
        let mut r = rider();
        let now = at(31, 20, 0);
        assert_eq!(
            r.next(now, &stereo(false, "TV", -31.0)),
            Some(Move::PowerOn)
        );
        assert_eq!(r.next(now, &stereo(true, "TV", -31.0)), Some(Move::Input));
        let s = stereo(true, "CD", -31.0);
        assert_eq!(r.next(now, &s), Some(Move::Volume(Level::of_db(-30.5))));
        let s = stereo(true, "CD", -30.5);
        r.done(Move::Volume(Level::of_db(-30.5)), &s);
        assert_eq!(r.next(now, &s), Some(Move::Volume(Level::of_db(-30.0))));
        let s = stereo(true, "CD", -30.0);
        r.done(Move::Volume(Level::of_db(-30.0)), &s);
        assert_eq!(r.next(now, &s), None, "at the plan's level");
        // Louder toward midnight: at 22:00 the plan is −25.
        assert_eq!(
            r.next(at(31, 22, 0), &s),
            Some(Move::Volume(Level::of_db(-29.5)))
        );
    }

    /// **Once woken, standby or another input is left as a person left it.**
    #[test]
    fn a_stereo_put_away_after_waking_is_left() {
        let mut r = rider();
        let now = at(31, 21, 0);
        assert_eq!(r.next(now, &stereo(true, "CD", -27.5)), None);
        assert_eq!(r.next(now, &stereo(false, "CD", -27.5)), None);
        assert_eq!(r.next(now, &stereo(true, "TV", -27.5)), None);
    }

    /// **A hand on the volume wins until the plan next turns**: a level not
    /// the one ZenJ set is left until the next point, then ridden from where
    /// the hand left it; past the plan's last point, for the night.
    #[test]
    fn a_hand_on_the_volume_wins_until_the_plan_turns() {
        let mut r = rider();
        let s = stereo(true, "CD", -25.0);
        assert_eq!(r.next(at(31, 22, 0), &s), None, "at the plan's level");
        let turned = stereo(true, "CD", -35.0);
        assert_eq!(r.next(at(31, 22, 5), &turned), None);
        assert_eq!(r.hand(), Hand::Until(at(1, 0, 0)));
        assert_eq!(r.next(at(31, 23, 59), &turned), None);
        assert_eq!(
            r.next(at(1, 0, 0), &turned),
            Some(Move::Volume(Level::of_db(-34.5)))
        );
        assert_eq!(r.hand(), Hand::Free);

        let mut r = rider();
        let s = stereo(true, "CD", -40.0);
        assert_eq!(r.next(at(1, 2, 30), &s), None);
        let turned = stereo(true, "CD", -36.0);
        assert_eq!(r.next(at(1, 2, 40), &turned), None);
        assert_eq!(r.hand(), Hand::Night);
        assert_eq!(r.next(at(1, 9, 0), &turned), None);
    }

    #[test]
    fn the_line_says_the_stereo_and_the_plan() {
        let mut r = rider();
        let s = stereo(true, "CD", -30.0);
        assert_eq!(
            r.line(at(31, 19, 0), &s),
            "The stereo is on, its source CD, at -30.0 dB. The volume plan begins \
             2026-12-31 20:00."
        );
        assert_eq!(
            r.line(at(31, 22, 0), &s),
            "The stereo is on, its source CD, at -30.0 dB. The plan is at -25.0 dB."
        );
        r.next(at(31, 22, 0), &stereo(true, "CD", -25.0));
        r.next(at(31, 22, 1), &s);
        assert_eq!(
            r.line(at(31, 22, 1), &s),
            "The stereo is on, its source CD, at -30.0 dB. The plan is at -25.0 dB; a hand \
             turned it, so it is left until 00:00."
        );
    }
}
