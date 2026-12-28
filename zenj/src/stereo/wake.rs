//! The stereo kept on through a set (§11.1): a receiver puts itself in
//! standby after its hours, in the middle of a night as readily as at the end
//! of one, so while ZenJ plays it is looked at every second and switched back
//! on when it has gone off. Nothing here touches the network; [`super::run`]
//! reads the stereo and makes the move.
//!
//! - **Only a stereo the set was heard on** is woken: one that was off when
//!   the set began, for a rehearsal nobody is to hear, stays off.
//! - **Only during a set**: ZenJ has the decks and music plays.
//! - **Not for ever.** One that has gone off again [`TRIES`] times in
//!   [`WITHIN`] is protecting itself, or somebody wants it off, and is left.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use effector_bridge::profile::receiver::{Level, Status};

/// How often a stereo is woken before it is left.
pub const TRIES: usize = 3;
/// Over how long the wakings are counted.
pub const WITHIN: Duration = Duration::from_secs(600);

/// What a look at the stereo comes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Look {
    /// As it should be, or none of ours.
    Leave,
    /// Gone off in the middle of a set: to be switched on, no louder than it
    /// was.
    Wake(Option<Level>),
    /// Gone off once too often: left off.
    GivenUp,
}

/// The stereo through one set.
#[derive(Debug, Default)]
pub struct Watch {
    /// The set has been heard on it.
    heard: bool,
    /// Its volume when it was last on.
    volume: Option<Level>,
    woken: VecDeque<Instant>,
}

impl Watch {
    /// The set is for the house to hear: its stereo is woken though this has
    /// not seen it on.
    pub fn expect(&mut self) {
        self.heard = true;
    }

    /// The stereo saying `s` at `now`, a set under way or not.
    pub fn look(&mut self, set: bool, s: &Status, now: Instant) -> Look {
        if !set {
            *self = Watch::default();
            return Look::Leave;
        }
        match s.on {
            Some(true) => {
                self.heard = true;
                self.volume = s.volume.or(self.volume);
                Look::Leave
            }
            Some(false) if self.heard => {
                while self.woken.front().is_some_and(|t| now - *t > WITHIN) {
                    self.woken.pop_front();
                }
                if self.woken.len() >= TRIES {
                    return Look::GivenUp;
                }
                self.woken.push_back(now);
                Look::Wake(self.volume)
            }
            _ => Look::Leave,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stereo(on: bool) -> Status {
        Status {
            on: Some(on),
            volume: Some(Level::of_db(-25.0)),
            ..Status::default()
        }
    }

    /// **Gone off in the middle of a set, it is switched back on** at the
    /// volume it had.
    #[test]
    fn a_stereo_gone_off_in_a_set_is_woken() {
        let (mut w, t) = (Watch::default(), Instant::now());
        assert_eq!(w.look(true, &stereo(true), t), Look::Leave);
        let was = Some(Level::of_db(-25.0));
        assert_eq!(w.look(true, &stereo(false), t), Look::Wake(was));
        assert_eq!(w.look(true, &stereo(true), t), Look::Leave);
    }

    /// **One the set was never heard on stays off**, and so does one that
    /// goes off with no set playing, or that did not say.
    #[test]
    fn a_stereo_not_in_use_stays_off() {
        let (mut w, t) = (Watch::default(), Instant::now());
        assert_eq!(w.look(true, &stereo(false), t), Look::Leave);
        w.look(true, &stereo(true), t);
        assert_eq!(w.look(true, &Status::default(), t), Look::Leave);
        assert_eq!(w.look(false, &stereo(false), t), Look::Leave);
        assert_eq!(w.look(true, &stereo(false), t), Look::Leave, "a new set");
    }

    /// **The fourth time in ten minutes it is left off**, and ten minutes on
    /// it is woken again.
    #[test]
    fn a_stereo_that_will_not_stay_on_is_left() {
        let (mut w, t) = (Watch::default(), Instant::now());
        w.look(true, &stereo(true), t);
        for _ in 0..TRIES {
            assert!(matches!(w.look(true, &stereo(false), t), Look::Wake(_)));
        }
        assert_eq!(w.look(true, &stereo(false), t), Look::GivenUp);
        let later = t + WITHIN + Duration::from_secs(1);
        assert!(matches!(w.look(true, &stereo(false), later), Look::Wake(_)));
    }
}
