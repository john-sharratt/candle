//! How long the DJ's side has not answered a world whose lights follow the
//! music. One that has ended says nothing more, not even that the music has
//! stopped, and the room is not left in its show.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Since when each world has asked and had no answer.
#[derive(Debug, Default)]
pub struct Unheard {
    since: HashMap<String, Instant>,
}

impl Unheard {
    /// How long until it is gone: a few asks lost, or the gateway begun again,
    /// change nothing the room would see.
    pub const GONE: Duration = Duration::from_secs(20);

    /// It was `heard` or not at `now` for `world`; whether it is gone.
    pub fn look(&mut self, world: &str, heard: bool, now: Instant) -> bool {
        if heard {
            self.since.remove(world);
            return false;
        }
        let since = *self.since.entry(world.to_string()).or_insert(now);
        now.duration_since(since) >= Unheard::GONE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A DJ's side that stops answering is gone after twenty seconds**, one
    /// answer beginning the count again, and one world's no other's.
    #[test]
    fn one_that_stops_answering_is_gone() {
        let (mut u, t) = (Unheard::default(), Instant::now());
        let s = Duration::from_secs;
        assert!(!u.look("moon", false, t));
        assert!(!u.look("moon", false, t + s(19)));
        assert!(!u.look("moon", true, t + s(20)));
        assert!(!u.look("moon", false, t + s(21)));
        assert!(!u.look("mars", false, t + s(41)));
        assert!(u.look("moon", false, t + s(41)));
    }
}
