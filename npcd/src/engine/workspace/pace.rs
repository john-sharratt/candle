//! How many turns a character of a workspace takes, for the log.

use std::time::{Duration, Instant};

/// Over how long they are counted.
const OVER: Duration = Duration::from_secs(60);

/// The turns of one character since a count began.
#[derive(Clone, Debug, Default)]
pub struct Pace {
    began: Option<Instant>,
    turns: u32,
}

impl Pace {
    /// One more turn is over at `now`. Once a minute how many there were, and in how
    /// many seconds.
    pub fn turned(&mut self, now: Instant) -> Option<(u32, u64)> {
        let began = *self.began.get_or_insert(now);
        self.turns += 1;
        let over = now.saturating_duration_since(began);
        (over >= OVER).then(|| {
            let counted = (self.turns, over.as_secs());
            *self = Self::default();
            counted
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Turns are counted for a minute, and the count begins anew.
    #[test]
    fn turns_are_counted_by_the_minute() {
        let now = Instant::now();
        let mut p = Pace::default();
        for s in [0, 2, 30] {
            assert_eq!(p.turned(now + Duration::from_secs(s)), None);
        }
        assert_eq!(p.turned(now + Duration::from_secs(61)), Some((4, 61)));
        assert_eq!(p.turned(now + Duration::from_secs(62)), None);
    }
}
