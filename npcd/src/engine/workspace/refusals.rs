//! Calls that a character makes again and again and that are refused each time
//! (`docs/world_workspace.md` §7).
//!
//! A refusal is answered by a turn, so that the character can do something else. One
//! that makes the same call instead is told so, and after the third it is left alone
//! for a while, longer each time: no turn is spent on a loop of refusals.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use super::told::lasting;

/// From which refusal of the same call on the character is left alone.
const SAME: u32 = 3;

/// From which refusal in a row on, whatever the calls were, it is left alone.
const ANY: u32 = 12;

/// How long it is left alone, from the first time to the most.
const ALONE: (Duration, Duration) = (Duration::from_secs(60), Duration::from_secs(600));

/// After how long a refusal no longer counts, which is longer than [`ALONE`]'s most.
const FORGOTTEN: Duration = Duration::from_secs(1200);

/// The refusals of one character's calls.
#[derive(Clone, Debug, Default)]
pub struct Refusals {
    /// By the call, word for word: how often it was refused, and when it last was.
    calls: HashMap<String, (u32, Instant)>,
    /// How many were refused since the last that was not.
    row: u32,
    /// How long the character is to be left alone once its turn is over.
    alone: Option<Duration>,
    /// Until when it is.
    until: Option<Instant>,
}

impl Refusals {
    /// `call` was refused at `now`. What the character is told besides why.
    pub fn refused(&mut self, call: &str, now: Instant) -> Option<String> {
        self.calls
            .retain(|_, (_, at)| now.saturating_duration_since(*at) < FORGOTTEN);
        let times = self.calls.entry(call.to_string()).or_insert((0, now));
        *times = (times.0 + 1, now);
        let times = times.0;
        self.row += 1;
        let over = times.checked_sub(SAME).max(self.row.checked_sub(ANY));
        let alone = over.map(|n| (ALONE.0 * 2u32.pow(n.min(4))).min(ALONE.1));
        if let Some(alone) = alone {
            self.leave_alone(alone);
        }
        let again = (times > 1).then(|| {
            format!(
                "You made this call {times} times now, word for word, and it is refused each time. \
                 Made again it is refused again: do something else."
            )
        });
        let alone = alone.map(|alone| {
            format!(
                "You are called again when something happens, or in {}.",
                lasting(alone.as_secs())
            )
        });
        let told: Vec<String> = again.into_iter().chain(alone).collect();
        (!told.is_empty()).then(|| told.join(" "))
    }

    /// `call` was not refused.
    pub fn landed(&mut self, call: &str) {
        self.calls.remove(call);
        self.row = 0;
    }

    /// The character is to be left alone for `alone` once its turn is over.
    pub fn leave_alone(&mut self, alone: Duration) {
        self.alone = self.alone.max(Some(alone));
    }

    /// How long the character is left alone from `now`, its turn being over.
    pub fn over(&mut self, now: Instant) -> Option<Duration> {
        let alone = self.alone.take();
        self.until = alone.map(|alone| now + alone);
        alone
    }

    /// Whether it is left alone at `now`.
    pub fn is_alone(&self, now: Instant) -> bool {
        self.until.is_some_and(|until| now < until)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: fn(u64) -> Duration = Duration::from_secs;

    /// **The second time it is told, and from the third on it is left alone**, a minute,
    /// then twice as long each time, ten minutes at the most.
    #[test]
    fn the_same_call_refused_again_is_left_alone() {
        let mut r = Refusals::default();
        let mut now = Instant::now();
        assert_eq!(r.refused("run wait", now), None);
        assert_eq!(r.over(now), None);
        let told = r.refused("run wait", now).unwrap();
        assert!(told.starts_with("You made this call 2 times now"), "{told}");
        assert_eq!(r.over(now), None);
        for alone in [60, 120, 240, 480, 600, 600] {
            let told = r.refused("run wait", now).unwrap();
            assert!(
                told.ends_with(&format!("or in {}.", lasting(alone))),
                "{told}"
            );
            assert_eq!(r.over(now), Some(S(alone)));
            assert!(r.is_alone(now + S(alone - 1)) && !r.is_alone(now + S(alone)));
            now += S(alone);
        }
        r.landed("run wait");
        assert_eq!(r.refused("run wait", now), None);
        assert_eq!(r.over(now), None);
    }

    /// Calls in other words, each refused once, are a loop as well after twelve. One
    /// that lands between them ends it, and a refusal of long ago does not count.
    #[test]
    fn many_refused_in_a_row_are_a_loop() {
        let mut r = Refusals::default();
        let now = Instant::now();
        let all = |r: &mut Refusals, n: u32| {
            for i in 0..n {
                r.refused(&format!("read {i}"), now);
            }
        };
        all(&mut r, 11);
        assert_eq!(r.over(now), None);
        r.landed("run count");
        r.calls.clear();
        all(&mut r, 12);
        assert_eq!(r.over(now), Some(S(60)));
        r.landed("run count");
        assert_eq!(r.refused("read 1", now + FORGOTTEN), None);
    }
}
