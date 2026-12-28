//! Midnight for the house's lights (`docs/house_lights.md` §6.6): as the new
//! year drops they all go out, and come back over a quarter of an hour. Said
//! a little ahead, so the dark lands on the stroke.

use effector_bridge::show::react::{Act, Reaction};

/// How long the lights take to come back.
pub const BACK_MS: f64 = 900_000.0;
/// How far ahead of the stroke it is said.
const AHEAD_MS: f64 = 1_000.0;

/// Midnight, said once each time the night's clock comes to it: a rehearsal
/// begun again comes to it again.
#[derive(Debug, Default)]
pub struct Stroke {
    said: bool,
}

impl Stroke {
    /// The lights' midnight, when it is `to_ms` away on the night's clock and
    /// `now_ms` on the house's.
    pub fn step(&mut self, to_ms: f64, now_ms: f64) -> Option<Reaction> {
        if to_ms > AHEAD_MS {
            self.said = false;
            return None;
        }
        if self.said || to_ms < 0.0 {
            return None;
        }
        self.said = true;
        Some(Reaction {
            at_ms: now_ms + to_ms,
            act: Act::Midnight { over_ms: BACK_MS },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Midnight is said once, a second ahead, for its own instant**; one
    /// gone by is not, and one come to again is.
    #[test]
    fn midnight_is_said_once() {
        let mut s = Stroke::default();
        assert_eq!(s.step(1_001.0, 5_000.0), None);
        let said = s.step(990.0, 5_011.0).unwrap();
        assert_eq!(said.at_ms, 6_001.0);
        assert_eq!(said.act, Act::Midnight { over_ms: 900_000.0 });
        assert_eq!(s.step(980.0, 5_021.0), None);
        assert_eq!(s.step(-5.0, 6_006.0), None);
        s.step(60_000.0, 7_000.0);
        assert!(s.step(500.0, 8_000.0).is_some(), "rehearsed again");
        assert_eq!(Stroke::default().step(-1.0, 0.0), None, "begun after it");
    }
}
