//! Midnight: as the night crosses it, the track heard loudest is at its
//! drop — the beat the brain's run-in lands on midnight.

use chrono::{DateTime, Local};

use super::failure::{Failure, Rule};
use super::moment::Moment;
use super::Check;
use crate::brain::night::drop_beat;

/// How far from the drop, in beats, midnight may fall.
pub const DROP_SLACK: f64 = 1.0;

pub struct Midnight {
    midnight: DateTime<Local>,
    last: Option<DateTime<Local>>,
}

impl Midnight {
    pub fn new(midnight: DateTime<Local>) -> Midnight {
        Midnight {
            midnight,
            last: None,
        }
    }
}

impl Check for Midnight {
    fn see(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        let crossed = self.last.is_some_and(|l| l < self.midnight) && m.at >= self.midnight;
        self.last = Some(m.at);
        if !crossed {
            return;
        }
        let what = match m.loudest().and_then(|d| Some((d, m.profile(d)?))) {
            None => Some("nothing heard at midnight".to_string()),
            Some((d, p)) => {
                let drop = drop_beat(p);
                ((d.beat - f64::from(drop)).abs() > DROP_SLACK).then(|| {
                    format!(
                        "midnight fell on beat {:.1} of {}; its drop is beat {drop}",
                        d.beat, p.title
                    )
                })
            }
        };
        if let Some(what) = what {
            out.push(Failure {
                at: m.at,
                phase: m.phase,
                rule: Rule::Midnight,
                what,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::failure::Rule;
    use crate::music::track::fixture::club;
    use crate::sim::judge::tests::{at, Rig};

    fn told(r: Rig) -> Vec<String> {
        r.verdict()
            .of(Rule::Midnight)
            .iter()
            .map(|f| f.to_string())
            .collect()
    }

    /// **The drop on midnight is clean; a beat and more off it is not.** A
    /// club track's drop is its first chorus, beat 64 — 32 s in at 120 BPM.
    #[test]
    fn midnight_on_the_drop() {
        let mut r = Rig::new(vec![club("a", 120.0, "8A", 0.9)], at(23, 59));
        r.run(28_000.0);
        r.play(1, "a");
        r.run(40_000.0);
        assert!(told(r).is_empty());

        let mut r = Rig::new(vec![club("a", 120.0, "8A", 0.9)], at(23, 59));
        r.run(27_000.0);
        r.play(1, "a");
        r.run(40_000.0);
        assert_eq!(
            told(r),
            ["00:00:00.000 [the party] midnight: midnight fell on beat 66.0 of a title; its drop is beat 64"]
        );
        let mut r = Rig::new(vec![club("a", 120.0, "8A", 0.9)], at(23, 59));
        r.run(70_000.0);
        assert_eq!(
            told(r),
            ["00:00:00.000 [the party] midnight: nothing heard at midnight"]
        );
    }
}
