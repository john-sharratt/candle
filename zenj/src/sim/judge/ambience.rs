//! The afternoon before the doors: every track of the ambience's tags, and
//! the master at background — never over it by more than a blend's overlap.

use super::episode::{Episode, Span};
use super::failure::{Failure, Rule};
use super::moment::Moment;
use super::phase::Phase;
use super::sound::LOUD;
use super::Check;
use crate::brain::ambience::{tagged, Ambience};

/// How long the master may stand over background.
pub const OVER_MS: f64 = 600.0;

pub struct Afternoon {
    ambience: Ambience,
    over: Episode,
    peak: f32,
}

impl Afternoon {
    pub fn new(ambience: Ambience) -> Afternoon {
        Afternoon {
            ambience,
            over: Episode::default(),
            peak: 0.0,
        }
    }

    /// The level over which the master is no longer background: as far over
    /// it as two decks at full are over one.
    fn bound(&self) -> f32 {
        self.ambience.level * LOUD
    }

    fn tell(&self, s: Option<Span>, out: &mut Vec<Failure>) {
        if let Some(s) = s {
            out.push(Failure {
                at: s.from,
                phase: s.phase,
                rule: Rule::OverBackground,
                what: format!(
                    "the master at {:.2} over a background of {:.2} for {:.1} s",
                    self.peak,
                    self.ambience.level,
                    s.ms / 1000.0
                ),
            });
        }
    }
}

impl Check for Afternoon {
    fn see(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        let afternoon = m.phase == Phase::BeforeParty;
        if afternoon {
            for &n in &m.entered {
                if let Some(p) = m.profile(m.deck(n)) {
                    if !tagged(p, &self.ambience.tags) {
                        out.push(Failure {
                            at: m.at,
                            phase: m.phase,
                            rule: Rule::Genre,
                            what: format!(
                                "{} is not {} before the doors",
                                p.title,
                                self.ambience.tags.join(" or ")
                            ),
                        });
                    }
                }
            }
        }
        let level = m.level();
        let over = afternoon && level > self.bound();
        if !self.over.running() {
            self.peak = 0.0;
        }
        if over {
            self.peak = self.peak.max(level);
        }
        let s = self.over.step(over, m.at, m.phase, m.step_ms, OVER_MS);
        self.tell(s, out);
    }

    fn finish(&mut self, _m: &Moment<'_>, out: &mut Vec<Failure>) {
        let s = self.over.close(OVER_MS);
        self.tell(s, out);
    }
}

#[cfg(test)]
mod tests {
    use super::super::failure::Rule;
    use crate::music::track::fixture::club;
    use crate::sim::judge::tests::{at, Rig};

    fn told(r: Rig) -> Vec<String> {
        r.verdict()
            .failures
            .iter()
            .filter(|f| matches!(f.rule, Rule::Genre | Rule::OverBackground))
            .map(|f| f.to_string())
            .collect()
    }

    /// **R&B at background is the afternoon; a house track, or the fader
    /// up full, is not.**
    #[test]
    fn rnb_at_background_before_the_doors() {
        let mut rnb = club("a", 62.0, "8A", 0.3);
        rnb.tags = vec!["R&B".into()];
        let mut r = Rig::new(vec![rnb, club("b", 124.0, "8A", 0.3)], at(15, 0));
        r.play(1, "a");
        r.rb.decks[0].fader = 0.4;
        r.run(10_000.0);
        r.rb.decks[0].fader = 1.0;
        r.run(2_000.0);
        r.rb.decks[0].playing = false;
        r.play(2, "b");
        r.rb.decks[1].fader = 0.4;
        r.run(1_000.0);
        assert_eq!(
            told(r),
            [
                "15:00:10.005 [before the party] over background: the master at 1.00 over a background of 0.40 for 2.0 s",
                "15:00:12.005 [before the party] genre: b title is not r&b before the doors",
            ]
        );
    }
}
