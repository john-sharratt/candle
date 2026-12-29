//! The DJ set judged (`docs/zenj_simulation.md` §5): a listener on the
//! simulated rekordbox's master who knows nothing of ZenJ — it sees each step
//! what a room would hear, and holds it to what a DJ set must never do, by
//! the night's phase. It gives the night nothing back; what it found is the
//! night's [`Verdict`], every failure with its time.
//!
//! | Module | Concern |
//! |---|---|
//! | [`phase`] | before the party, the party, the wind-down, the end |
//! | [`moment`] | what is seen of the decks at one step |
//! | [`episode`] | a condition held past its bound |
//! | [`failure`] | the rules, a failure, the verdict |
//! | [`sound`] | silence and the master's level |
//! | [`tempo`] | a deck pitched too far, a tempo lurching |
//! | [`herd`] | decks heard together: too many, out of time, basses, keys |
//! | [`idle`] | a deck run out, nothing ready, a stuck loop, the end |
//! | [`choices`] | the songs chosen: repeats, artists, mood, curve or ranking |
//! | [`blend`] | when each track comes in: on the bar, on the phrase, how long |
//! | [`midnight`] | midnight's beat on the drop |
//! | [`ambience`] | the afternoon: its genre, at background |

pub mod ambience;
pub mod blend;
pub mod choices;
pub mod episode;
pub mod failure;
pub mod herd;
pub mod idle;
pub mod midnight;
pub mod moment;
pub mod phase;
pub mod sound;
pub mod tempo;

use std::sync::Arc;

use chrono::{DateTime, Local};

use self::ambience::Afternoon;
use self::blend::Blend;
use self::choices::{Choices, Walked};
use self::failure::{Failure, Rule, Verdict};
use self::herd::Herd;
use self::idle::Idle;
use self::midnight::Midnight;
use self::moment::Moment;
use self::phase::{Party, Phase};
use self::sound::Sound;
use self::tempo::Tempo;
use crate::ascent::Ranking;
use crate::brain::ambience::Ambience;
use crate::music::TrackId;

/// One family of rules, judging step by step.
pub trait Check: Send {
    /// One step.
    fn see(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>);
    /// The night over at `m`: what is still open, told.
    fn finish(&mut self, _m: &Moment<'_>, _out: &mut Vec<Failure>) {}
}

/// The judge.
pub struct Judge {
    pub party: Party,
    checks: Vec<Box<dyn Check>>,
    failures: Vec<Failure>,
    /// Each deck's load heard last — its track and the deck's load count —
    /// and whether it played on the step before.
    heard: Vec<Option<(TrackId, u32)>>,
    playing: Vec<bool>,
    automix: bool,
}

impl Judge {
    /// The judge of a night with `party`'s phases, `midnight` and
    /// `ambience`, walking `ranking` when it walks one.
    pub fn new(
        party: Party,
        midnight: DateTime<Local>,
        ambience: Ambience,
        ranking: Option<Arc<Ranking>>,
    ) -> Judge {
        // What the day plays is the ranking's to say when there is one.
        let ambience = Ambience {
            tags: match ranking {
                Some(_) => Vec::new(),
                None => ambience.tags,
            },
            ..ambience
        };
        let walked = ranking.map(|ranking| Walked { ranking, midnight });
        Judge {
            party,
            checks: vec![
                Box::new(Afternoon::new(ambience)),
                Box::new(Sound::default()),
                Box::new(Tempo::default()),
                Box::new(Herd::default()),
                Box::new(Idle::new(party.end)),
                Box::new(Choices::new(walked)),
                Box::new(Blend::default()),
                Box::new(Midnight::new(midnight)),
            ],
            failures: Vec::new(),
            heard: Vec::new(),
            playing: Vec::new(),
            automix: false,
        }
    }

    pub fn phase(&self, at: DateTime<Local>) -> Phase {
        self.party.phase(at)
    }

    /// One step: which decks came in and started, then every check.
    pub fn see(&mut self, m: &mut Moment<'_>) {
        self.heard.resize(m.decks.len(), None);
        self.playing.resize(m.decks.len(), false);
        for (i, d) in m.decks.iter().enumerate() {
            // A load heard: the deck's track as its latest load put it there,
            // so a pause and a dip are the same entry and a track loaded
            // again is a new one.
            let load = d.track.clone().map(|t| (t, d.loads));
            let now = load.clone().filter(|_| d.heard());
            if now.is_some() && now != self.heard[i] {
                m.entered.push(d.number);
            }
            if now.is_some() || load != self.heard[i] {
                self.heard[i] = now;
            }
            if d.playing && !self.playing[i] {
                m.started.push(d.number);
            }
            self.playing[i] = d.playing;
        }
        for c in &mut self.checks {
            c.see(m, &mut self.failures);
        }
    }

    /// ZenJ said it faulted.
    pub fn fault(&mut self, at: DateTime<Local>, text: &str) {
        self.failures.push(Failure {
            at,
            phase: self.phase(at),
            rule: Rule::Fault,
            what: text.to_string(),
        });
    }

    /// Whether Automix has the decks; told once, when it takes them.
    pub fn automix(&mut self, at: DateTime<Local>, on: bool) {
        if on && !self.automix {
            self.failures.push(Failure {
                at,
                phase: self.phase(at),
                rule: Rule::Automix,
                what: "Automix took the decks".into(),
            });
        }
        self.automix = on;
    }

    /// The night over at `m`: the verdict.
    pub fn finish(mut self, m: &Moment<'_>) -> Verdict {
        for c in &mut self.checks {
            c.finish(m, &mut self.failures);
        }
        Verdict::new(self.failures)
    }
}

#[cfg(test)]
pub mod tests;
