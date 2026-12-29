//! How a mix is planned with Zen (`docs/zenj.md` §5.3): the mix the methods
//! choose is armed at once, and every other way the pair can be laid together
//! is put to Zen (`mixing`), for a quick answer and a considered one. The quick
//! one is armed in the methods' place and the considered one in its, each when
//! it comes before any of the ways has begun; whatever is armed by then stands.

use std::time::Duration;

use chrono::{DateTime, Local};
use tokio::sync::oneshot;
use tokio::sync::oneshot::error::TryRecvError;

use super::mixing::turn::{read, Depth};
use super::run::Brain;
use crate::events::Kind;
use crate::music::{Sound, TrackId};
use crate::plan::Plan;

/// The least time Zen is asked with, and the longest it is waited for.
const LEAST: Duration = Duration::from_secs(6);
const MOST: Duration = Duration::from_secs(120);
/// How long before the first move of any of the ways an answer is in, in beats.
const BEFORE: f64 = 8.0;

type Answer = oneshot::Receiver<Result<String, String>>;

/// A mix Zen is choosing.
pub struct Planning {
    /// The next it is mixed into.
    track: TrackId,
    plans: Vec<Plan>,
    /// The playing track's beat an answer is no use after.
    by: f64,
    /// The answers awaited, the quick one first.
    answers: Vec<(Depth, Answer)>,
    /// The way armed by the quick answer.
    armed: Option<usize>,
}

/// The beat of `p`'s first move.
fn begins(p: &Plan) -> f64 {
    p.steps.iter().map(|s| s.at).fold(p.start, f64::min)
}

/// How many characters of an answer that names no mix are told.
const TOLD: usize = 100;

/// The start of `text`, on one line: an answer that thinks aloud runs to pages.
fn start(text: &str) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match line.char_indices().nth(TOLD) {
        Some((at, _)) => format!("{}…", &line[..at]),
        None => line,
    }
}

/// What a plan of Zen's is said to be, by how it was chosen.
fn said(depth: Depth) -> &'static str {
    match depth {
        Depth::Quick => "Zen's",
        Depth::Thought => "Zen's, thought through",
    }
}

impl Brain {
    /// What `id` sounds like, by its analysis.
    pub(super) fn sound(&self, id: &TrackId) -> Sound {
        let known = self.known.profile(id);
        known.map(|p| p.sound).unwrap_or_default()
    }

    /// Zen asked how to mix into the next on `deck`, `first` being armed and
    /// the playing deck on `beat` at `bpm`; none when there is nothing to
    /// choose, no guide to choose by or no time to.
    pub(super) fn plan_mix(
        &self,
        first: &Plan,
        deck: u8,
        beat: f64,
        bpm: f32,
        now: DateTime<Local>,
    ) -> Option<Planning> {
        let sound = |id: &TrackId| self.sound(id);
        let mixes = self
            .night
            .mixes(first, deck, beat, bpm, now, sound, &self.sheets)?;
        let ways = mixes.plans.iter().map(begins);
        let by = ways.fold(begins(first), f64::min) - BEFORE;
        let secs = (by - beat) * 60.0 / f64::from(bpm.max(1.0));
        let within = Duration::try_from_secs_f64(secs).ok()?.min(MOST);
        if within < LEAST {
            return None;
        }
        let ask = |depth| {
            let (tx, answer) = oneshot::channel();
            let done = Box::new(move |a| {
                let _ = tx.send(a);
            });
            self.effects
                .mix(mixes.question.clone(), depth, within, done);
            (depth, answer)
        };
        Some(Planning {
            track: first.to.clone(),
            answers: vec![ask(Depth::Quick), ask(Depth::Thought)],
            plans: mixes.plans,
            by,
            armed: None,
        })
    }

    /// The plan Zen chose, once it has, to be armed for the next armed as
    /// `armed`, the playing deck on `beat`. `planning` is over once both its
    /// answers are in, it is too late for them, or its next is no longer the one.
    pub(super) fn mix_planned(
        &self,
        planning: &mut Option<Planning>,
        armed: Option<&TrackId>,
        beat: f64,
        now: DateTime<Local>,
    ) -> Option<Plan> {
        let p = planning.as_mut()?;
        if armed != Some(&p.track) {
            *planning = None;
            return None;
        }
        let say = |line: String| self.events.push_at(now, Kind::Transition, line);
        if beat >= p.by {
            if p.armed.is_none() {
                say("the mix armed stands: Zen did not answer in time".into());
            }
            *planning = None;
            return None;
        }
        let (at, answer) =
            p.answers
                .iter_mut()
                .enumerate()
                .find_map(|(i, (_, a))| match a.try_recv() {
                    Ok(a) => Some((i, a)),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Closed) => Some((i, Err("the asking ended".into()))),
                })?;
        let (depth, _) = p.answers.remove(at);
        let chosen = answer.and_then(|text| {
            read(&text, p.plans.len()).ok_or_else(|| format!("Zen named no mix: {}", start(&text)))
        });
        let plan = match chosen {
            // The considered answer is in: the quick one is no longer wanted.
            Ok(c) => {
                if depth == Depth::Thought {
                    p.answers.clear();
                }
                match p.armed.replace(c.mix) == Some(c.mix) {
                    true => {
                        say(format!("Zen thought it through and keeps it: {}", c.reason));
                        None
                    }
                    false => Some(Plan {
                        why: format!("{}: {}", said(depth), c.reason.trim()),
                        ..p.plans[c.mix - 1].clone()
                    }),
                }
            }
            Err(e) => {
                say(format!("the mix armed stands: {e}"));
                None
            }
        };
        if p.answers.is_empty() {
            *planning = None;
        }
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An answer that names no mix is told by its start**, on one line.
    #[test]
    fn an_answer_is_told_by_its_start() {
        assert_eq!(start("Wait —\n\nlet me see."), "Wait — let me see.");
        let long = start(&"một ".repeat(400));
        assert_eq!(long, format!("{}…", "một ".repeat(25)));
    }
}
