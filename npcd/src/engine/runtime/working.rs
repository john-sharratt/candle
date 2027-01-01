//! What a character does in its world's workspace (`docs/world_workspace.md` §3).
//!
//! Its world keeps the jobs, so each act is one call to it, and what the character
//! reads is what the world answered. npcd keeps the names alone: those a turn's
//! grammar may offer, and those whose end is still to be told.

use super::*;
use crate::engine::identity::Deliberation;
use crate::engine::marks::unmarked;
use crate::engine::tools::JobNames;
use crate::engine::workspace::calls::{Failed, Started};
use crate::engine::workspace::note_act::{JOURNAL_NOTE, NOTED, STANDS};
use crate::engine::workspace::weight::Weight;
use crate::engine::workspace::{file_acts, journal_acts, told, Workspace};

/// How many lines `output` reads when it is not said.
const OUTPUT_LINES: u64 = 40;

/// The most lines `output` reads.
const MOST_LINES: u64 = 200;

/// How long a character whose world is away waits before it tries again.
const AWAY_FOR: Duration = Duration::from_secs(10);

/// What is added to the answer of a program that was to be waited for and was not
/// ([`Runtime::behind`]).
pub(super) const NOT_LAST: &str =
    " You do not wait for it: only the last call of a turn is waited for.";

/// What the slot of a program's answer holds until it ends.
const WAITING: &str = "It runs, and you wait for it.";

impl Runtime {
    /// The workspace of `npc`'s world, as it uses it; `None` when its world has none.
    ///
    /// The world is the one its body is in, or for a character with no body the one it
    /// is of: a world that is somebody else's program needs no rooms of npcd's.
    pub(crate) async fn workspace_of(&self, npc: u64) -> Option<Workspace> {
        let world = match self.body_of(npc) {
            Some((hosted, _)) => hosted.id().to_string(),
            None => self.persona_of_async(npc).await?.world_id,
        };
        let attached = self.views.workspace(&world)?;
        let words = self.views.wake_words(&world);
        let rest = self.views.rest(&world);
        self.workspaces.with(npc, |held| {
            held.words = words;
            if rest.is_some() {
                held.rests.command = rest;
            }
        });
        Some(Workspace::of(attached, npc))
    }

    /// How hard `npc` thinks in the turn that is about to be taken, in which it reads
    /// `events`, and of its world's `news` something that presses or nothing that does
    /// (`docs/world_workspace.md` §6.2). A character of no workspace acts without.
    pub(super) fn thinks_about(&self, npc: u64, events: &[Event], presses: bool) -> Deliberation {
        let (working, ends) = self
            .workspaces
            .with(npc, |held| (held.working, held.take_weight()));
        if !working {
            return Deliberation::default();
        }
        let news = presses.then_some(Weight::Decision);
        let woke = ends.max(Weight::of_events(events)).max(news);
        // A turn that nothing woke goes on with what the one before it began.
        woke.unwrap_or(Weight::Something).deliberation()
    }

    /// `npc`'s turn made `calls` calls, and then waits for a program or does not.
    pub(super) fn turned(&self, npc: u64, calls: usize) {
        self.workspaces.with(npc, |held| {
            let rests = held.front.as_ref().is_some_and(|f| f.waits);
            held.rests.turned(calls == 1 && rests);
            if rests {
                held.repeats.broken();
            }
        });
    }

    /// Whether the program `npc` waits for does nothing but wait.
    pub(super) fn rests_in_front(&self, npc: u64) -> bool {
        self.workspaces
            .with(npc, |held| held.front.as_ref().is_some_and(|f| f.waits))
    }

    /// The program `npc` rests with, once its world has said which.
    pub(super) fn rests_with(&self, npc: u64) -> Option<String> {
        self.workspaces.with(npc, |held| held.rests.program.clone())
    }

    /// Whether `npc`'s world was last seen to have a workspace.
    pub(super) fn is_working(&self, npc: u64) -> bool {
        self.workspaces.with(npc, |held| held.working)
    }

    /// The names of `npc`'s jobs for a turn's grammar.
    pub(super) fn job_names(&self, npc: u64) -> Option<JobNames> {
        self.workspaces.with(npc, |held| {
            held.working.then(|| JobNames {
                running: held.running(),
                known: held.jobs.iter().map(|j| j.job.clone()).collect(),
            })
        })
    }

    /// Whether a program of `npc`'s runs, as its world last said.
    pub(super) fn has_jobs_running(&self, npc: u64) -> bool {
        self.workspaces
            .with(npc, |held| held.working && !held.running().is_empty())
    }

    /// `act` as it is made where more calls of its turn follow: a program to be waited
    /// for is started in the background, since those calls are made at once. `None` for
    /// an act that is made as it was written.
    pub(super) fn behind(&self, npc: u64, act: &Act, follows: bool) -> Option<Act> {
        let fronts = act.tool == "run" && !act.is_true("background");
        (follows && fronts && self.is_working(npc)).then(|| {
            let mut act = act.clone();
            act.args.insert("background".into(), Value::Bool(true));
            act
        })
    }

    /// `npc`'s jobs as its prompt lists them.
    pub(super) fn jobs_listed(&self, npc: u64) -> Option<String> {
        self.workspaces.with(npc, |held| {
            let rests = held.rests.program.as_deref();
            told::listed(&held.jobs, crate::api::now_ms(), rests)
        })
    }

    /// Whether the act just made started a program that the character waits for.
    pub(super) fn waits_in_front(&self, npc: u64) -> bool {
        self.workspaces.with(npc, |held| held.front.is_some())
    }

    /// Wait no longer for the program in front, which goes on in the background.
    pub(super) fn leave_front(&self, npc: u64) -> Option<Started> {
        self.workspaces.with(npc, |held| held.front.take())
    }

    /// Make `act` in the workspace of `npc`'s world. `None` for an act that is not a
    /// workspace's, or a character whose world has none.
    pub(crate) async fn workspace_act(
        &self,
        npc: u64,
        act: &Act,
        source: &ActSource,
    ) -> Option<Recorded> {
        workspace::acts::named(act.tool)?;
        if *source != ActSource::Mind {
            return None;
        }
        let ws = self.workspace_of(npc).await?;
        // A note is npcd's own to keep, in the turn's row, whatever the world does.
        if act.tool == JOURNAL_NOTE.name {
            let text = act.args.get("text").and_then(Value::as_str).unwrap_or("");
            let stands = self.workspaces.with(npc, |held| held.repeats.note(text));
            if let Some(times) = stands {
                self.log_loop(npc, &act.summary(), times);
                return Some(Recorded {
                    feed: format!("{} {REFUSED} {STANDS}", act.tool),
                    answer: STANDS.into(),
                    landed: false,
                    departing: false,
                });
            }
            return Some(Recorded {
                feed: act.summary(),
                answer: NOTED.into(),
                landed: true,
                departing: false,
            });
        }
        let call = format!("{} {}", act.tool, Value::Object(act.args.clone()));
        // So is what stands behind its journal's lines.
        if journal_acts::is_mine(act.tool) {
            return Some(self.own_journal_act(npc, act, &call).await);
        }
        let said = |k: &str| act.args.get(k).and_then(Value::as_str).unwrap_or("").trim();
        let did = match act.tool {
            "run" => {
                self.run_program(npc, &ws, said("command"), act.is_true("background"))
                    .await
            }
            "stop" => ws.stop(said("job")).await.map(|ended| {
                let line = told::end(&ended);
                self.workspaces.with(npc, |held| {
                    held.jobs.retain(|j| j.job != ended.job);
                    held.ended.retain(|e| e.job != ended.job);
                });
                line
            }),
            "output" => {
                let lines = act
                    .count("lines")
                    .unwrap_or(OUTPUT_LINES)
                    .clamp(1, MOST_LINES);
                let job = said("job");
                let printed = ws.output(job, lines).await;
                printed.map(|o| told::output(job, &o))
            }
            tool if own_mission::is_mine(tool) => ws.change_mission(tool, &act.args).await,
            _ => self.file_act(npc, &ws, act).await,
        };
        let row = match act.tool {
            "run" | "stop" | "output" => act.summary(),
            tool if own_mission::is_mine(tool) => own_mission::row(act),
            _ => file_acts::row(act),
        };
        Some(match did {
            Ok(answer) => {
                self.workspaces
                    .with(npc, |held| held.refusals.landed(&call));
                Recorded {
                    feed: format!("{row} {LANDED} {answer}"),
                    answer,
                    landed: true,
                    departing: false,
                }
            }
            Err(failed) => {
                let why = match failed {
                    Failed::Refused(why) => {
                        let why = unmarked(&why);
                        match self.refuse(npc, &call) {
                            Some(again) => format!("{why}\n{again}"),
                            None => why,
                        }
                    }
                    Failed::Away(e) => {
                        tracing::warn!(npc, act = act.tool, "the workspace did not answer: {e}");
                        self.workspaces
                            .with(npc, |held| held.refusals.leave_alone(AWAY_FOR));
                        "Nothing was done: your world does not answer. Try again in a moment."
                            .into()
                    }
                };
                Recorded {
                    feed: format!("{row} {REFUSED} {why}"),
                    answer: why,
                    landed: false,
                    departing: false,
                }
            }
        })
    }

    /// `call` of `npc`'s was refused. What it is told of that beside why
    /// ([`Refusals::refused`](workspace::refusals::Refusals::refused)).
    pub(super) fn refuse(&self, npc: u64, call: &str) -> Option<String> {
        self.workspaces
            .with(npc, |held| held.refusals.refused(call, Instant::now()))
    }

    /// `npc`'s turn is over: leave it alone for a while when its calls were refused too
    /// often or its world was away. What reaches it meanwhile and the end of a job call
    /// it all the same.
    pub(super) fn leave_refused_alone(&self, npc: u64) {
        let alone = self
            .workspaces
            .with(npc, |held| held.refusals.over(Instant::now()));
        let Some(alone) = alone else { return };
        if self.scheduler.leave_alone(npc, alone.as_millis() as u64) {
            tracing::warn!(npc, ?alone, "it is left alone: no turn until then");
        }
    }

    /// Whether `npc` is left alone now ([`Self::leave_refused_alone`]).
    pub(super) fn is_left_alone(&self, npc: u64) -> bool {
        self.workspaces
            .with(npc, |held| held.refusals.is_alone(Instant::now()))
    }

    pub(super) async fn run_program(
        &self,
        npc: u64,
        ws: &Workspace,
        command: &str,
        background: bool,
    ) -> Result<String, Failed> {
        let waited = self.workspaces.with(npc, |held| held.front.clone());
        if let Some(front) = waited.filter(|_| !background) {
            return Err(Failed::Refused(format!(
                "Nothing was started: you wait for {} already. Start it with background true.",
                front.job
            )));
        }
        let started = ws.start(command).await?;
        Ok(self.workspaces.with(npc, |held| {
            held.started(&started, command, crate::api::now_ms());
            if background {
                return format!("Started in the background as `{}`.", started.job);
            }
            held.front = Some(started);
            WAITING.to_string()
        }))
    }
}
