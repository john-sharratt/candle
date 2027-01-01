//! What a character does in its world's workspace (`docs/world_workspace.md` §3).
//!
//! Its world keeps the jobs, so each act is one call to it, and what the character
//! reads is what the world answered. npcd keeps the names alone: those a turn's
//! grammar may offer, and those whose end is still to be told.

use super::*;
use crate::engine::tools::JobNames;
use crate::engine::workspace::calls::{Failed, Started};
use crate::engine::workspace::{file_acts, told, Workspace};

/// How many lines `output` reads when it is not said.
const OUTPUT_LINES: u64 = 40;

/// The most lines `output` reads.
const MOST_LINES: u64 = 200;

/// How long a character whose world is away waits before it tries again.
const AWAY_FOR_MS: u64 = 10_000;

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
    pub(super) async fn workspace_of(&self, npc: u64) -> Option<Workspace> {
        let world = match self.body_of(npc) {
            Some((hosted, _)) => hosted.id().to_string(),
            None => self.persona_of_async(npc).await?.world_id,
        };
        let world = self.views.workspace(&world)?;
        Some(Workspace::of(world, npc))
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
        let background = act.args.get("background").and_then(Value::as_bool);
        let fronts = act.tool == "run" && background != Some(true);
        (follows && fronts && self.is_working(npc)).then(|| {
            let mut act = act.clone();
            act.args.insert("background".into(), Value::Bool(true));
            act
        })
    }

    /// `npc`'s jobs as its prompt lists them.
    pub(super) fn jobs_listed(&self, npc: u64) -> Option<String> {
        self.workspaces
            .with(npc, |held| told::listed(&held.jobs, crate::api::now_ms()))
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
        let said = |k: &str| act.args.get(k).and_then(Value::as_str).unwrap_or("").trim();
        let did = match act.tool {
            "run" => {
                let background = act.args.get("background").and_then(Value::as_bool);
                self.run_program(npc, &ws, said("command"), background == Some(true))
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
                let lines = act.args.get("lines").and_then(Value::as_u64);
                let lines = lines.unwrap_or(OUTPUT_LINES).clamp(1, MOST_LINES);
                let job = said("job");
                let printed = ws.output(job, lines).await;
                printed.map(|o| told::output(job, &o))
            }
            _ => self.file_act(npc, &ws, act).await,
        };
        let row = match act.tool {
            "run" | "stop" | "output" => act.summary(),
            _ => file_acts::row(act),
        };
        Some(match did {
            Ok(answer) => Recorded {
                feed: format!("{row} {LANDED} {answer}"),
                answer,
                landed: true,
                departing: false,
            },
            Err(failed) => {
                let why = match failed {
                    Failed::Refused(why) => told::unmarked(&why),
                    Failed::Away(e) => {
                        tracing::warn!(npc, act = act.tool, "the workspace did not answer: {e}");
                        self.scheduler.think_again(npc);
                        let now = self.scheduler.now_ms();
                        self.scheduler.pause_for(npc, now, AWAY_FOR_MS);
                        "Nothing was done: your world does not answer. Try again in a moment.".into()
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

    async fn run_program(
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
