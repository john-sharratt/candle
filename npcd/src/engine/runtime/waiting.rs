//! Waiting for the programs a character started (`docs/world_workspace.md` §6.2).
//!
//! A character that does not think waits for two things at once: what reaches it, and
//! the end of any of its jobs. Its own task waits for both, so there is one waiting
//! call to its world for each character, none while it thinks, and none when it has
//! been moved to another member. A job that ends meanwhile is told of at the next wait.
//!
//! **npcd keeps nothing of this on disk.** After a restart of either side it asks the
//! world what there is, and waits again.

use std::future::pending;

use super::*;
use crate::engine::workspace::calls::{Failed, State};
use crate::engine::workspace::held::Held;
use crate::engine::workspace::{told, Ended, Workspace};

/// How long one waiting call lasts.
const A_CALL: Duration = Duration::from_secs(60);

/// How far apart two waiting calls begin at the least where the first told of no end: a
/// world may answer at once although nothing has ended, and is not asked without pause.
const BETWEEN: Duration = Duration::from_secs(2);

/// How long a world that does not answer is left alone, from the first time to the most.
const AWAY: (Duration, Duration) = (Duration::from_secs(2), Duration::from_secs(30));

/// How long a program in front is waited for before it goes on in the background. One
/// that `waits` is waited for as long as it runs.
const IN_FRONT: Duration = Duration::from_secs(120);

/// Why a character no longer waits for the program in front.
enum Front {
    /// Somebody wants it.
    Called,
    /// A job of its has ended.
    Ended,
    /// It has waited long enough.
    Long,
}

impl Runtime {
    /// Wait until `npc` is due a turn, which the end of a job makes it. `false` when it
    /// has been retired.
    pub(super) async fn wait_due_or_ended(&self, npc: u64) -> bool {
        loop {
            tokio::select! {
                due = self.scheduler.wait_due(npc) => return due,
                () = self.ended(npc) => {
                    self.scheduler.think_again(npc);
                }
            }
        }
    }

    /// Wait for the program in front, and say what came of it: its end, or that somebody
    /// wanted the character first, or that another job ended, or that it goes on without
    /// being waited for. `None` when the character has been retired.
    pub(super) async fn wait_in_front(&self, npc: u64) -> Option<String> {
        self.wait_in_front_for(npc, IN_FRONT).await
    }

    /// [`Self::wait_in_front`], for `most` at the most where the program does more than
    /// wait.
    pub(super) async fn wait_in_front_for(&self, npc: u64, most: Duration) -> Option<String> {
        let waits = self
            .workspaces
            .with(npc, |held| held.front.as_ref().is_some_and(|f| f.waits));
        let left = tokio::select! {
            alive = self.scheduler.called(npc) => {
                if !alive {
                    return None;
                }
                Front::Called
            }
            () = self.ended(npc) => Front::Ended,
            () = tokio::time::sleep(most), if !waits => Front::Long,
        };
        let ended = self.workspaces.with(npc, |held| held.front_ended());
        let front = match ended {
            true => None,
            false => self.leave_front(npc),
        };
        let mut lines = Vec::new();
        if matches!(left, Front::Called) {
            lines.push("You were called away from it: somebody wants you.".to_string());
        }
        if let Some(front) = front {
            lines.push(match (front.waits, left) {
                (true, _) => {
                    self.give_up(npc, &front.job).await;
                    format!("{} was stopped, as it only waited.", front.job)
                }
                (false, Front::Long) => format!(
                    "{} has run for {} and goes on in the background. You are called when it ends.",
                    front.job,
                    told::lasting(most.as_secs())
                ),
                (false, _) => format!("{} goes on in the background.", front.job),
            });
        }
        lines.extend(self.take_ends(npc));
        Some(lines.join("\n"))
    }

    /// Stop `job`, which did nothing but wait.
    async fn give_up(&self, npc: u64, job: &str) {
        if let Some(ws) = self.workspace_of(npc).await {
            // Refused, it has ended by itself.
            if let Err(Failed::Away(e)) = ws.stop(job).await {
                tracing::warn!(npc, job, "a program that waits was not stopped: {e}");
                return;
            }
        }
        self.workspaces.with(npc, |held| {
            held.gone(job);
            // What cut it short ends the row of them.
            held.rests.turned(false);
        });
    }

    /// Ask the world what `npc`'s jobs are, before a turn. What has ended since is told
    /// in that turn. A world that does not answer leaves them as they were.
    pub(super) async fn hear_of_jobs(&self, npc: u64) {
        let ws = self.workspace_of(npc).await;
        self.workspaces.with(npc, |held| {
            held.working = ws.is_some();
            held.front = None;
        });
        self.scheduler.limit_callers(npc, ws.is_some());
        let Some(ws) = ws else { return };
        if let Err(e) = self.ask_what_runs(npc, &ws).await {
            tracing::warn!(npc, "the workspace did not list its jobs: {e:?}");
        }
    }

    /// What `npc` is told of the jobs that have ended since it was last told, and what
    /// runs on. `None` when none has.
    pub(super) fn take_ends(&self, npc: u64) -> Option<String> {
        self.workspaces.with(npc, Held::take_ends)
    }

    /// Whether among the jobs that have ended and were not told of is one the world says
    /// cannot wait.
    pub(super) fn has_pressing_ends(&self, npc: u64) -> bool {
        self.workspaces
            .with(npc, |held| held.ended.iter().any(|e| e.pressing))
    }

    /// Wait until jobs of `npc`'s have ended that it is to be called for, those that end
    /// close together as one. Only once for the same: until they are told
    /// ([`Self::take_ends`]) this waits for ever.
    async fn ended(&self, npc: u64) {
        let mut away = AWAY.0;
        loop {
            let Some(ws) = self.workspace_of(npc).await else {
                // Its world may be attached while it waits.
                tokio::time::sleep(A_CALL).await;
                continue;
            };
            let (called, tell_at, known, running) = self.workspaces.with(npc, |held| {
                (held.called, held.tell_at, held.known, held.running())
            });
            if called {
                return pending().await;
            }
            if let Some(at) = tell_at {
                tokio::time::sleep_until(at.into()).await;
                // Those that ended meanwhile are told with them.
                if let (false, Ok(more)) =
                    (running.is_empty(), ws.wait(&running, Duration::ZERO).await)
                {
                    self.workspaces
                        .with(npc, |held| held.end(more, Instant::now()));
                }
                self.workspaces.with(npc, |held| held.call(Instant::now()));
                return;
            }
            let heard = match (known, running.is_empty()) {
                (false, _) => self.ask_what_runs(npc, &ws).await,
                // Nothing runs, and only a turn of its own starts anything.
                (true, true) => return pending().await,
                (true, false) => {
                    let asked = Instant::now();
                    match ws.wait(&running, A_CALL).await {
                        Ok(ended) => {
                            let none = !ended.iter().any(|e| running.contains(&e.job));
                            self.workspaces
                                .with(npc, |held| held.end(ended, Instant::now()));
                            if none {
                                tokio::time::sleep_until((asked + BETWEEN).into()).await;
                            }
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                }
            };
            match heard {
                Ok(()) => away = AWAY.0,
                Err(e) => {
                    tracing::warn!(npc, "the workspace was not waited on: {e:?}");
                    self.workspaces.with(npc, |held| held.known = false);
                    tokio::time::sleep(away).await;
                    away = (away * 2).min(AWAY.1);
                }
            }
        }
    }

    /// Have the world's list of `npc`'s jobs. One that npcd held for running and that
    /// runs no more has ended.
    async fn ask_what_runs(&self, npc: u64, ws: &Workspace) -> Result<(), Failed> {
        let jobs = ws.list().await?;
        let over: Vec<String> = self.workspaces.with(npc, |held| {
            let runs = |name: &String| jobs.iter().any(|j| j.job == *name && j.runs());
            held.running().into_iter().filter(|n| !runs(n)).collect()
        });
        let listed: Vec<String> = over
            .iter()
            .filter(|n| jobs.iter().any(|j| j.job == **n))
            .cloned()
            .collect();
        let mut ended: Vec<Ended> = match listed.is_empty() {
            true => Vec::new(),
            false => ws.wait(&listed, Duration::ZERO).await?,
        };
        // One the world does not know of any more: it began anew, and its jobs with it.
        for job in over {
            if !ended.iter().any(|e| e.job == job) {
                let how = jobs
                    .iter()
                    .find(|j| j.job == job)
                    .and_then(|j| match j.state {
                        State::Ended(how) => Some(how),
                        State::Running | State::Paused => None,
                    });
                ended.push(Ended::unseen(job, how));
            }
        }
        self.workspaces
            .with(npc, |held| held.listed(jobs, ended, Instant::now()));
        Ok(())
    }
}
