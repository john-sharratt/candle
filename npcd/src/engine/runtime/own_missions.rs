//! What a character of a world with a workspace does with its own mission
//! (`docs/world_workspace.md` §3).
//!
//! It carries one at a time, lodged by its owner or set by itself, and nobody but itself
//! signs a step off or ends it. An ended one is out of its prompt with the next turn, and
//! its journal keeps what came of it ([`Runtime::close_chapter`]).

use super::*;
use crate::authority::ops::OpReply;
use crate::engine::mission::{Origin as LodgedBy, StepOutcome, Todo};
use crate::engine::tools::list_arg;
use crate::engine::workspace::mission_acts::{
    row, ENDED_DONE, ENDED_NOT_DONE, MISSION_ADD, MISSION_CANCEL, MISSION_DONE,
};

/// What one that carries no mission is told when it would change or end one.
const NONE_CARRIED: &str = "You carry no mission.";

/// What one that carries a mission is told when it would set itself another.
const ONE_AT_A_TIME: &str = "You carry a mission already. End that one first.";

/// What is said when the world that keeps the mission did not take it.
const NOT_TAKEN: &str = "Nothing was done: your mission could not be changed. Try again in a \
                         moment.";

impl Runtime {
    /// Make `act`, a mission act, and say what came of it. `call` is the call as it was
    /// written, which is counted when it is refused again and again.
    pub(super) async fn own_mission_act(&self, npc: u64, act: &Act, call: &str) -> Recorded {
        let did = self.changed_own_mission(npc, act).await;
        self.recorded_own(npc, row(act), call, did)
    }

    /// The record of an act that npcd keeps for `npc` itself, whose `row` is how the feed
    /// names it: what it `did`, or why not and what comes of being refused that again.
    pub(super) fn recorded_own(
        &self,
        npc: u64,
        row: String,
        call: &str,
        did: Result<String, String>,
    ) -> Recorded {
        let (landed, answer) = match did {
            Ok(answer) => {
                self.workspaces.with(npc, |held| held.refusals.landed(call));
                (true, answer)
            }
            Err(why) => match self.refuse(npc, call) {
                Some(again) => (false, format!("{why}\n{again}")),
                None => (false, why),
            },
        };
        let mark = if landed { LANDED } else { REFUSED };
        Recorded {
            feed: format!("{row} {mark} {answer}"),
            answer,
            landed,
            departing: false,
        }
    }

    /// Change, end or set `npc`'s mission as `act` says. What it is told, or why not.
    async fn changed_own_mission(&self, npc: u64, act: &Act) -> Result<String, String> {
        let said = |name: &str| -> Result<String, String> {
            let text = act.args.get(name).and_then(Value::as_str).unwrap_or("");
            match text.trim() {
                "" => Err(format!("Nothing was done: say `{name}`.")),
                text => Ok(text.to_string()),
            }
        };
        let Some((hosted, body)) = self.body_of(npc) else {
            return Err(NONE_CARRIED.into());
        };
        let carried = hosted.sim(|s| s.missions.active(&body).cloned());
        if act.tool == MISSION_ADD.name {
            if carried.is_some() {
                return Err(ONE_AT_A_TIME.into());
            }
            let steps = list_arg(&act.args, "steps").unwrap_or_default();
            let todo = steps.into_iter().map(Todo::new).collect();
            let mission = Mission::new(said("brief")?, todo, LodgedBy::Lodged { by: body });
            let op = WorldOp::Lodge {
                npc,
                mission: Box::new(mission),
                start: true,
            };
            return match self.kept(&hosted, op).await? {
                OpReply::Lodged { refused: false, .. } => Ok("It is your mission now.".into()),
                _ => Err(NOT_TAKEN.into()),
            };
        }
        let Some(mut mission) = carried else {
            return Err(NONE_CARRIED.into());
        };
        let (outcome, notes, ended) = if act.tool == MISSION_DONE.name {
            // A critical step is signed by an authorizer, never by ending the mission
            // (`docs/npc_conversations.md` §7.1).
            if let Some(step) = mission.todo.iter().find(|t| t.critical && !t.done) {
                return Err(format!(
                    "It is not done: \"{}\" waits for the yes of somebody who may give it.",
                    step.text
                ));
            }
            (Verdict::Pass, said("found")?, ENDED_DONE)
        } else if act.tool == MISSION_CANCEL.name {
            (Verdict::Fail, said("why")?, ENDED_NOT_DONE)
        } else {
            let named = said("step")?;
            let Some(step) = mission.step_named(&named).map(String::from) else {
                return Err(match mission.steps_to_tick().as_slice() {
                    [] => "Your mission has no step left to tick off.".into(),
                    left => format!(
                        "No step still to do is called that. These are: {}",
                        left.join("; ")
                    ),
                });
            };
            let op = WorldOp::Step {
                npc,
                done: Some(step.clone()),
                outcome: Some(StepOutcome::Achieved),
                add: None,
            };
            return match self.kept(&hosted, op).await? {
                OpReply::Stepped {
                    ticked: Some(true), ..
                } => {
                    mission.check_off(&step, StepOutcome::Achieved);
                    Ok(match mission.own_steps().find(|t| !t.done) {
                        Some(next) => format!("Ticked off. Next: {}", next.text.trim()),
                        None => "Ticked off. It was the last step.".into(),
                    })
                }
                _ => Err(NOT_TAKEN.into()),
            };
        };
        let op = WorldOp::Report {
            npc,
            outcome,
            notes,
        };
        match self.kept(&hosted, op).await? {
            OpReply::Done { ok: true } => Ok(ended.into()),
            _ => Err(NOT_TAKEN.into()),
        }
    }

    /// Have `op` made where the world's missions are kept.
    async fn kept(&self, hosted: &Hosted, op: WorldOp) -> Result<OpReply, String> {
        self.world_write(hosted.id(), op).await.map_err(|e| {
            tracing::warn!("a mission could not be changed: {e:#}");
            NOT_TAKEN.to_string()
        })
    }
}
