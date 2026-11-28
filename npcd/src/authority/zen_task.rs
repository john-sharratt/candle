//! The task acts and their tending, where the world runs
//! (`docs/mission_templates.md` §7, `docs/drone_hall.md` §4): a drone's
//! `research`, `task_reply` and `task_nudge` become `repo_task_start` (as a
//! researcher), `repo_task_reply` and `repo_task_nudge` on zend's `/v1/mcp`,
//! sent through a gateway to zend's group as Zen — the identity `service:zen`
//! (`docs/mcp_file_tools.md` §4), which the member states and the gateway
//! believes from a member's socket, as zend's own calls to npcd are made.
//!
//! Every [`POLL_EVERY`], off the decode path: each carried mission that runs a
//! task and has none has it started, its brief word for word as the prompt
//! and its routine's role as the role; then each carried mission's task and
//! each research task its carrier started is asked how it stands
//! (`job_status`, `wait_s: 0`). What changed is posted on the carrier's
//! handset from [`FROM`]; a task that reports done signs its mission's task
//! step off, and a mission that runs its task is handed in with the task's
//! answer.
//!
//! **A suspended carrier is held still here too**: its acts are refused, and
//! its task is neither asked after nor posted to until it is let go.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use axum::http::{header, HeaderName, HeaderValue, Method};
use cluster::member::AppMember;
use futures::stream::{self, StreamExt};
use host::cluster::up::send_to_group;
use mcp_server::http::VERSION_HEADER;
use mcp_server::protocol::MODERN;
use serde_json::Value;
use tokio::time::{interval, MissedTickBehavior};
use web::auth::forwarded::{PROVIDER, USER};
use web::cluster::service_key::{subject, SERVICE_PROVIDER};

use crate::api::now_ms;
use crate::engine::act::Act;
use crate::engine::mission::Outcome as Verdict;
use crate::engine::runtime::{Recorded, Runtime, LANDED, REFUSED};
use crate::engine::zen_task::request::{
    answer_of, digest, done_seen, handle_in, news, news_of, rpc, slug, standing_of, start_call,
    status_call, task_answer, thread_for, zend_call, Standing, ZEND_MCP,
};
use crate::engine::zen_task::{task_grants, Task};
use crate::sim::phone::{Kind as ThreadKind, Said, Who};
use crate::sim::Sim;

/// The app whose members serve zend's `/v1/mcp`: the group a call is sent to.
pub const ZEND_APP: &str = "zend";

/// The service a drone's task is Zen's as: `service:zen`.
pub const ZEN_SERVICE: &str = "zen";

/// Who a task's news comes from on the carrier's handset: Zen's coding
/// service, kept apart from the moon's character Zen, whose thread with the
/// carrier is its own.
pub const FROM: &str = "Zen Code";

/// The service's id on the threads it posts on.
pub const FROM_ID: &str = "service:zen";

/// How often each carried mission's task is asked how it stands.
pub const POLL_EVERY: Duration = Duration::from_secs(15);

/// How long one call to zend may take.
const ANSWER_WITHIN: Duration = Duration::from_secs(30);

/// The headers a call to zend carries: Zen's identity as a member states it,
/// no email, and the 2026-07-28 protocol, which keeps no session to open.
pub fn zen_headers() -> Vec<(HeaderName, HeaderValue)> {
    let sub = subject(ZEN_SERVICE);
    [
        (USER, sub.as_str()),
        (PROVIDER, SERVICE_PROVIDER),
        (VERSION_HEADER, MODERN),
        (
            header::ACCEPT.as_str(),
            "application/json, text/event-stream",
        ),
        (header::CONTENT_TYPE.as_str(), "application/json"),
    ]
    .into_iter()
    .filter_map(|(k, v)| {
        Some((
            HeaderName::from_bytes(k.as_bytes()).ok()?,
            HeaderValue::from_str(v).ok()?,
        ))
    })
    .collect()
}

/// `tool` with `args` called on zend as Zen, on behalf of `thread`: the
/// answer's text, or why there is none.
pub(crate) async fn call_zend(
    member: &AppMember,
    tool: &str,
    args: &Value,
    thread: &str,
) -> Result<String, String> {
    // Towards zend's group, not up this member's own stream: a gateway routes
    // that one on npcd's site, where `/v1/mcp` is nobody's.
    call_as_zen(
        member,
        ZEND_APP,
        ZEND_MCP,
        ANSWER_WITHIN,
        tool,
        args,
        thread,
    )
    .await
}

/// `tool` with `args` called as Zen on the MCP server at `path` of `app`'s
/// group, on behalf of `session`, answered within `within`: the answer's
/// text, or why there is none.
pub(crate) async fn call_as_zen(
    member: &AppMember,
    app: &str,
    path: &str,
    within: Duration,
    tool: &str,
    args: &Value,
    session: &str,
) -> Result<String, String> {
    let body = rpc(tool, args, session).to_string().into_bytes();
    let reply = send_to_group(
        member,
        app,
        Method::POST,
        path,
        &zen_headers(),
        body,
        Some(within),
    )
    .await
    .map_err(|e| format!("{app} could not be reached: {e:#}"))?;
    answered(reply.status, &reply.body)
}

/// A reply's answer: [`answer_of`] its body when zend took the call, and when
/// the gateway or zend refused it, the status it was refused with — a refusal
/// often carries no body, and "nothing readable" would hide why.
fn answered(status: u16, body: &[u8]) -> Result<String, String> {
    if (200..300).contains(&status) {
        return answer_of(body);
    }
    let said = String::from_utf8_lossy(body);
    Err(match said.trim() {
        "" => format!("the call was refused with status {status}"),
        said => format!("the call was refused with status {status}: {said}"),
    })
}

fn recorded(act: &Act, landed: bool, answer: String) -> Recorded {
    let first = answer.lines().next().unwrap_or_default().to_string();
    Recorded {
        feed: match landed {
            true => format!("{} {LANDED} {first}", act.summary()),
            false => format!("{} {REFUSED} {first}", act.summary()),
        },
        answer,
        landed,
        departing: false,
    }
}

impl Runtime {
    /// A task act made for `npc`: the zend call it stands for, as Zen.
    pub(crate) async fn zen_task_act(&self, npc: u64, act: &Act) -> Recorded {
        if self.scheduler.is_suspended(npc) {
            return recorded(
                act,
                false,
                "You are held still: nothing you do reaches anyone.".into(),
            );
        }
        let Some((hosted, body)) = self.body_of(npc) else {
            return recorded(act, false, "You have no body here to do that with.".into());
        };
        if !task_grants(&hosted, &body).iter().any(|g| g == act.tool) {
            return recorded(
                act,
                false,
                "Nothing you carry has work for Zen's workers: a task is driven only on a \
                 mission that says so."
                    .into(),
            );
        }
        let Some(member) = self.standing.member().cloned() else {
            return recorded(
                act,
                false,
                "Zen cannot be reached from here: this house is on no cluster.".into(),
            );
        };
        let (chapter, handle) = hosted.sim(|s| {
            (
                s.missions.chapter(&body),
                s.missions
                    .active(&body)
                    .and_then(|m| m.task.as_ref().map(|t| t.handle.clone())),
            )
        });
        let thread = thread_for(npc, chapter);
        let (tool, args) = match zend_call(act.tool, &act.args, &thread, handle.as_deref()) {
            Ok(call) => call,
            Err(why) => return recorded(act, false, why),
        };
        let text = match call_zend(&member, tool, &args, &thread).await {
            Ok(text) => text,
            Err(why) => return recorded(act, false, format!("Zen refused it: {why}")),
        };
        let now = now_ms();
        if act.tool == "research" {
            let Some(handle) = handle_in(&text, &thread) else {
                return recorded(act, false, format!("Zen did not start it: {text}"));
            };
            hosted.with_sim(|s| {
                s.missions.with_active(&body, |m| {
                    // Started is running: its carrier rests on it until it
                    // answers.
                    m.research.push(started(handle, now));
                });
            });
        }
        let line = text.lines().next().unwrap_or_default().to_string();
        hosted.with_sim(|s| {
            s.missions.directed(&body, now);
            s.missions.observe(&body, &line);
        });
        recorded(act, true, text)
    }

    /// Start the task of every carried mission that runs one and has none
    /// yet, in the worlds this member writes (`docs/drone_hall.md` §4): its
    /// brief, word for word, as the prompt, as the role its routine names.
    pub async fn start_run_tasks(&self, member: &AppMember) {
        for run in self.unstarted_tasks() {
            let (tool, args) = start_call(&run.thread, &run.name, &run.prompt, &run.role);
            let answer = call_zend(member, tool, &args, &run.thread).await;
            let Some(hosted) = self.hosted.get(&run.world) else {
                continue;
            };
            if !self.standing.writes(&run.world) {
                continue;
            }
            let started_as = match answer {
                Ok(text) => handle_in(&text, &run.thread).ok_or(text),
                Err(why) => Err(why),
            };
            match started_as {
                Ok(handle) => {
                    tracing::info!(npc = run.npc, %handle, role = %run.role, "a mission's task started");
                    hosted.with_sim(|s| {
                        s.missions.set_task(&run.body, started(handle, now_ms()));
                    });
                }
                Err(why) => {
                    tracing::warn!(npc = run.npc, "a mission's task was not started: {why}");
                    hosted.with_sim(|s| {
                        s.missions.with_active(&run.body, |m| {
                            m.start_refused = Some(why.clone());
                        });
                        s.missions.observe(
                            &run.body,
                            format!(
                                "the mission's task could not be started: {why}. Report it \
                                 stuck with that."
                            ),
                        );
                    });
                }
            }
        }
    }

    /// Every carried mission in a world this member writes that runs a task
    /// and has none started, nor been refused one.
    fn unstarted_tasks(&self) -> Vec<Unstarted> {
        let mut runs = Vec::new();
        for world in self.hosted.ids() {
            if !self.standing.writes(&world) {
                continue;
            }
            let Some(hosted) = self.hosted.get(&world) else {
                continue;
            };
            for (npc, body) in self.bodies.in_world(&world) {
                if self.scheduler.is_suspended(npc) {
                    continue;
                }
                let found = hosted.sim(|s| {
                    let m = s.missions.active(&body)?;
                    let role = m.runs.clone()?;
                    (m.task.is_none() && m.start_refused.is_none()).then(|| {
                        (
                            role,
                            m.prompt.clone(),
                            m.agendum.as_ref().map(|a| a.title.clone()),
                            s.missions.chapter(&body),
                        )
                    })
                });
                let Some((role, prompt, title, chapter)) = found else {
                    continue;
                };
                let name = slug(title.as_deref().unwrap_or(&prompt))
                    .unwrap_or_else(|| "mission".to_string());
                runs.push(Unstarted {
                    world: world.clone(),
                    npc,
                    body,
                    thread: thread_for(npc, chapter),
                    name,
                    prompt,
                    role,
                });
            }
        }
        runs
    }

    /// Ask after every carried mission's task in the worlds this member
    /// writes, and pass on what changed.
    ///
    /// **The tasks are asked after together**, [`AT_ONCE`] at a time: one call
    /// may take [`ANSWER_WITHIN`], and asked one after another a single slow
    /// zend held every other task's news behind it. Each answer is taken in
    /// as it comes — news is posted in the order the answers land — after
    /// looking again whether this member still writes the world and the
    /// carrier is still let go: either may have changed while it was asked.
    pub async fn tend_zen_tasks(&self, member: &AppMember) {
        let asks = self.carried_tasks();
        tend(
            asks,
            AT_ONCE,
            |ask: &Carried| {
                let (tool, args) = status_call(&ask.handle);
                let thread = ask.thread.clone();
                async move { call_zend(member, tool, &args, &thread).await }
            },
            |ask, answer| match answer {
                Ok(text) => self.take_news(&ask, &text),
                Err(why) => tracing::warn!(
                    world = ask.world,
                    npc = ask.npc,
                    handle = %ask.handle,
                    "a mission's task could not be asked after: {why}"
                ),
            },
        )
        .await;
    }

    /// Every task carried in a world this member writes, by a carrier let go:
    /// each mission's own, and the research its carrier started for it.
    fn carried_tasks(&self) -> Vec<Carried> {
        let mut asks = Vec::new();
        for world in self.hosted.ids() {
            if !self.standing.writes(&world) {
                continue;
            }
            let Some(hosted) = self.hosted.get(&world) else {
                continue;
            };
            for (npc, body) in self.bodies.in_world(&world) {
                if self.scheduler.is_suspended(npc) {
                    continue;
                }
                let carried: Vec<(String, Of, u64)> = hosted.sim(|s| {
                    let chapter = s.missions.chapter(&body);
                    s.missions
                        .active(&body)
                        .map(|m| {
                            let own = m.task.iter().map(|t| (t.handle.clone(), Of::Mission));
                            let research = m
                                .research
                                .iter()
                                .filter(|t| t.running)
                                .map(|t| (t.handle.clone(), Of::Research));
                            own.chain(research)
                                .map(|(h, of)| (h, of, chapter))
                                .collect()
                        })
                        .unwrap_or_default()
                });
                for (handle, of, chapter) in carried {
                    asks.push(Carried {
                        world: world.clone(),
                        npc,
                        body: body.clone(),
                        thread: thread_for(npc, chapter),
                        handle,
                        of,
                    });
                }
            }
        }
        asks
    }

    /// Take in what `ask`'s task said, `text`, if this member still writes its
    /// world and its carrier is still let go.
    fn take_news(&self, ask: &Carried, text: &str) {
        if !self.standing.writes(&ask.world) || self.scheduler.is_suspended(ask.npc) {
            return;
        }
        let Some(hosted) = self.hosted.get(&ask.world) else {
            return;
        };
        hosted.with_sim(|s| match ask.of {
            Of::Mission => post_news(s, &ask.body, ask.npc, &ask.handle, text),
            Of::Research => post_research(s, &ask.body, ask.npc, &ask.handle, text),
        });
    }
}

/// How many carried tasks are asked after at once.
const AT_ONCE: usize = 4;

/// A task just started at `now`: running, with no news heard yet.
fn started(handle: String, now: u64) -> Task {
    Task {
        handle,
        heard: 0,
        running: true,
        since_ms: now,
    }
}

/// Whose a tended task is: the mission's own, or research its carrier started.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Of {
    Mission,
    Research,
}

/// A task carried by a mission, to be asked after.
struct Carried {
    world: String,
    npc: u64,
    body: String,
    thread: String,
    handle: String,
    of: Of,
}

/// A mission's task to start: where, its name, its prompt and its role.
struct Unstarted {
    world: String,
    npc: u64,
    body: String,
    thread: String,
    name: String,
    prompt: String,
    role: String,
}

/// Ask after each of `asks` through `call`, at most `at_once` in flight, and
/// hand each answer to `apply` as it lands.
async fn tend<A, T, Fut>(
    asks: Vec<A>,
    at_once: usize,
    call: impl Fn(&A) -> Fut,
    mut apply: impl FnMut(A, T),
) where
    Fut: Future<Output = T>,
{
    let mut answers = stream::iter(asks.into_iter().map(|ask| {
        let asked = call(&ask);
        async move { (ask, asked.await) }
    }))
    .buffer_unordered(at_once.max(1));
    while let Some((ask, answer)) = answers.next().await {
        apply(ask, answer);
    }
}

/// What a task's `text` says, taken into `s` for its carrier `body`: its
/// step signed off when it reports done, and news of it posted on the
/// carrier's handset from [`FROM`] once — and only news, never the counters
/// of its running turn, which change on every look.
fn post_news(s: &mut Sim, body: &str, npc: u64, handle: &str, text: &str) {
    let standing = standing_of(text, handle);
    let said = news_of(text, handle);
    let said_digest = digest(&said);
    // Every look, news or none: the carrier rests while it runs, and is woken
    // by the look that finds it asking, stuck, failed or done.
    s.missions.task_running(body, standing == Standing::Running);
    if standing == Standing::Done && s.missions.task_done(body) {
        let answer = task_answer(text, handle);
        s.missions
            .observe(body, done_seen(handle, answer.as_deref()));
        // **A mission that runs its task is handed in with the task's own
        // answer** (`docs/drone_hall.md` §4): its carrier does not summarise
        // a worker's findings for whoever posted it.
        if s.missions.active(body).is_some_and(|m| m.runs.is_some()) {
            let answer = answer
                .filter(|a| !a.trim().is_empty())
                .unwrap_or_else(|| format!("{handle} finished and answered nothing."));
            if s.missions
                .report(body, Verdict::Pass, &answer, Some(answer.clone()))
                .is_some()
            {
                tracing::info!(npc, %handle, "a mission handed in with its task's answer");
            }
            return;
        }
    }
    if !s.missions.is_news(body, said_digest) {
        return;
    }
    // Noted as heard only once it is posted: a post that fails is tried again
    // on the next look.
    if let Err(why) = to_handset(s, body, &news(&said)) {
        tracing::warn!(npc, "a task's news could not be posted: {why}");
        return;
    }
    s.missions.heard(body, said_digest);
    let now = now_ms();
    s.missions.with_active(body, |m| {
        if let Some(t) = m.task.as_mut() {
            t.since_ms = now;
        }
    });
    match standing {
        Standing::Failed => {
            s.missions.observe(body, format!("{handle} failed"));
        }
        Standing::Stuck => s.missions.observe(
            body,
            format!("{handle} is stuck: it waits for `task_reply` to say how to go on"),
        ),
        Standing::Asking => s.missions.observe(
            body,
            format!("{handle} asks a question: answer it with `task_reply`"),
        ),
        Standing::Running | Standing::Done => {}
    }
}

/// Post `text` on the carrier `body`'s handset from [`FROM`]: on a standing
/// thread of its own, named for the service — news the carrier's mind loop
/// reads and answers, never a direct thread, which would be a conversation
/// with a party that is no one to talk to.
fn to_handset(s: &mut Sim, body: &str, text: &str) -> Result<(), String> {
    let id = match s.threads.by_kind_for(body, ThreadKind::Group, FROM) {
        Some(t) => t.id.clone(),
        None => {
            let me = Who::new(body, s.roster_name(body).unwrap_or(body));
            s.threads
                .open_standing(FROM, &[me, Who::new(FROM_ID, FROM)])
        }
    };
    s.threads
        .send_on(&id, FROM_ID, Said::words(text))
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// What research `handle`'s `text` says, taken into `s` for its carrier
/// `body`: nothing while it runs; once it settles — answered, stuck, failed —
/// what it said posted on the carrier's handset, the research no longer
/// running, and the carrier woken to give it on (`docs/drone_hall.md` §4).
fn post_research(s: &mut Sim, body: &str, npc: u64, handle: &str, text: &str) {
    let standing = standing_of(text, handle);
    if standing == Standing::Running {
        return;
    }
    let said = match (standing, task_answer(text, handle)) {
        (Standing::Done, Some(answer)) if !answer.trim().is_empty() => format!(
            "Research {handle} answered:\n{}\nGive your task what it needs of this with \
             `task_reply`.",
            news(&answer)
        ),
        (Standing::Done, _) => {
            format!("Research {handle} finished and found nothing it could report.")
        }
        _ => format!(
            "Research {handle} did not answer:\n{}",
            news(&news_of(text, handle))
        ),
    };
    if let Err(why) = to_handset(s, body, &said) {
        tracing::warn!(npc, "research's answer could not be posted: {why}");
        return;
    }
    s.missions.with_active(body, |m| {
        if let Some(t) = m.research.iter_mut().find(|t| t.handle == handle) {
            t.running = false;
        }
        m.answered = true;
    });
}

/// Tend the carried missions' tasks for `member` until the process stops.
pub async fn run(rt: Arc<Runtime>, member: Arc<AppMember>) {
    let mut tick = interval(POLL_EVERY);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        tick.tick().await;
        if rt.stopping() {
            return;
        }
        rt.start_run_tasks(&member).await;
        rt.tend_zen_tasks(&member).await;
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use npc_map::world::Where;
    use tempfile::TempDir;
    use tokio::time::{sleep, Instant};

    use super::*;
    use crate::authority::Role;
    use crate::engine::mission::{Mission, Origin, Todo};
    use crate::engine::zen_task::TASK_STEP;
    use crate::mind::Mind;

    const ROOMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../npc-map/maps");
    const WORLD: &str = "creators-vault";
    const HANDLE: &str = "task:mission-1-0/fix-door";

    /// A refused call says the status it was refused with, body or none; a
    /// call zend took is read for its answer.
    #[test]
    fn a_refused_call_says_its_status() {
        assert_eq!(
            answered(403, b""),
            Err("the call was refused with status 403".to_string())
        );
        assert_eq!(
            answered(503, b"no member is ready\n"),
            Err("the call was refused with status 503: no member is ready".to_string())
        );
        assert_eq!(
            answered(
                200,
                br#"{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"two members"}]}}"#
            ),
            Ok("two members".to_string())
        );
    }

    /// **Eight tasks are asked after four at a time**: each call taking 30 s,
    /// half land at 30 s and half at 60 s, and never more than four are in
    /// flight at once.
    #[tokio::test(start_paused = true)]
    async fn tasks_are_asked_after_four_at_a_time() {
        let in_flight = AtomicUsize::new(0);
        let most = AtomicUsize::new(0);
        let started = Instant::now();
        let mut landed = Vec::new();
        tend(
            (0..8).collect::<Vec<u32>>(),
            4,
            |_| async {
                let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                most.fetch_max(now, Ordering::SeqCst);
                sleep(Duration::from_secs(30)).await;
                in_flight.fetch_sub(1, Ordering::SeqCst);
            },
            |ask, ()| landed.push((ask, started.elapsed().as_secs())),
        )
        .await;
        assert_eq!(most.load(Ordering::SeqCst), 4);
        let at = |secs| landed.iter().filter(|(_, t)| *t == secs).count();
        assert_eq!((at(30), at(60), landed.len()), (4, 4, 8));
    }

    fn coding() -> Mission {
        Mission::new(
            "Fix the door sensor's build.",
            vec![Todo::new(TASK_STEP)],
            Origin::Standing {
                id: "fix-door".into(),
                room: "vault-casting/band-one".into(),
            },
        )
        .running("coder")
    }

    /// A daemon hosting the vault, its drone carrying a task.
    fn carrying() -> (TempDir, Arc<Runtime>) {
        let dir = TempDir::new().unwrap();
        let rt = Runtime::new(Mind::new(None), dir.path()).unwrap();
        let hosted = rt.host(WORLD, Path::new(ROOMS)).unwrap();
        hosted.with(|w| {
            w.enter("drone", "Wick", Where::new("vault-casting", "green-room"))
                .unwrap()
        });
        hosted.with_sim(|s| {
            s.missions.assign("drone", coding());
            s.missions.set_task("drone", started(HANDLE.into(), 1));
        });
        (dir, rt)
    }

    fn ask() -> Carried {
        Carried {
            world: WORLD.into(),
            npc: 7,
            body: "drone".into(),
            thread: "t".into(),
            handle: HANDLE.into(),
            of: Of::Mission,
        }
    }

    /// **A mission that runs its task is handed in with the task's answer**,
    /// word for word, the moment the task is seen done: its carrier carries
    /// nothing more, and the report is the worker's.
    #[tokio::test]
    async fn a_running_mission_is_handed_in_with_its_tasks_answer() {
        let (_dir, rt) = carrying();
        let done = format!(
            "{HANDLE}: done\n{HANDLE} — done. Its answer:\nThe sensor's build pinned an old \
             toolchain; it is pinned to the current one now, and its tests pass.\n\nJournal \
             entries:\n\nT:x#1"
        );
        rt.take_news(&ask(), &done);
        let hosted = rt.hosted.get(WORLD).unwrap();
        let (carried, answer) = hosted.sim(|s| {
            (
                s.missions.active("drone").is_some(),
                s.missions.done("drone").and_then(|m| m.answer.clone()),
            )
        });
        assert!(!carried, "handed in");
        assert_eq!(
            answer.as_deref(),
            Some(
                "The sensor's build pinned an old toolchain; it is pinned to the current one \
                 now, and its tests pass."
            )
        );
    }

    /// **Research's answer reaches its carrier and wakes it**: posted on its
    /// handset once it settles, the research no longer running, and the
    /// mission waiting on the carrier to give it on — nothing while it runs.
    #[tokio::test]
    async fn researchs_answer_reaches_its_carrier_and_wakes_it() {
        const RESEARCH: &str = "task:t/research-which-api";
        let (_dir, rt) = carrying();
        let hosted = rt.hosted.get(WORLD).unwrap();
        hosted.with_sim(|s| {
            s.missions.task_running("drone", false);
            s.missions.with_active("drone", |m| {
                m.research.push(started(RESEARCH.into(), 1));
            });
        });
        assert!(hosted.sim(|s| s.rests_on_work("drone")), "research is out");
        let research = Carried {
            handle: RESEARCH.into(),
            of: Of::Research,
            ..ask()
        };
        rt.take_news(&research, &format!("{RESEARCH}: running — 10s"));
        assert_eq!(posted(&rt), 0, "nothing while it runs");

        rt.take_news(
            &research,
            &format!("{RESEARCH}: done\n{RESEARCH} — done. Its answer:\nVersion 2, in sonos.rs"),
        );
        assert_eq!(posted(&rt), 1);
        let said = hosted.sim(|s| {
            s.threads
                .of("drone")
                .iter()
                .flat_map(|t| t.messages.iter())
                .find(|m| m.from == FROM_ID)
                .map(|m| m.text.clone())
        });
        assert_eq!(
            said.as_deref(),
            Some(
                "Research task:t/research-which-api answered:\nVersion 2, in sonos.rs\nGive your \
                 task what it needs of this with `task_reply`."
            )
        );
        assert!(
            !hosted.sim(|s| s.rests_on_work("drone")),
            "woken to give it on"
        );
    }

    /// The lines on the carrier's thread from Zen Code.
    fn posted(rt: &Runtime) -> usize {
        rt.hosted.get(WORLD).unwrap().sim(|s| {
            s.threads
                .of("drone")
                .iter()
                .flat_map(|t| t.messages.iter())
                .filter(|m| m.from == FROM_ID)
                .count()
        })
    }

    /// **An answer posts one line on the carrier's thread, once**; none when
    /// the world has turned replica while it was asked, or the carrier was
    /// held still.
    #[tokio::test]
    async fn an_answer_is_posted_once_where_the_world_is_still_written() {
        let said = format!("{HANDLE}: question — which door?");
        let (_dir, rt) = carrying();
        rt.take_news(&ask(), &said);
        rt.take_news(&ask(), &said);
        assert_eq!(posted(&rt), 1, "once");

        let (_dir, rt) = carrying();
        rt.standing.set_role(WORLD, Role::Replica, 0);
        rt.take_news(&ask(), &said);
        assert_eq!(posted(&rt), 0, "the world turned replica");

        let (_dir, rt) = carrying();
        rt.scheduler.wake(7, 0, 0);
        rt.scheduler.suspend(7, true);
        rt.take_news(&ask(), &said);
        assert_eq!(posted(&rt), 0, "the carrier is held still");
    }

    /// **A drone calls zend as Zen**: `service:zen` from the service-key
    /// provider, no email, in the protocol that keeps no session.
    #[test]
    fn a_drone_calls_as_zen() {
        let h = zen_headers();
        let get = |name: &str| {
            h.iter()
                .find(|(k, _)| k.as_str() == name)
                .map(|(_, v)| v.to_str().unwrap().to_string())
        };
        assert_eq!(get("x-tokera-user").as_deref(), Some("service:zen"));
        assert_eq!(get("x-tokera-provider").as_deref(), Some("service-key"));
        assert_eq!(get("x-tokera-email"), None);
        assert_eq!(get("mcp-protocol-version").as_deref(), Some(MODERN));
    }
}
