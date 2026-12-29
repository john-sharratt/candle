//! A member's jobs, sent to an agent (§11.5).
//!
//! While any of the member's sockets is admitted, a job goes up a stream to
//! `group:agent` and the gateway picks the agent (§11.3). Cut off from every
//! cluster, the member reaches no agent but one in its own process —
//! `motherd --agent` — and sends the job straight to it. With neither, the
//! job fails with [`AgentError::NoAgent`]: a zend tool reports `no_agent` to
//! the model, and a publish waits and tries again. That is the deployment, not
//! a fallback: a member given `--cluster` never runs a job on its own
//! checkout.
//!
//! [`Agents::run`] waits for the job and fetches its log; [`Agents::push`]
//! carries a push's bundle and answers how each ref came out;
//! [`Agents::fetch`] brings back what origin holds and the objects the member
//! lacks.
//!
//! An admin watches the agents through the same streams (§11.7):
//! [`Agents::listing`] names every agent the gateway admitted, and
//! [`Agents::jobs_of`], [`Agents::wait`], [`Agents::tail`],
//! [`Agents::read_log`], [`Agents::cancel`] and [`Agents::switch`] address one
//! of them by its node.

use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::{header, Method, Request, StatusCode};
use cluster::gateway::{
    state_name, AgentRepo, AgentRow, AGENTS_PATH, LINEAGE_HEADER, NODE_HEADER, PUSH_HEADER,
    REPO_HEADER, TOOLCHAIN_HEADER, WORKSPACE_HEADER,
};
use cluster::log_read::{LogAsk, LogRead};
use cluster::member::AppMember;
use cluster::version::this_build;
use effector_bridge::show::stage::Taken;
use http_body_util::BodyExt;
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde::de::DeserializeOwned;
use tokio::task::spawn_blocking;
use zend_vfs::{FetchBundle, JobStatus, PushResult, RemoteRefs, RunOutcome};

use crate::able::{candidates, choose, Declared};
use crate::jobs::{JobError, Jobs, MAX_WAIT};
use crate::lights::{
    back_in_reach, holder_named, lights_key, play_here, played_cut_off, LightsCall, LIGHTS_HEADER,
    LIGHTS_PATH,
};
use crate::member::{capacity, node_in, APP};
use crate::overlay::{Missing, MISSING};
use crate::wire::{
    bridge_here, AgentJobs, BridgeCall, Bridged, FetchJob, JobView, ListJob, LogChunk, PushJob,
    RunJob, Submit, Switching,
};

/// How long each wait on a running job is held open.
const WAIT: Duration = Duration::from_secs(25);

/// How much of a running job's log is read to find its last line.
const LAST_LINE_BYTES: u64 = 512;

/// The most of that line a watcher is told.
const LAST_LINE_CHARS: usize = 120;

/// Told, each time a wait on a running job wakes, how it stands and the last
/// line of its log.
pub type JobWatch = Arc<dyn Fn(&JobView, &str) + Send + Sync>;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AgentError {
    /// No agent can be reached, or none holds the job's repository and
    /// toolchain.
    #[error("no_agent: {0}")]
    NoAgent(String),
    /// The agent refused the job.
    #[error("the agent refused the job ({status}): {why}")]
    Refused { status: u16, why: String },
    #[error("the job's stream failed: {0}")]
    Transport(String),
}

/// Where a job ran: the agent the gateway chose, or this process's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum At {
    Agent(u64),
    InProcess,
}

/// A run that has ended.
#[derive(Debug, Clone, PartialEq)]
pub struct Ran {
    pub at: At,
    pub view: JobView,
    pub outcome: Option<RunOutcome>,
    pub log: Vec<u8>,
}

/// What a member's jobs go to.
#[derive(Clone)]
pub struct Agents {
    /// `None` for a daemon with no cluster: its agent is the one in process.
    member: Option<Arc<AppMember>>,
    /// The agent in this process, reached only while cut off.
    in_process: Option<Arc<Jobs>>,
    /// What each agent declared it can work, so a device call goes to one
    /// that can ([`able`](crate::able)).
    declared: Arc<Declared>,
}

/// One job's request: where it goes and what the gateway routes it by.
struct Call<'a> {
    method: Method,
    path: String,
    body: Vec<u8>,
    to: Option<u64>,
    lineage: Option<&'a str>,
    repo: Option<&'a str>,
    toolchain: Option<&'a str>,
    workspace: Option<&'a str>,
    push: bool,
    /// The world's lights a show is about ([`LIGHTS_HEADER`]).
    lights: Option<&'a str>,
}

/// The workspace of its own a build's `args` name, by the folder its manifest
/// is in: `zenj` of `--manifest-path zenj/Cargo.toml`.
fn workspace_of(args: &[String]) -> Option<&str> {
    let at = args.iter().position(|a| a == "--manifest-path");
    let after = at.and_then(|i| args.get(i + 1)).map(String::as_str);
    let joined = || args.iter().find_map(|a| a.strip_prefix("--manifest-path="));
    let folder = after.or_else(joined)?.strip_suffix("Cargo.toml")?;
    let folder = folder
        .trim_start_matches("./")
        .trim_end_matches(['/', '\\']);
    (!folder.is_empty()).then_some(folder)
}

impl Agents {
    pub fn new(member: Arc<AppMember>, in_process: Option<Arc<Jobs>>) -> Agents {
        Agents {
            member: Some(member),
            in_process,
            declared: Arc::default(),
        }
    }

    /// The member the agents are reached through; `None` for a daemon with no
    /// cluster.
    pub fn member(&self) -> Option<&Arc<AppMember>> {
        self.member.as_ref()
    }

    /// The agent in this process alone: a daemon with no cluster, whose
    /// repositories are read and written through it as a member's are through
    /// the cluster's (`docs/substrate_git.md` §9).
    pub fn in_process(jobs: Arc<Jobs>) -> Agents {
        Agents {
            member: None,
            in_process: Some(jobs),
            declared: Arc::default(),
        }
    }

    async fn call(&self, call: Call<'_>) -> Result<(Option<u64>, Bytes), AgentError> {
        let (status, agent, body) = self.send(call).await?;
        if status.is_success() {
            return Ok((agent, body));
        }
        Err(refusal(status, &body))
    }

    /// Send `call` and answer the status, the agent that answered and the
    /// body, whatever the status.
    async fn send(&self, call: Call<'_>) -> Result<(StatusCode, Option<u64>, Bytes), AgentError> {
        let Some(conn) = self.member.as_ref().and_then(|m| m.open_group(APP)) else {
            return Err(AgentError::NoAgent(
                "cut off from every cluster, and no agent runs in this process".into(),
            ));
        };
        let (mut sender, connection) = http1::handshake(TokioIo::new(conn))
            .await
            .map_err(|e| AgentError::Transport(e.to_string()))?;
        tokio::spawn(async move {
            if let Err(e) = connection.await {
                tracing::debug!(error = %e, "a job stream ended");
            }
        });
        let mut req = Request::builder()
            .method(call.method)
            .uri(&call.path)
            .header(header::CONTENT_TYPE, "application/json");
        let headers = [
            (NODE_HEADER, call.to.map(|n| format!("{n:016x}"))),
            (LINEAGE_HEADER, call.lineage.map(str::to_string)),
            (REPO_HEADER, call.repo.map(str::to_string)),
            (TOOLCHAIN_HEADER, call.toolchain.map(str::to_string)),
            (WORKSPACE_HEADER, call.workspace.map(str::to_string)),
            (PUSH_HEADER, call.push.then(|| "1".to_string())),
            (LIGHTS_HEADER, call.lights.map(str::to_string)),
        ];
        for (name, value) in headers {
            if let Some(v) = value {
                req = req.header(name, v);
            }
        }
        let req = req
            .body(Body::from(call.body))
            .map_err(|e| AgentError::Transport(e.to_string()))?;
        let res = sender
            .send_request(req)
            .await
            .map_err(|e| AgentError::Transport(e.to_string()))?;
        let status = res.status();
        let agent = res
            .headers()
            .get(NODE_HEADER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| u64::from_str_radix(v, 16).ok());
        let body = res
            .into_body()
            .collect()
            .await
            .map_err(|e| AgentError::Transport(e.to_string()))?
            .to_bytes();
        Ok((status, agent, body))
    }

    /// Post run `job` for `lineage`, to agent `to` or where it is placed.
    async fn send_run(
        &self,
        lineage: &str,
        job: &RunJob,
        to: Option<u64>,
    ) -> Result<(StatusCode, Option<u64>, Bytes), AgentError> {
        let body = serde_json::to_vec(&Submit::Run(job.clone())).expect("a job serialises");
        self.send(Call {
            method: Method::POST,
            path: "/v1/jobs".into(),
            body,
            to,
            lineage: Some(lineage),
            repo: Some(&job.repo),
            toolchain: Some(&job.program),
            workspace: workspace_of(&job.args),
            push: false,
            lights: None,
        })
        .await
    }

    fn view_of(body: &Bytes) -> Result<JobView, AgentError> {
        serde_json::from_slice(body).map_err(|e| AgentError::Transport(e.to_string()))
    }

    /// Whether this member is cut off with an agent in its own process.
    fn local(&self) -> Option<&Arc<Jobs>> {
        self.in_process.as_ref().filter(|_| !self.admitted())
    }

    /// Start `job` for `lineage` — on agent `to`, or on the one the gateway
    /// chooses — and answer where it runs and how it stands, without waiting
    /// for it to end.
    ///
    /// Its overlay goes by name first. An agent lacking chains it names
    /// answers `409` with their digests, and the job goes again to that agent
    /// carrying those chains alone — or, when the answer names no agent,
    /// carrying every chain, wherever it is placed.
    pub async fn submit(
        &self,
        lineage: &str,
        job: RunJob,
        to: Option<u64>,
    ) -> Result<(At, JobView), AgentError> {
        if let Some(jobs) = self.local() {
            // Cut off, this process's agent is the only one in reach: a job
            // pinned to another runs nowhere rather than somewhere unasked.
            if let Some(node) = to.filter(|n| self.at(*n) != At::InProcess) {
                return Err(AgentError::NoAgent(format!(
                    "agent {node:016x} is out of reach: this member is cut off from every \
                     cluster, and only its own agent runs jobs"
                )));
            }
            let view = jobs.submit(Submit::Run(job)).await.map_err(refused)?;
            return Ok((At::InProcess, view));
        }
        let named = RunJob {
            overlay: job.overlay.named(),
            ..job.clone()
        };
        let (status, agent, body) = self.send_run(lineage, &named, to).await?;
        let (status, agent, body) = match missing_of(status, &body) {
            Some(missing) => {
                let again = RunJob {
                    overlay: match agent {
                        Some(_) => job.overlay.carrying(&missing),
                        None => job.overlay.clone(),
                    },
                    ..job.clone()
                };
                self.send_run(lineage, &again, agent.or(to)).await?
            }
            None => (status, agent, body),
        };
        if !status.is_success() {
            return Err(refusal(status, &body));
        }
        let view = Self::view_of(&body)?;
        let agent = agent.ok_or_else(|| {
            AgentError::Transport("the gateway named no agent for the job".into())
        })?;
        Ok((At::Agent(agent), view))
    }

    /// Run `job` for `lineage` and wait for it to end.
    /// Work a device through a bridge (`docs/zen_moon_mind.md` §15): the member
    /// sends the call up a `group:agent` stream and the gateway gives it to an
    /// in-network agent, which runs the library and answers — the same path the
    /// git jobs take. Cut off, with an agent in this process, it runs here.
    pub async fn bridge(&self, call: &BridgeCall) -> Result<Bridged, AgentError> {
        Ok(self.bridge_on(call, None).await?.0)
    }

    /// Run a [`BridgeCall`] on agent `to`, or when `None` on a ready agent
    /// declaring the ability the call needs ([`BridgeCall::needs`]), and also
    /// return the agent that served it. Pairing uses this: its first call goes
    /// to any able agent and records the one that holds the session; its
    /// second call pins to that same agent, since the session lives only there.
    pub async fn bridge_on(
        &self,
        call: &BridgeCall,
        to: Option<u64>,
    ) -> Result<(Bridged, Option<u64>), AgentError> {
        if let Some(jobs) = self.local() {
            return Ok((bridge_here(call, jobs.checkouts().jobs_dir()).await, None));
        }
        let to = match (to, call.needs()) {
            (None, Some(need)) => Some(self.able(&need).await?),
            (to, _) => to,
        };
        let body = serde_json::to_vec(call).map_err(|e| AgentError::Transport(e.to_string()))?;
        let (at, bytes) = self
            .call(Call {
                method: Method::POST,
                path: "/v1/bridge".to_string(),
                body,
                to,
                lineage: None,
                repo: None,
                toolchain: None,
                workspace: None,
                push: false,
                lights: None,
            })
            .await?;
        let bridged =
            serde_json::from_slice(&bytes).map_err(|e| AgentError::Transport(e.to_string()))?;
        Ok((bridged, at))
    }

    /// Send a world's light show to the agent owning its lights
    /// (`docs/house_lights.md` §2). It travels as the world's key's lineage,
    /// so the gateway gives it to the agent holding that key while that agent
    /// is free, and otherwise to another; an agent that does not hold the
    /// lights refuses it naming the one that does, and it goes again to that
    /// one. Held by none, the agent it reaches takes it. Cut off, with an
    /// agent in this process, it plays here.
    pub async fn lights(&self, call: &LightsCall) -> Result<Taken, AgentError> {
        if self.local().is_some() {
            played_cut_off();
            let here = call.clone();
            return spawn_blocking(move || play_here(here, |_| {}))
                .await
                .map_err(|e| AgentError::Transport(e.to_string()))?
                .map_err(|why| AgentError::Refused { status: 422, why });
        }
        back_in_reach();
        let key = lights_key(&call.show.world);
        let body = serde_json::to_vec(call).map_err(|e| AgentError::Transport(e.to_string()))?;
        let send = |to: Option<u64>| {
            self.send(Call {
                method: Method::POST,
                path: LIGHTS_PATH.to_string(),
                body: body.clone(),
                to,
                lineage: Some(&key),
                repo: None,
                toolchain: None,
                workspace: None,
                push: false,
                lights: Some(&key),
            })
        };
        let (mut status, _, mut bytes) = send(None).await?;
        if status == StatusCode::CONFLICT {
            if let Some(holder) = holder_named(&bytes) {
                (status, _, bytes) = send(Some(holder)).await?;
            }
        }
        if !status.is_success() {
            return Err(refusal(status, &bytes));
        }
        serde_json::from_slice(&bytes).map_err(|e| AgentError::Transport(e.to_string()))
    }

    /// A ready agent declaring `need`, asking each agent not yet asked on the
    /// build it runs what it can work. An agent whose build cannot answer
    /// declares nothing; one that could not be reached is asked again next
    /// time.
    async fn able(&self, need: &str) -> Result<u64, AgentError> {
        let ready = candidates(&self.listing().await?);
        for c in &ready {
            if self.declared.of(c.node, &c.build).is_some() {
                continue;
            }
            match self.declared_by(c.node).await {
                Ok(abilities) => self.declared.keep(c.node, c.build.clone(), abilities),
                Err(AgentError::Refused { .. }) => {
                    self.declared.keep(c.node, c.build.clone(), Vec::new())
                }
                Err(e) => tracing::debug!(node = %format!("{:016x}", c.node), error = %e,
                    "an agent could not say what it can work"),
            }
        }
        choose(&ready, &self.declared, need).ok_or_else(|| {
            AgentError::NoAgent(format!(
                "no agent in the house can do it: none of the {} ready declares `{need}`",
                ready.len()
            ))
        })
    }

    /// What agent `node` declares it can work.
    async fn declared_by(&self, node: u64) -> Result<Vec<String>, AgentError> {
        let body = serde_json::to_vec(&BridgeCall::Abilities).expect("a call serialises");
        let bridged: Bridged = self
            .ask(Method::POST, node, "/v1/bridge".into(), body)
            .await?;
        Ok(bridged.abilities)
    }

    pub async fn run(
        &self,
        lineage: &str,
        job: RunJob,
        watch: Option<JobWatch>,
    ) -> Result<Ran, AgentError> {
        self.run_on(lineage, job, None, watch).await
    }

    /// Run `job` to its end on agent `to`, or wherever it is placed when
    /// `None`.
    pub async fn run_on(
        &self,
        lineage: &str,
        job: RunJob,
        to: Option<u64>,
        watch: Option<JobWatch>,
    ) -> Result<Ran, AgentError> {
        if let Some(jobs) = self.local() {
            return run_in_process(jobs, job, watch).await;
        }
        let (at, mut view) = self.submit(lineage, job, to).await?;
        let At::Agent(agent) = at else {
            return run_in_process_after(self.own()?, view, watch).await;
        };
        while !view.status.is_finished() {
            let (_, body) = self
                .call(Call {
                    method: Method::GET,
                    path: format!("/v1/jobs/{}?wait={}", view.id, WAIT.as_secs()),
                    body: Vec::new(),
                    to: Some(agent),
                    lineage: None,
                    repo: None,
                    toolchain: None,
                    workspace: None,
                    push: false,
                    lights: None,
                })
                .await?;
            view = Self::view_of(&body)?;
            if let (Some(watch), false) = (&watch, view.status.is_finished()) {
                // A watcher's line is worth no failure of the run it watches.
                let from = view.bytes.saturating_sub(LAST_LINE_BYTES);
                let last = self.tail(At::Agent(agent), &view.id, from).await.ok();
                watch(&view, &last.map_or_else(String::new, |c| last_line_of(&c)));
            }
        }
        let log = self.log(At::Agent(agent), &view.id).await?;
        Ok(Ran {
            at: At::Agent(agent),
            outcome: view.outcome.clone(),
            view,
            log,
        })
    }

    /// Job `id`'s log, from wherever it ran.
    pub async fn log(&self, at: At, id: &str) -> Result<Vec<u8>, AgentError> {
        match at {
            At::InProcess => {
                let jobs = self
                    .in_process
                    .as_ref()
                    .ok_or_else(|| AgentError::NoAgent("no agent runs in this process".into()))?;
                read_log(jobs, id).await
            }
            At::Agent(agent) => self
                .call(Call {
                    method: Method::GET,
                    path: format!("/v1/jobs/{id}/log"),
                    body: Vec::new(),
                    to: Some(agent),
                    lineage: None,
                    repo: None,
                    toolchain: None,
                    workspace: None,
                    push: false,
                    lights: None,
                })
                .await
                .map(|(_, b)| b.to_vec()),
        }
    }

    /// Job `id` as it stands, from wherever it ran.
    pub async fn view(&self, at: At, id: &str) -> Result<JobView, AgentError> {
        match at {
            At::InProcess => self
                .in_process
                .as_ref()
                .ok_or_else(|| AgentError::NoAgent("no agent runs in this process".into()))?
                .view(id)
                .map_err(refused),
            At::Agent(agent) => {
                let (_, body) = self
                    .call(Call {
                        method: Method::GET,
                        path: format!("/v1/jobs/{id}"),
                        body: Vec::new(),
                        to: Some(agent),
                        lineage: None,
                        repo: None,
                        toolchain: None,
                        workspace: None,
                        push: false,
                        lights: None,
                    })
                    .await?;
                Self::view_of(&body)
            }
        }
    }

    /// Whether any of the member's sockets is admitted, so the gateway's
    /// agents are in reach.
    pub fn admitted(&self) -> bool {
        self.member.as_ref().is_some_and(|m| m.admitted())
    }

    /// The node of the agent a job `at` runs on — this process's own agent's
    /// for one run in process — as [`Self::at`] takes it back.
    pub fn node_of(&self, at: At) -> Result<u64, AgentError> {
        match at {
            At::Agent(node) => Ok(node),
            At::InProcess => node_in(self.own()?.checkouts().jobs_dir())
                .map_err(|e| AgentError::NoAgent(e.to_string())),
        }
    }

    /// Where requests for agent `node` go: this process's own agent while it
    /// is cut off and `node` is that agent's, and through a gateway
    /// otherwise.
    pub fn at(&self, node: u64) -> At {
        match self.local() {
            Some(jobs) if node_in(jobs.checkouts().jobs_dir()).ok() == Some(node) => At::InProcess,
            _ => At::Agent(node),
        }
    }

    /// A request to agent `node` for `path`, answered as `T`.
    async fn ask<T: DeserializeOwned>(
        &self,
        method: Method,
        node: u64,
        path: String,
        body: Vec<u8>,
    ) -> Result<T, AgentError> {
        let (_, body) = self
            .call(Call {
                method,
                path,
                body,
                to: Some(node),
                lineage: None,
                repo: None,
                toolchain: None,
                workspace: None,
                push: false,
                lights: None,
            })
            .await?;
        serde_json::from_slice(&body).map_err(|e| AgentError::Transport(e.to_string()))
    }

    fn own(&self) -> Result<&Arc<Jobs>, AgentError> {
        self.in_process
            .as_ref()
            .ok_or_else(|| AgentError::NoAgent("no agent runs in this process".into()))
    }

    /// Every agent this member can reach: those its gateway admitted, or,
    /// cut off from every cluster, the agent in its own process.
    pub async fn listing(&self) -> Result<Vec<AgentRow>, AgentError> {
        if let Some(jobs) = self.local() {
            return Ok(vec![self.own_row(jobs)]);
        }
        if !self.admitted() {
            return Ok(Vec::new());
        }
        let (_, body) = self
            .call(Call {
                method: Method::GET,
                path: AGENTS_PATH.into(),
                body: Vec::new(),
                to: None,
                lineage: None,
                repo: None,
                toolchain: None,
                workspace: None,
                push: false,
                lights: None,
            })
            .await?;
        serde_json::from_slice(&body).map_err(|e| AgentError::Transport(e.to_string()))
    }

    /// The agent in this process, as a gateway would list it.
    fn own_row(&self, jobs: &Jobs) -> AgentRow {
        let cap = capacity(jobs, jobs.checkouts().toolchains());
        AgentRow {
            node: node_in(jobs.checkouts().jobs_dir())
                .map_or_else(|_| String::new(), |n| format!("{n:016x}")),
            host: self
                .member
                .as_ref()
                .map_or_else(String::new, |m| m.host().to_string()),
            build: this_build(),
            state: state_name(cap.state).to_string(),
            os: cap.os,
            cores: cap.cores,
            load_milli: cap.load_milli,
            mem_free_mib: cap.mem_free_mib,
            slots_free: cap.slots_free,
            jobs: cap.jobs,
            toolchains: cap.toolchains,
            low_priority: cap.low_priority,
            standby: false,
            repos: jobs
                .checkouts()
                .ads()
                .into_iter()
                .map(|r| AgentRepo {
                    name: r.name,
                    origin: r.origin,
                    push: r.push,
                })
                .collect(),
            connected_ms: 0,
        }
    }

    /// What agent `at` is running and has run, newest first, up to `limit`.
    pub async fn jobs_of(&self, at: At, limit: usize) -> Result<AgentJobs, AgentError> {
        match at {
            At::InProcess => Ok(self.own()?.list(limit)),
            At::Agent(node) => {
                self.ask(
                    Method::GET,
                    node,
                    format!("/v1/jobs?limit={limit}"),
                    Vec::new(),
                )
                .await
            }
        }
    }

    /// Job `id`'s log on agent `at`, from byte `from`.
    pub async fn tail(&self, at: At, id: &str, from: u64) -> Result<LogChunk, AgentError> {
        match at {
            At::InProcess => self.own()?.tail(id, from).await.map_err(refused),
            At::Agent(node) => {
                self.ask(
                    Method::GET,
                    node,
                    format!("/v1/jobs/{id}/tail?from={from}"),
                    Vec::new(),
                )
                .await
            }
        }
    }

    /// Job `id` on agent `at` once it has ended, or as it stands after
    /// `wait` — at most [`MAX_WAIT`] — whichever comes first.
    pub async fn wait(&self, at: At, id: &str, wait: Duration) -> Result<JobView, AgentError> {
        match at {
            At::InProcess => self.own()?.wait(id, wait).await.map_err(refused),
            At::Agent(node) => {
                let secs = wait.min(MAX_WAIT).as_secs();
                self.ask(
                    Method::GET,
                    node,
                    format!("/v1/jobs/{id}?wait={secs}"),
                    Vec::new(),
                )
                .await
            }
        }
    }

    /// Answer `ask` of job `id`'s log, read on agent `at`.
    pub async fn read_log(&self, at: At, id: &str, ask: &LogAsk) -> Result<LogRead, AgentError> {
        match at {
            At::InProcess => self.own()?.read_log(id, ask.clone()).await.map_err(refused),
            At::Agent(node) => {
                let body = serde_json::to_vec(ask).expect("an ask serialises");
                self.ask(Method::POST, node, format!("/v1/jobs/{id}/read"), body)
                    .await
            }
        }
    }

    /// Cancel job `id` on agent `at`, killing its process tree.
    pub async fn cancel(&self, at: At, id: &str) -> Result<JobView, AgentError> {
        match at {
            At::InProcess => self.own()?.cancel(id).map_err(refused),
            At::Agent(node) => {
                self.ask(Method::DELETE, node, format!("/v1/jobs/{id}"), Vec::new())
                    .await
            }
        }
    }

    /// Switch agent `at` on or off; answers how it now stands.
    pub async fn switch(&self, at: At, on: bool) -> Result<bool, AgentError> {
        match at {
            At::InProcess => {
                let jobs = self.own()?;
                jobs.set_enabled(on).map_err(refused)?;
                Ok(jobs.enabled())
            }
            At::Agent(node) => {
                let body =
                    serde_json::to_vec(&Switching { enabled: on }).expect("a switch serialises");
                let now: Switching = self
                    .ask(Method::PUT, node, "/v1/agent".into(), body)
                    .await?;
                Ok(now.enabled)
            }
        }
    }

    /// Push `job` from an agent holding its repository with push rights.
    pub async fn push(&self, job: PushJob) -> Result<Vec<PushResult>, AgentError> {
        let view = if let Some(jobs) = self.local() {
            jobs.submit(Submit::Push(job)).await.map_err(refused)?
        } else {
            let body = serde_json::to_vec(&Submit::Push(job.clone())).expect("a job serialises");
            let (_, body) = self
                .call(Call {
                    method: Method::POST,
                    path: "/v1/jobs".into(),
                    body,
                    to: None,
                    lineage: None,
                    repo: Some(&job.repo),
                    toolchain: None,
                    workspace: None,
                    push: true,
                    lights: None,
                })
                .await?;
            Self::view_of(&body)?
        };
        if let JobStatus::Failed { why } = &view.status {
            return Err(AgentError::Refused {
                status: 500,
                why: why.clone(),
            });
        }
        view.pushed
            .iter()
            .map(|p| p.result().map_err(|e| AgentError::Transport(e.0)))
            .collect()
    }

    /// Fetch `job` from an agent holding its repository: what origin holds,
    /// and the objects this member lacks.
    pub async fn fetch(&self, job: FetchJob) -> Result<FetchBundle, AgentError> {
        let view = if let Some(jobs) = self.local() {
            jobs.submit(Submit::Fetch(job)).await.map_err(refused)?
        } else {
            let body = serde_json::to_vec(&Submit::Fetch(job.clone())).expect("a job serialises");
            let (_, body) = self
                .call(Call {
                    method: Method::POST,
                    path: "/v1/jobs".into(),
                    body,
                    to: None,
                    lineage: None,
                    repo: Some(&job.repo),
                    toolchain: None,
                    workspace: None,
                    push: false,
                    lights: None,
                })
                .await?;
            Self::view_of(&body)?
        };
        if let JobStatus::Failed { why } = &view.status {
            return Err(AgentError::Refused {
                status: 500,
                why: why.clone(),
            });
        }
        view.fetched
            .ok_or_else(|| AgentError::Transport("the fetch's answer carried nothing".into()))?
            .bundle()
            .map_err(|e| AgentError::Transport(e.0))
    }

    /// What origin's refs point at now, read by an agent holding `job`'s
    /// repository, fetching nothing.
    pub async fn list(&self, job: ListJob) -> Result<RemoteRefs, AgentError> {
        let view = if let Some(jobs) = self.local() {
            jobs.submit(Submit::List(job)).await.map_err(refused)?
        } else {
            let body = serde_json::to_vec(&Submit::List(job.clone())).expect("a job serialises");
            let (_, body) = self
                .call(Call {
                    method: Method::POST,
                    path: "/v1/jobs".into(),
                    body,
                    to: None,
                    lineage: None,
                    repo: Some(&job.repo),
                    toolchain: None,
                    workspace: None,
                    push: false,
                    lights: None,
                })
                .await?;
            Self::view_of(&body)?
        };
        if let JobStatus::Failed { why } = &view.status {
            return Err(AgentError::Refused {
                status: 500,
                why: why.clone(),
            });
        }
        view.listed
            .ok_or_else(|| AgentError::Transport("the listing's answer carried nothing".into()))?
            .refs()
            .map_err(|e| AgentError::Transport(e.0))
    }
}

/// What an agent's answer of `status` with `body` refuses.
fn refusal(status: StatusCode, body: &[u8]) -> AgentError {
    let why = serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|v| {
            let error = v.get("error")?.as_str()?.to_string();
            let message = v.get("message").and_then(|m| m.as_str());
            Some(message.map_or(error.clone(), |m| format!("{error}: {m}")))
        })
        .unwrap_or_else(|| String::from_utf8_lossy(body).into_owned());
    if status == StatusCode::SERVICE_UNAVAILABLE && why.starts_with("no_agent") {
        return AgentError::NoAgent(why);
    }
    AgentError::Refused {
        status: status.as_u16(),
        why,
    }
}

/// The digests an agent's `409` says it lacks; `None` for any other answer.
fn missing_of(status: StatusCode, body: &[u8]) -> Option<Vec<String>> {
    if status != StatusCode::CONFLICT {
        return None;
    }
    serde_json::from_slice::<Missing>(body)
        .ok()
        .filter(|m| m.error == MISSING)
        .map(|m| m.missing)
}

fn refused(e: JobError) -> AgentError {
    match e {
        JobError::UnknownRepo(_)
        | JobError::NoPush(_)
        | JobError::Disabled
        | JobError::Offline
        | JobError::Reserved(_) => AgentError::NoAgent(e.to_string()),
        other => AgentError::Refused {
            status: 400,
            why: other.to_string(),
        },
    }
}

async fn run_in_process(
    jobs: &Arc<Jobs>,
    job: RunJob,
    watch: Option<JobWatch>,
) -> Result<Ran, AgentError> {
    let view = jobs.submit(Submit::Run(job)).await.map_err(refused)?;
    run_in_process_after(jobs, view, watch).await
}

/// The last line of `chunk`, cut to what a status line can carry.
fn last_line_of(chunk: &LogChunk) -> String {
    let bytes = chunk.bytes().unwrap_or_default();
    let text = String::from_utf8_lossy(&bytes);
    let line = text.lines().rev().find(|l| !l.trim().is_empty());
    line.unwrap_or_default()
        .trim()
        .chars()
        .take(LAST_LINE_CHARS)
        .collect()
}

/// Job `id`'s log on this process's agent: empty for a run that never started
/// its command.
async fn read_log(jobs: &Jobs, id: &str) -> Result<Vec<u8>, AgentError> {
    let Some(path) = jobs.log(id).map_err(refused)? else {
        return Ok(Vec::new());
    };
    tokio::fs::read(&path)
        .await
        .map_err(|e| AgentError::Transport(e.to_string()))
}

/// Wait for job `view`, started on this process's agent, to end; it and its
/// log.
async fn run_in_process_after(
    jobs: &Arc<Jobs>,
    mut view: JobView,
    watch: Option<JobWatch>,
) -> Result<Ran, AgentError> {
    while !view.status.is_finished() {
        view = jobs.wait(&view.id, WAIT).await.map_err(refused)?;
        if let (Some(watch), false) = (&watch, view.status.is_finished()) {
            let from = view.bytes.saturating_sub(LAST_LINE_BYTES);
            let last = jobs.tail(&view.id, from).await.ok();
            watch(&view, &last.map_or_else(String::new, |c| last_line_of(&c)));
        }
    }
    let log = read_log(jobs, &view.id).await?;
    Ok(Ran {
        at: At::InProcess,
        outcome: view.outcome.clone(),
        view,
        log,
    })
}

#[cfg(test)]
mod tests {
    use super::workspace_of;

    /// **A build of a workspace of its own says which**, however its manifest
    /// is given; the repository's own is none.
    #[test]
    fn a_build_says_its_workspace() {
        let of = |line: &str| {
            let args: Vec<String> = line.split(' ').map(str::to_string).collect();
            workspace_of(&args).map(str::to_string)
        };
        let zenj = Some("zenj".to_string());
        assert_eq!(of("build --manifest-path zenj/Cargo.toml -p zenj"), zenj);
        assert_eq!(of("test --manifest-path=./zenj/Cargo.toml"), zenj);
        assert_eq!(of("build --manifest-path Cargo.toml"), None);
        assert_eq!(of("build -p web"), None);
    }
}
