//! The jobs an agent runs (§11.4), and what each came to.
//!
//! - **A run** fetches origin, so the base the overlay names is held here;
//!   builds the job's store — the checkout's branch at that base, with the
//!   overlay's changes over it — and starts the command in the checkout's
//!   sandbox: preserve → materialize → run → capture → restore
//!   (`zend_vfs::sandbox`). It answers at once; the outcome — exit code,
//!   output, the files the command changed as deltas — is kept for the
//!   member to read.
//! - **A push** fetches origin, takes the bundle's objects into the checkout,
//!   and pushes the specs from here, each under its lease, with the agent's
//!   own credentials. It is answered when it has been made.
//! - **A fetch** fetches origin and answers with what it holds for the
//!   branch asked — or every branch — and a bundle of the objects the member
//!   lacks, for a member whose repository lives with an agent (§10.3).
//!
//! The last [`KEPT`] jobs are kept; asking after an older one is not found.
//! Each is kept with its command line and its times, which is what an admin
//! watching the agent reads ([`Jobs::list`], [`Jobs::tail`]).
//!
//! **One run at a time** (`docs/build_agent.md` §2): a run takes the machine's
//! build slot ([`queue`]) once its store is ready, and gives it back once it
//! has ended, staged what it built and, for a deploy, asked keep for the
//! trial ([`handoff`]). A planned restart holds the queue first ([`hold`]),
//! and the queue waits on keep while the process restarts ([`park`]).

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tokio::sync::watch;
use tokio::task::{spawn_blocking, AbortHandle};
use tokio::time::timeout;
use zend_vfs::{
    BranchName, DiskWriteGrant, FetchBundle, FetchSpec, JobId, JobRequest, JobStatus, Oid,
    Priority, RemoteName, Rev, RunOutcome, SandboxCommand, Snapshot, StartedJob, VfsStore, ORIGIN,
};

use cluster::disk::volume_of;
use cluster::log_read::{self, LogAsk, LogRead};
use cluster::reserve::{machine as reservation, Reservation};

use crate::chains::{Chains, Unresolved};
use crate::checkouts::{Checkout, Checkouts};
use crate::setting_up::SettingUp;
use crate::sweep::{sweep, Bars, Target};
use crate::switch::Switch;
use crate::wire::{
    decode_bundle, AgentJobs, FetchJob, Fetched, JobKind, JobLine, JobView, ListJob, Listed,
    LogChunk, Phase, PushJob, Pushed, RunJob, Staged, Submit, Tried,
};
use queue::Queue;

mod handoff;
pub mod hold;
mod park;
pub mod queue;
mod start_setup;

/// Jobs kept after they end.
pub const KEPT: usize = 256;

/// The longest a member's wait on one job is held open.
pub const MAX_WAIT: Duration = Duration::from_secs(30);

/// The most of a log one [`Jobs::tail`] reads.
pub const TAIL_MAX: u64 = 256 * 1024;

/// Why a job was not started, or cannot be read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum JobError {
    #[error("this agent holds no repository `{0}`")]
    UnknownRepo(String),
    #[error("this agent cannot push to `{0}`'s origin")]
    NoPush(String),
    #[error("no job {0} on this agent")]
    NotFound(String),
    #[error("this agent is switched off")]
    Disabled,
    #[error("this agent is offline: origin is not reached until the host is `online` again")]
    Offline,
    /// The machine is reserved (`docs/house_modes.md` §4): it runs no builds
    /// or tests, which commit more memory than the guard can spare, until the
    /// reservation is released. Pushes, fetches and bridge calls still run.
    #[error("this machine is reserved — {0}: it runs no builds or tests until it is released")]
    Reserved(String),
    /// The chains a run's overlay names that this agent does not hold, by
    /// digest: send the run again carrying them.
    #[error("this agent lacks {} of the overlay's chains", .0.len())]
    Missing(Vec<String>),
    #[error("{0}")]
    Bad(String),
}

/// Why `submit` is refused on a machine `reservation` holds: a run — a build
/// or a test — is; a push, a fetch or a listing is light, and still goes.
fn reserved_for(submit: &Submit, reservation: &Reservation) -> Option<String> {
    match submit {
        Submit::Run(_) => reservation.why(),
        Submit::Push(_) | Submit::Fetch(_) | Submit::List(_) => None,
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// How far a run has got towards its sandbox job.
enum Prep {
    /// Waiting for its checkout's setup to end ([`SettingUp`]).
    SettingUp,
    /// Fetching origin and building its store: it has no sandbox job yet.
    Fetching,
    /// Its store is ready, and it waits in the queue for the build slot.
    Queued,
    /// Its sandbox job, which says where it stands from here.
    Started(JobId),
    /// It ended before its command started — the fetch or the store failed,
    /// or it was cancelled.
    Stopped(JobStatus),
}

enum Kind {
    Run {
        /// The job's task — its fetch, its sandbox job and its staging:
        /// aborting it drops the sandbox job's handle, which cancels the job.
        task: AbortHandle,
        prep: Prep,
        outcome: Option<RunOutcome>,
        /// What it asked to stage, relative to its checkout.
        stage: Option<String>,
        /// What staging came to, once it ended.
        staged: Option<Staged>,
        /// What it was sent, kept so a hold can set it aside and run it again,
        /// and park it for the next process ([`hold`], [`park`]).
        request: RunJob,
        /// Its overlay as resolved here.
        overlay: Snapshot,
        gate: Gate,
        /// A deploy's handoff to keep, once made ([`handoff`]).
        tried: Option<Tried>,
    },
    Push {
        status: JobStatus,
        pushed: Vec<Pushed>,
    },
    Fetch {
        status: JobStatus,
    },
    /// A run that ended in this agent's previous process, taken back from its
    /// park ([`park`]): read as it was, with no log.
    Recalled {
        view: JobView,
    },
}

/// What a job runs and when, as [`Jobs::list`] shows it.
struct Line {
    branch: Option<String>,
    /// The commit a run's branch held once origin was fetched for it: what the
    /// run is of. `None` for a push or a fetch, and for a run not yet there.
    base: Option<String>,
    command: Vec<String>,
    started_ms: u64,
    /// When a run took the build slot: what its build took is counted from
    /// here, not from its time in the queue.
    slot_ms: Option<u64>,
    ended_ms: Option<u64>,
}

struct Entry {
    repo: String,
    kind: Kind,
    line: Line,
    ended: watch::Sender<bool>,
}

pub struct Jobs {
    checkouts: Checkouts,
    /// The machine's build slot and the queue for it.
    queue: Queue,
    /// The longest a hold waits for a running deploy build.
    build_hold: Duration,
    /// This agent's node, once joined: what its park and its deploys' ids are
    /// written under.
    node: Mutex<Option<u64>>,
    /// Whether the process it runs in is well; a hold does not wait for a
    /// build in one that is not.
    health: Mutex<Option<Health>>,
    /// Its queue waits on keep for the next process ([`park`]).
    parked: AtomicBool,
    /// What its commands run at: below normal on a host that also runs a
    /// model member (§11.5).
    priority: Priority,
    /// Whether it takes jobs (§11.7).
    switch: Switch,
    running: AtomicU32,
    table: Mutex<Table>,
    /// When each repository's origin was last fetched into its checkout.
    fetched: Mutex<HashMap<String, Instant>>,
    /// The chains runs' overlays have carried, which a later run names
    /// instead of carrying.
    chains: Mutex<Chains>,
    /// The checkouts still running the setup their repositories declare,
    /// which a member's run on them waits for ([`Jobs::set_up`]).
    setting_up: SettingUp,
    /// What else the agent lets go when a stop holds it: the house's lights
    /// (`crate::lights`).
    on_hold: Mutex<Vec<OnHold>>,
}

/// Whether the process an agent runs in is well enough to be waited for.
pub type Health = Arc<dyn Fn() -> bool + Send + Sync>;

/// Something an agent lets go when a stop holds it ([`Jobs::on_hold`]).
pub type OnHold = Arc<dyn Fn() + Send + Sync>;

/// Whether a run waits for its checkout's setup: a member's does; a setup
/// command, which is that setup, does not.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Gate {
    AfterSetup,
    IsSetup,
}

/// How recent a fetch of origin a slice past a run's first answers from: a
/// run of slices takes minutes, and a slice that lands on an agent whose
/// checkout has not fetched in that time fetches origin itself.
const SLICE_FRESH: Duration = Duration::from_secs(10 * 60);

type Table = (HashMap<String, Entry>, VecDeque<String>);

fn keep_in(t: &mut Table, id: String, entry: Entry) {
    t.0.insert(id.clone(), entry);
    t.1.push_back(id);
    while t.1.len() > KEPT {
        if let Some(old) = t.1.pop_front() {
            t.0.remove(&old);
        }
    }
}

fn origin() -> RemoteName {
    RemoteName::parse(ORIGIN).expect("`origin` is a remote name")
}

/// The git command a push makes: one atomic push of every ref, each named
/// `<object>:<ref>`, or `:<ref>` for a delete.
fn push_command(push: &PushJob) -> Vec<String> {
    let mut command: Vec<String> = ["git", "push", "--atomic", ORIGIN].map(String::from).into();
    command.extend(push.specs.iter().map(|l| match &l.to {
        Some(to) => format!("{}:{}", &to[..to.len().min(12)], l.target),
        None => format!(":{}", l.target),
    }));
    command
}

/// The git command a fetch makes: origin's one branch, or all of them.
fn fetch_command(fetch: &FetchJob) -> Vec<String> {
    let mut command: Vec<String> = ["git", "fetch", ORIGIN].map(String::from).into();
    command.extend(fetch.branch.clone());
    command
}

/// Whether a fetch's answer `found` gives a member holding `have` nothing:
/// no objects to take, and every branch's commit one it already holds.
fn brought_nothing(found: &FetchBundle, have: &[Oid]) -> bool {
    found.bundle.is_none() && found.tips.values().all(|o| have.contains(o))
}

/// `rel` as a file a run may stage, refused before the run starts: this agent
/// must have a stage folder, and `rel` must stay inside the checkout.
fn stage_path(rel: &str, stage_dir: Option<&Path>) -> Result<String, JobError> {
    if stage_dir.is_none() {
        return Err(JobError::Bad(
            "this agent stages nothing: its file names no stage_dir".into(),
        ));
    }
    let inside = !rel.is_empty()
        && Path::new(rel)
            .components()
            .all(|c| matches!(c, Component::Normal(_)));
    if !inside {
        return Err(JobError::Bad(format!(
            "`{rel}` is not a file inside the checkout"
        )));
    }
    Ok(rel.to_string())
}

/// Up to `max` bytes of the file at `path` from byte `from`, and the file's
/// length.
fn read_from(path: &Path, from: u64, max: u64) -> io::Result<(Vec<u8>, u64)> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    if from >= size {
        return Ok((Vec::new(), size));
    }
    file.seek(SeekFrom::Start(from))?;
    let mut bytes = Vec::with_capacity((size - from).min(max) as usize);
    file.take(max).read_to_end(&mut bytes)?;
    Ok((bytes, size))
}

impl std::fmt::Debug for Jobs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Jobs")
            .field("jobs_dir", &self.checkouts().jobs_dir())
            .finish()
    }
}

impl Jobs {
    /// The jobs of `checkouts`, one build at a time, their commands run at
    /// `priority`, a restart waiting at most `build_hold` for a deploy build;
    /// switched on or off as its jobs folder keeps it.
    pub fn new(checkouts: Checkouts, priority: Priority, build_hold: Duration) -> Arc<Jobs> {
        let switch = Switch::open(checkouts.jobs_dir());
        Arc::new(Jobs {
            checkouts,
            queue: Queue::default(),
            build_hold,
            node: Mutex::new(None),
            health: Mutex::new(None),
            parked: AtomicBool::new(false),
            priority,
            switch,
            running: AtomicU32::new(0),
            table: Mutex::new((HashMap::new(), VecDeque::new())),
            fetched: Mutex::new(HashMap::new()),
            chains: Mutex::new(Chains::default()),
            setting_up: SettingUp::default(),
            on_hold: Mutex::new(Vec::new()),
        })
    }

    /// Whether a stop holds the agent now.
    pub fn held(&self) -> bool {
        self.queue.held()
    }

    /// Let go of what `f` lets go whenever a stop holds the agent, before its
    /// builds are waited for.
    pub fn on_hold(&self, f: OnHold) {
        self.on_hold
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(f);
    }

    /// Whether it takes jobs.
    pub fn enabled(&self) -> bool {
        self.switch.on()
    }

    /// Switch it on or off, and keep it so across a restart. The jobs it is
    /// running carry on.
    pub fn set_enabled(&self, on: bool) -> Result<(), JobError> {
        self.switch
            .set(on)
            .map_err(|e| JobError::Bad(format!("keeping the agent's switch: {e}")))
    }

    pub fn checkouts(&self) -> &Checkouts {
        &self.checkouts
    }

    /// What its commands run at.
    pub fn priority(&self) -> Priority {
        self.priority
    }

    /// The build slot, one, and the runs accepted that have not ended.
    pub fn slots(&self) -> (u32, u32) {
        (1, self.running.load(Ordering::Relaxed))
    }

    /// Whether a run sent here would start at once: the slot is free, nothing
    /// waits for it, no hold stands and the queue is open.
    pub fn slot_free(&self) -> bool {
        self.queue.free()
    }

    /// This agent joined as `node`: its park and its deploys are named by it.
    pub fn set_node(&self, node: u64) {
        *self.node.lock().unwrap_or_else(|e| e.into_inner()) = Some(node);
    }

    fn node(&self) -> Option<u64> {
        *self.node.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// How the process this agent runs in says whether it is well.
    pub fn set_health(&self, health: Health) {
        *self.health.lock().unwrap_or_else(|e| e.into_inner()) = Some(health);
    }

    fn healthy(&self) -> bool {
        let health = self
            .health
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        health.is_none_or(|well| well())
    }

    /// Start no run until [`Self::open`]: for a process that proves itself
    /// before it builds anything (`docs/build_agent.md` §8).
    pub fn wait_for_serving(&self) {
        self.queue.close();
    }

    fn table(&self) -> MutexGuard<'_, Table> {
        self.table.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn keep(&self, id: String, entry: Entry) {
        keep_in(&mut self.table(), id, entry);
    }

    fn checkout(&self, repo: &str) -> Result<&Checkout, JobError> {
        self.checkouts
            .get(repo)
            .ok_or_else(|| JobError::UnknownRepo(repo.to_string()))
    }

    /// Start `submit`: a run answers once started, a push once made, a fetch
    /// with what it found.
    pub async fn submit(self: &Arc<Self>, submit: Submit) -> Result<JobView, JobError> {
        if !self.enabled() {
            return Err(JobError::Disabled);
        }
        // Offline, origin is the internet: nothing is fetched or pushed
        // (`cluster::offline`). A run works on what the checkouts hold.
        if cluster::offline::is_offline() && matches!(submit, Submit::Push(_) | Submit::Fetch(_)) {
            return Err(JobError::Offline);
        }
        if let Some(why) = reserved_for(&submit, &reservation()) {
            return Err(JobError::Reserved(why));
        }
        match submit {
            Submit::Run(run) => self.run(run, Gate::AfterSetup).await,
            Submit::Push(push) => self.push(push).await,
            Submit::Fetch(fetch) => self.fetch_for(fetch).await,
            Submit::List(list) => self.list_for(list).await,
        }
    }

    /// What origin's refs point at now, read from the checkout's origin and
    /// fetching nothing. A listing changes nothing, so it is not kept.
    async fn list_for(self: &Arc<Self>, list: ListJob) -> Result<JobView, JobError> {
        self.checkout(&list.repo)?;
        let jobs = Arc::clone(self);
        let repo = list.repo.clone();
        let listed = spawn_blocking(move || {
            let c = jobs.checkout(&repo)?;
            c.repo()
                .ls_remote_here(&origin())
                .map_err(|e| JobError::Bad(format!("listing `{repo}`'s origin: {e}")))
        })
        .await
        .map_err(|e| JobError::Bad(e.to_string()))??;
        Ok(JobView {
            id: JobId::random().to_string(),
            repo: list.repo,
            status: JobStatus::Exited { code: Some(0) },
            lines: 0,
            bytes: 0,
            outcome: None,
            pushed: Vec::new(),
            fetched: None,
            listed: Some(Listed::of(&listed)),
            staged: None,
            tried: None,
            phase: Phase::Ended,
            command: Vec::new(),
            started_ms: 0,
            ended_ms: None,
        })
    }

    /// Fetch origin, and answer with what it holds for the job's branch — or
    /// every branch — and a bundle of the objects the member lacks. The
    /// answer is kept as the job's status alone: its bundle goes back once,
    /// with the submit.
    ///
    /// **A fetch that brings the member nothing is not kept.** A member
    /// following origin asks every minute (§10.3), and almost every answer is
    /// "as you were": kept, they filled the job table — what an admin reads
    /// of the agent, and the [`KEPT`] jobs it holds — with polls, pushing the
    /// runs that did something out of it. One that brought commits, or that
    /// failed, is kept like any job.
    async fn fetch_for(self: &Arc<Self>, fetch: FetchJob) -> Result<JobView, JobError> {
        self.checkout(&fetch.repo)?;
        let started_ms = now_ms();
        let command = fetch_command(&fetch);
        let spec = match &fetch.branch {
            Some(b) => {
                FetchSpec::Branch(BranchName::parse(b).map_err(|e| JobError::Bad(e.to_string()))?)
            }
            None => FetchSpec::AllBranches,
        };
        let have = fetch
            .have
            .iter()
            .map(|o| Oid::parse(o).map_err(|e| JobError::Bad(format!("`{o}`: {e}"))))
            .collect::<Result<Vec<_>, _>>()?;
        if fetch.refresh || !self.fetched_within(&fetch.repo, SLICE_FRESH) {
            self.fetch(&fetch.repo).await?;
        }
        let jobs = Arc::clone(self);
        let repo = fetch.repo.clone();
        let held = have.clone();
        let max_commits = fetch.max_commits.map(|n| n as usize);
        let max_bytes = fetch
            .max_bytes
            .map(|n| usize::try_from(n).unwrap_or(usize::MAX));
        let found = spawn_blocking(move || {
            let c = jobs.checkout(&repo)?;
            c.repo()
                .bundle_for_fetch_sliced(&origin(), &spec, &held, max_commits, max_bytes)
                .map_err(|e| JobError::Bad(format!("bundling `{repo}`: {e}")))
        })
        .await
        .map_err(|e| JobError::Bad(e.to_string()))?;
        let id = JobId::random().to_string();
        let (status, fetched) = match found {
            Ok(f) if brought_nothing(&f, &have) => {
                return Ok(JobView {
                    id,
                    repo: fetch.repo,
                    status: JobStatus::Exited { code: Some(0) },
                    lines: 0,
                    bytes: 0,
                    outcome: None,
                    pushed: Vec::new(),
                    fetched: Some(Fetched::of(&f)),
                    listed: None,
                    staged: None,
                    tried: None,
                    phase: Phase::Ended,
                    command,
                    started_ms,
                    ended_ms: Some(now_ms()),
                })
            }
            Ok(f) => (JobStatus::Exited { code: Some(0) }, Some(Fetched::of(&f))),
            Err(e) => (JobStatus::Failed { why: e.to_string() }, None),
        };
        let (ended, _) = watch::channel(true);
        self.keep(
            id.clone(),
            Entry {
                repo: fetch.repo,
                kind: Kind::Fetch {
                    status: status.clone(),
                },
                line: Line {
                    branch: None,
                    base: None,
                    command,
                    started_ms,
                    slot_ms: None,
                    ended_ms: Some(now_ms()),
                },
                ended,
            },
        );
        let mut view = self.view(&id)?;
        view.fetched = fetched;
        Ok(view)
    }

    /// Fetch origin into `repo`'s checkout, so a base or a bundle's
    /// prerequisites origin holds are held here.
    async fn fetch(self: &Arc<Self>, repo: &str) -> Result<(), JobError> {
        if self.checkout(repo)?.origin.is_empty() {
            return Ok(());
        }
        // Offline, a run works on what the checkout holds; said, so a run that
        // then misses an object names the reason rather than only the object.
        if cluster::offline::is_offline() {
            tracing::warn!(
                repo,
                "offline: origin is not fetched — the run works on what this checkout holds"
            );
            return Ok(());
        }
        let jobs = Arc::clone(self);
        let name = repo.to_string();
        spawn_blocking(move || {
            let c = jobs.checkout(&name)?;
            c.repo()
                .fetch(&origin(), &FetchSpec::AllBranches)
                .map(|_| ())
                .map_err(|e| JobError::Bad(format!("fetching `{name}`'s origin: {e}")))
        })
        .await
        .map_err(|e| JobError::Bad(e.to_string()))??;
        self.fetched
            .lock()
            .unwrap()
            .insert(repo.to_string(), Instant::now());
        Ok(())
    }

    /// Whether `repo`'s origin was fetched into its checkout within `fresh`.
    fn fetched_within(&self, repo: &str, fresh: Duration) -> bool {
        self.fetched
            .lock()
            .unwrap()
            .get(repo)
            .is_some_and(|at| at.elapsed() < fresh)
    }

    /// Accept `run` and answer at once, in [`Phase::Fetching`]: everything
    /// that can take time — fetching origin, building its store, waiting for
    /// the checkout — happens in the job's own task, so a caller has the id
    /// in the time it takes to check the request. A run whose overlay names a
    /// chain this agent neither holds nor was sent is refused
    /// [`JobError::Missing`], before anything is kept. A member's run first
    /// waits for its checkout's setup to end (`gate`).
    async fn run(self: &Arc<Self>, run: RunJob, gate: Gate) -> Result<JobView, JobError> {
        self.run_as(run, gate, JobId::random().to_string()).await
    }

    /// [`Self::run`] under `id`: a fresh one, or the id a parked run had in
    /// the previous process, so the handle its caller holds still names it.
    async fn run_as(
        self: &Arc<Self>,
        run: RunJob,
        gate: Gate,
        id: String,
    ) -> Result<JobView, JobError> {
        self.checkout(&run.repo)?;
        let branch = BranchName::parse(&run.branch).map_err(|e| JobError::Bad(e.to_string()))?;
        let stage = match &run.stage {
            Some(rel) => Some(stage_path(rel, self.checkouts.stage_dir())?),
            None => None,
        };
        let overlay = self
            .chains
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resolve(&run.overlay)
            .map_err(|u| match u {
                Unresolved::Missing(m) => JobError::Missing(m),
                Unresolved::Misnamed(d) => {
                    JobError::Bad(format!("the overlay's chain {d} is not the chain it names"))
                }
            })?;
        let line = Line {
            branch: Some(run.branch.clone()),
            base: None,
            command: [run.program.clone()]
                .into_iter()
                .chain(run.args.iter().cloned())
                .collect(),
            started_ms: now_ms(),
            slot_ms: None,
            ended_ms: None,
        };
        let (ended, _) = watch::channel(false);
        self.running.fetch_add(1, Ordering::Relaxed);
        let repo = run.repo.clone();
        {
            // Held while the job is kept: its task records how far it got
            // only once it is in the table.
            let mut t = self.table();
            let task = self.spawn_carry(&id, run.clone(), overlay.clone(), branch, gate);
            keep_in(
                &mut t,
                id.clone(),
                Entry {
                    repo,
                    kind: Kind::Run {
                        task,
                        prep: Prep::Fetching,
                        outcome: None,
                        stage,
                        staged: None,
                        request: run,
                        overlay,
                        gate,
                        tried: None,
                    },
                    line,
                    ended,
                },
            );
        }
        // A run that arrives once the queue is parked joins the park: the
        // process may stop before it starts.
        if gate == Gate::AfterSetup && self.parked.load(Ordering::Relaxed) {
            let jobs = Arc::clone(self);
            tokio::spawn(async move { jobs.park().await });
        }
        self.view(&id)
    }

    /// Run `id`'s task, from its fetch to its end ([`Self::carry`]).
    fn spawn_carry(
        self: &Arc<Self>,
        id: &str,
        run: RunJob,
        overlay: Snapshot,
        branch: BranchName,
        gate: Gate,
    ) -> AbortHandle {
        let jobs = Arc::clone(self);
        let job = id.to_string();
        tokio::spawn(async move { jobs.carry(&job, run, overlay, branch, gate).await })
            .abort_handle()
    }

    /// Run job `id` from its fetch to its end: wait for its checkout's setup
    /// (`gate`), fetch origin and build its store, wait in the queue for the
    /// build slot, start its sandbox job, wait for it, stage what it built
    /// and, for a deploy, ask keep for the trial. The slot is given back once
    /// all of that is done.
    async fn carry(
        self: Arc<Self>,
        id: &str,
        run: RunJob,
        overlay: Snapshot,
        branch: BranchName,
        gate: Gate,
    ) {
        if gate == Gate::AfterSetup && self.setting_up.behind(&run.repo).is_some() {
            self.set_prep(id, Prep::SettingUp);
            self.setting_up.until_ended(&run.repo).await;
            self.set_prep(id, Prep::Fetching);
        }
        let repo = run.repo.clone();
        let deploy = run.deploy.clone();
        let started = match self.prepare(id, run, overlay, branch).await {
            Ok(request) => {
                self.set_prep(id, Prep::Queued);
                self.queue.join(id, false);
                self.queue.take(id, deploy.is_some()).await;
                self.set_slot(id);
                self.launch(&repo, request)
            }
            Err(e) => Err(e),
        };
        let handle = match started {
            Ok(started) => {
                self.set_prep(id, Prep::Started(started.id));
                started.handle
            }
            Err(e) => {
                self.set_prep(id, Prep::Stopped(JobStatus::Failed { why: e.to_string() }));
                let staged = self
                    .asked_to_stage(id)
                    .then(|| Staged::Not("the run did not start, so nothing was staged".into()));
                self.finished(id, None, staged, None);
                return;
            }
        };
        let outcome = handle.finish().await.ok();
        let staged = Arc::clone(&self).staging(id, outcome.as_ref()).await;
        let tried = match (&deploy, &staged) {
            (Some(service), Some(Staged::At(artifact))) => {
                Some(self.hand_off(id, service, artifact).await)
            }
            _ => None,
        };
        self.finished(id, outcome, staged, tried);
    }

    /// Start the sandbox job `request` on `repo`'s checkout.
    fn launch(&self, repo: &str, request: JobRequest) -> Result<StartedJob, JobError> {
        self.checkout(repo)?
            .server
            .start_job(DiskWriteGrant::issue(), request)
            .map_err(|e| JobError::Bad(format!("the job's log: {e}")))
    }

    /// Fetch origin for run `id` and build its store, with `overlay` laid
    /// down: the sandbox job it starts once it holds the build slot. The
    /// commit the run's store is on is recorded on the job: what it is a run
    /// of.
    ///
    /// **The store's own base, not the branch resolved apart from it.** A
    /// fetch moves origin's copy of a branch (`refs/remotes/origin/<b>`) and
    /// never the local one, and a store reads origin's copy first
    /// (`GitSource::base_at`); `rev-parse` of the branch names the local
    /// one. Recorded that way, a run on `main` after a push would name the
    /// commit before it, and a deploy of the pushed commit would cancel the
    /// very build that was making it.
    async fn prepare(
        self: &Arc<Self>,
        id: &str,
        run: RunJob,
        overlay: Snapshot,
        branch: BranchName,
    ) -> Result<JobRequest, JobError> {
        self.fetch(&run.repo).await?;
        self.sweep(&run.repo).await;
        let c = self.checkout(&run.repo)?;
        let store = VfsStore::on_branch(Arc::clone(&c.source), Rev::Branch(branch.clone()));
        store
            .restore(overlay)
            .map_err(|e| JobError::Bad(format!("the overlay: {e}")))?;
        if let Ok(Some(base)) = store.base() {
            if let Some(commit) = base.commit() {
                self.set_base(id, commit.to_string());
            }
        }
        let command = SandboxCommand::new(run.program)
            .args(run.args)
            .timeout(Duration::from_secs(run.timeout_secs))
            .priority(self.priority);
        Ok(JobRequest {
            branch,
            files: Arc::new(store),
            command,
        })
    }

    /// Run `id` is of commit `base`.
    fn set_base(&self, id: &str, base: String) {
        if let Some(entry) = self.table().0.get_mut(id) {
            entry.line.base = Some(base);
        }
    }

    /// Run `id` took the build slot now.
    fn set_slot(&self, id: &str) {
        if let Some(entry) = self.table().0.get_mut(id) {
            entry.line.slot_ms = Some(now_ms());
        }
    }

    /// Run `id` has got to `prep`.
    fn set_prep(&self, id: &str, to: Prep) {
        if let Some(Entry {
            kind: Kind::Run { prep, .. },
            ..
        }) = self.table().0.get_mut(id)
        {
            *prep = to;
        }
    }

    /// Whether run `id` asked to stage what it builds.
    fn asked_to_stage(&self, id: &str) -> bool {
        matches!(
            self.table().0.get(id),
            Some(Entry {
                kind: Kind::Run { stage: Some(_), .. },
                ..
            })
        )
    }

    /// Run `id`'s sandbox job and the checkout it runs in, once it has one.
    fn sandbox_of(&self, id: &str) -> Result<Option<(String, JobId)>, JobError> {
        let t = self.table();
        let e =
            t.0.get(id)
                .ok_or_else(|| JobError::NotFound(id.to_string()))?;
        Ok(match &e.kind {
            Kind::Run {
                prep: Prep::Started(j),
                ..
            } => Some((e.repo.clone(), j.clone())),
            _ => None,
        })
    }

    /// What run `id`, which ended with `outcome`, staged — `None` when it
    /// asked to stage nothing. A run that exited 0 stages what it built on the
    /// blocking pool, before it is marked ended: the checkout's build outputs
    /// are its own until then.
    async fn staging(self: Arc<Self>, id: &str, outcome: Option<&RunOutcome>) -> Option<Staged> {
        let (repo, rel) = {
            let t = self.table();
            t.0.get(id).and_then(|e| match &e.kind {
                Kind::Run { stage, .. } => stage.clone().map(|s| (e.repo.clone(), s)),
                _ => None,
            })
        }?;
        if !outcome.is_some_and(|o| o.exit_code == Some(0) && !o.timed_out) {
            return Some(Staged::Not(
                "the run did not exit 0, so nothing was staged".into(),
            ));
        }
        let id = id.to_string();
        let copied = spawn_blocking(move || self.stage(&id, &repo, &rel)).await;
        Some(copied.unwrap_or_else(|e| Staged::Not(format!("staging stopped: {e}"))))
    }

    /// Run `id` ended — by itself, or cancelled — having staged `staged` and,
    /// for a deploy, asked keep for the trial as `tried`. It leaves the queue
    /// and gives the build slot back, and its count is given back once,
    /// whichever comes first.
    fn finished(
        &self,
        id: &str,
        outcome: Option<RunOutcome>,
        staged: Option<Staged>,
        tried: Option<Tried>,
    ) {
        self.queue.leave(id);
        let mut t = self.table();
        let Some(e) = t.0.get_mut(id) else {
            self.running.fetch_sub(1, Ordering::Relaxed);
            return;
        };
        if *e.ended.borrow() {
            return;
        }
        if let Kind::Run {
            outcome: o,
            staged: s,
            tried: h,
            ..
        } = &mut e.kind
        {
            *o = outcome;
            *s = staged;
            *h = tried;
        }
        e.line.ended_ms = Some(now_ms());
        // Stored whether or not anyone waits on it: `send` drops a value no
        // receiver is subscribed to, and the job's view reads it.
        e.ended.send_replace(true);
        self.running.fetch_sub(1, Ordering::Relaxed);
    }

    async fn push(self: &Arc<Self>, push: PushJob) -> Result<JobView, JobError> {
        let c = self.checkout(&push.repo)?;
        if !c.push {
            return Err(JobError::NoPush(push.repo));
        }
        let started_ms = now_ms();
        let command = push_command(&push);
        let specs = push
            .specs
            .iter()
            .map(|l| l.spec())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| JobError::Bad(e.0))?;
        let bundle = push
            .bundle
            .as_deref()
            .map(decode_bundle)
            .transpose()
            .map_err(|e| JobError::Bad(e.0))?;
        self.fetch(&push.repo).await?;
        let jobs = Arc::clone(self);
        let repo = push.repo.clone();
        let made = spawn_blocking(move || {
            let c = jobs.checkout(&repo)?;
            if let Some(bundle) = &bundle {
                c.repo()
                    .take_bundle(bundle)
                    .map_err(|e| JobError::Bad(format!("the bundle: {e}")))?;
            }
            c.repo()
                .push_here(&origin(), &specs)
                .map_err(|e| JobError::Bad(e.to_string()))
        })
        .await
        .map_err(|e| JobError::Bad(e.to_string()))?;
        let (status, pushed) = match made {
            Ok(results) => (
                JobStatus::Exited { code: Some(0) },
                results.iter().map(Pushed::of).collect(),
            ),
            Err(e) => (JobStatus::Failed { why: e.to_string() }, Vec::new()),
        };
        let id = JobId::random().to_string();
        let (ended, _) = watch::channel(true);
        self.keep(
            id.clone(),
            Entry {
                repo: push.repo,
                kind: Kind::Push { status, pushed },
                line: Line {
                    branch: None,
                    base: None,
                    command,
                    started_ms,
                    slot_ms: None,
                    ended_ms: Some(now_ms()),
                },
                ended,
            },
        );
        self.view(&id)
    }

    /// Where job `id` stands.
    pub fn view(&self, id: &str) -> Result<JobView, JobError> {
        self.view_in(&self.table(), id)
    }

    /// [`Self::view`] read from the table `t`, already held.
    fn view_in(&self, t: &Table, id: &str) -> Result<JobView, JobError> {
        let e =
            t.0.get(id)
                .ok_or_else(|| JobError::NotFound(id.to_string()))?;
        let (command, started_ms, ended_ms) =
            (e.line.command.clone(), e.line.started_ms, e.line.ended_ms);
        Ok(match &e.kind {
            Kind::Push { status, pushed } => JobView {
                id: id.to_string(),
                repo: e.repo.clone(),
                status: status.clone(),
                lines: 0,
                bytes: 0,
                outcome: None,
                pushed: pushed.clone(),
                fetched: None,
                listed: None,
                staged: None,
                tried: None,
                phase: Phase::Ended,
                command,
                started_ms,
                ended_ms,
            },
            Kind::Fetch { status } => JobView {
                id: id.to_string(),
                repo: e.repo.clone(),
                status: status.clone(),
                lines: 0,
                bytes: 0,
                outcome: None,
                pushed: Vec::new(),
                fetched: None,
                listed: None,
                staged: None,
                tried: None,
                phase: Phase::Ended,
                command,
                started_ms,
                ended_ms,
            },
            Kind::Recalled { view } => view.clone(),
            Kind::Run {
                prep,
                outcome,
                staged,
                tried,
                ..
            } => {
                let ended = *e.ended.borrow();
                let (status, lines, bytes, phase) = match prep {
                    Prep::SettingUp | Prep::Fetching | Prep::Queued if ended => {
                        (JobStatus::Cancelled, 0, 0, Phase::Ended)
                    }
                    Prep::Queued => (
                        JobStatus::Queued,
                        0,
                        0,
                        Phase::Waiting {
                            behind: self.slot_behind(),
                        },
                    ),
                    Prep::SettingUp => (
                        JobStatus::Queued,
                        0,
                        0,
                        Phase::Waiting {
                            behind: self.setting_up.behind(&e.repo).unwrap_or_default(),
                        },
                    ),
                    Prep::Fetching => (JobStatus::Queued, 0, 0, Phase::Fetching),
                    Prep::Stopped(status) => (status.clone(), 0, 0, Phase::Ended),
                    Prep::Started(j) => {
                        let info = self
                            .checkout(&e.repo)
                            .ok()
                            .and_then(|c| c.server.query_job(j).ok())
                            .ok_or_else(|| JobError::NotFound(id.to_string()))?;
                        let phase = match &info.status {
                            _ if ended => Phase::Ended,
                            JobStatus::Queued => Phase::Waiting {
                                behind: self.holding(t, &e.repo),
                            },
                            JobStatus::Running => Phase::Running,
                            _ => Phase::Staging,
                        };
                        // Cancelled: its task is aborted, and the sandbox
                        // hears of it once the task is next polled.
                        let status = if ended && !info.status.is_finished() {
                            JobStatus::Cancelled
                        } else {
                            info.status
                        };
                        (status, info.lines, info.bytes, phase)
                    }
                };
                JobView {
                    id: id.to_string(),
                    repo: e.repo.clone(),
                    status,
                    lines,
                    bytes,
                    outcome: outcome.clone(),
                    pushed: Vec::new(),
                    fetched: None,
                    listed: None,
                    staged: staged.clone(),
                    tried: tried.clone(),
                    phase,
                    command,
                    started_ms,
                    ended_ms,
                }
            }
        })
    }

    /// What a run waiting in the queue waits behind: the run holding the slot,
    /// or the restart holding the queue.
    fn slot_behind(&self) -> Vec<String> {
        match self.queue.running() {
            Some(holder) => vec![holder.id],
            None if self.queue.held() => vec!["a restart".to_string()],
            None if !self.queue.is_open() => vec!["the process to be serving".to_string()],
            None => Vec::new(),
        }
    }

    /// Sweep the checkouts' build outputs if their disk is low ([`sweep`]), as a
    /// run of `repo` is about to add to it: on the blocking pool, since it
    /// walks and removes files, each step said in the agent's log.
    async fn sweep(&self, repo: &str) {
        let targets: Vec<Target> = {
            let t = self.table();
            self.checkouts
                .all()
                .map(|c| Target {
                    name: c.name.clone(),
                    dir: c.dir.join("target"),
                    held: !self.holding(&t, &c.name).is_empty(),
                })
                .collect()
        };
        let bars = Bars::of(self.checkouts.sweep());
        let lines = spawn_blocking(move || sweep(&targets, &bars, &volume_of))
            .await
            .unwrap_or_default();
        for line in lines {
            tracing::warn!(repo, "disk sweep: {line}");
        }
    }

    /// The runs holding `repo`'s checkout: those whose sandbox job is
    /// running, which the runs queued on it wait behind.
    fn holding(&self, t: &Table, repo: &str) -> Vec<String> {
        let Ok(c) = self.checkout(repo) else {
            return Vec::new();
        };
        let mut ids: Vec<String> =
            t.0.iter()
                .filter(|(_, e)| e.repo == repo)
                .filter_map(|(id, e)| match &e.kind {
                    Kind::Run {
                        prep: Prep::Started(j),
                        ..
                    } => c
                        .server
                        .query_job(j)
                        .is_ok_and(|i| i.status == JobStatus::Running)
                        .then(|| id.clone()),
                    _ => None,
                })
                .collect();
        ids.sort();
        ids
    }

    /// Copy `rel` — what run `id` of `repo` built — to the stage folder, for
    /// this machine's keep: written beside its final name under the run's own
    /// name and renamed into place, so keep never reads half a file and two
    /// runs staging at once never write one file between them.
    fn stage(&self, id: &str, repo: &str, rel: &str) -> Staged {
        let Some(dir) = self.checkouts.stage_dir() else {
            return Staged::Not("this agent's file names no stage_dir".into());
        };
        let Ok(c) = self.checkout(repo) else {
            return Staged::Not(format!("this agent holds no repository `{repo}`"));
        };
        let from = c.dir.join(rel);
        let Some(name) = from.file_name() else {
            return Staged::Not(format!("`{rel}` names no file"));
        };
        let to = dir.join(name);
        let part = dir.join(format!("{}.{id}.part", name.to_string_lossy()));
        let copied = std::fs::create_dir_all(dir)
            .and_then(|()| std::fs::copy(&from, &part))
            .and_then(|_| std::fs::rename(&part, &to));
        match copied {
            Ok(()) => Staged::At(to.display().to_string()),
            Err(e) => {
                // A copy that stopped short, or could not be renamed into
                // place, is nothing keep may run.
                let _ = std::fs::remove_file(&part);
                Staged::Not(format!("{} could not be staged: {e}", from.display()))
            }
        }
    }

    /// Job `id` once it has ended, or as it stands after `wait`.
    pub async fn wait(&self, id: &str, wait: Duration) -> Result<JobView, JobError> {
        let mut ended = {
            let t = self.table();
            t.0.get(id)
                .ok_or_else(|| JobError::NotFound(id.to_string()))?
                .ended
                .subscribe()
        };
        let _ = timeout(wait.min(MAX_WAIT), ended.wait_for(|e| *e)).await;
        self.view(id)
    }

    /// Job `id`'s log file — `None` while a run has not started its command,
    /// and so has written no log.
    pub fn log(&self, id: &str) -> Result<Option<PathBuf>, JobError> {
        let Some((repo, job)) = self.sandbox_of(id)? else {
            return Ok(None);
        };
        self.checkout(&repo)
            .ok()
            .and_then(|c| c.server.query_job(&job).ok())
            .map(|info| Some(info.log))
            .ok_or_else(|| JobError::NotFound(id.to_string()))
    }

    /// Cancel job `id`: its fetch is abandoned, or its command and everything
    /// it started are killed.
    pub fn cancel(&self, id: &str) -> Result<JobView, JobError> {
        let aborted = {
            let mut t = self.table();
            let e =
                t.0.get_mut(id)
                    .ok_or_else(|| JobError::NotFound(id.to_string()))?;
            let repo = e.repo.clone();
            match &mut e.kind {
                Kind::Run {
                    task, stage, prep, ..
                } => {
                    // A run whose command has ended is staging what it built,
                    // or done: its own task records how it ended, and what it
                    // staged.
                    let ended = match prep {
                        Prep::SettingUp | Prep::Fetching | Prep::Queued => false,
                        Prep::Stopped(_) => true,
                        Prep::Started(j) => self
                            .checkout(&repo)
                            .ok()
                            .and_then(|c| c.server.query_job(j).ok())
                            .is_some_and(|info| info.status.is_finished()),
                    };
                    if ended {
                        None
                    } else {
                        task.abort();
                        if matches!(prep, Prep::SettingUp | Prep::Fetching | Prep::Queued) {
                            *prep = Prep::Stopped(JobStatus::Cancelled);
                        }
                        Some(stage.is_some())
                    }
                }
                Kind::Push { .. } | Kind::Fetch { .. } | Kind::Recalled { .. } => None,
            }
        };
        if let Some(asked) = aborted {
            let staged =
                asked.then(|| Staged::Not("the run was cancelled, so nothing was staged".into()));
            self.finished(id, None, staged, None);
        }
        self.view(id)
    }

    /// Whether it takes jobs, its slot, and up to `limit` of the jobs it
    /// keeps, newest first.
    pub fn list(&self, limit: usize) -> AgentJobs {
        let ids: Vec<String> = self.table().1.iter().rev().take(limit).cloned().collect();
        let (slots, running) = self.slots();
        AgentJobs {
            enabled: self.enabled(),
            slots,
            running,
            jobs: ids.iter().filter_map(|id| self.line(id).ok()).collect(),
        }
    }

    /// Job `id` as [`Self::list`] shows it.
    fn line(&self, id: &str) -> Result<JobLine, JobError> {
        self.line_in(&self.table(), id)
    }

    /// [`Self::line`] read from the table `t`, already held.
    fn line_in(&self, t: &Table, id: &str) -> Result<JobLine, JobError> {
        let view = self.view_in(t, id)?;
        let e =
            t.0.get(id)
                .ok_or_else(|| JobError::NotFound(id.to_string()))?;
        let kind = match &e.kind {
            Kind::Run { .. } | Kind::Recalled { .. } => JobKind::Run,
            Kind::Push { .. } => JobKind::Push,
            Kind::Fetch { .. } => JobKind::Fetch,
        };
        Ok(JobLine {
            id: view.id,
            repo: view.repo,
            kind,
            branch: e.line.branch.clone(),
            base: e.line.base.clone(),
            command: e.line.command.clone(),
            status: view.status,
            lines: view.lines,
            bytes: view.bytes,
            started_ms: e.line.started_ms,
            slot_ms: e.line.slot_ms,
            ended_ms: e.line.ended_ms,
            changed: view.outcome.map_or(0, |o| o.changed.len()),
            phase: view.phase,
        })
    }

    /// Job `id`'s log from byte `from`, up to [`TAIL_MAX`] of it. A push or
    /// a fetch writes no log: its tail is empty, and ended.
    pub async fn tail(&self, id: &str, from: u64) -> Result<LogChunk, JobError> {
        let is_run = {
            let t = self.table();
            let e =
                t.0.get(id)
                    .ok_or_else(|| JobError::NotFound(id.to_string()))?;
            matches!(e.kind, Kind::Run { .. })
        };
        if !is_run {
            return Ok(LogChunk::of(from, &[], 0, true));
        }
        // Whether it had ended is read before the log is: an ended job's log
        // is then all there, and a reader that has caught up with it is done.
        let ended = self.view(id)?.status.is_finished();
        let Some(path) = self.log(id)? else {
            return Ok(LogChunk::of(from, &[], 0, ended));
        };
        let (bytes, size) = spawn_blocking(move || read_from(&path, from, TAIL_MAX))
            .await
            .map_err(|e| JobError::Bad(e.to_string()))?
            .map_err(|e| JobError::Bad(format!("job {id}'s log: {e}")))?;
        Ok(LogChunk::of(from, &bytes, size, ended))
    }

    /// Answer `ask` of job `id`'s log, read here so only the answer goes back
    /// ([`log_read`]). A run that has not started its command, a push and a
    /// fetch have an empty log.
    pub async fn read_log(&self, id: &str, ask: LogAsk) -> Result<LogRead, JobError> {
        let ended = self.view(id)?.status.is_finished();
        let path = match self.log(id)? {
            Some(path) => path,
            None => {
                return Ok(LogRead {
                    ended,
                    ..log_read::read(io::empty(), &ask).map_err(|e| JobError::Bad(e.to_string()))?
                })
            }
        };
        let read = spawn_blocking(move || {
            let file = File::open(&path)?;
            let size = file.metadata()?.len();
            // Only the bytes there when it was measured: a running job's
            // lines past them are the next read's.
            let read = log_read::read(BufReader::new(file.take(size)), &ask)?;
            Ok::<_, io::Error>(LogRead { size, ..read })
        })
        .await
        .map_err(|e| JobError::Bad(e.to_string()))?
        .map_err(|e| JobError::Bad(format!("job {id}'s log: {e}")))?;
        Ok(LogRead { ended, ..read })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlay::Overlay;
    use crate::wire::PushLine;

    /// **A reserved machine runs no build or test, and still pushes, fetches
    /// and lists**: the light work a house needs goes on.
    #[test]
    fn a_reserved_machine_refuses_runs_alone() {
        let run = Submit::Run(RunJob {
            repo: "candle".into(),
            branch: "main".into(),
            overlay: Overlay::default(),
            program: "cargo".into(),
            args: vec!["build".into()],
            timeout_secs: 60,
            stage: None,
            deploy: None,
        });
        let list = Submit::List(ListJob {
            repo: "candle".into(),
        });
        let push = Submit::Push(PushJob {
            repo: "candle".into(),
            bundle: None,
            specs: Vec::new(),
        });
        let free = Reservation::new();
        assert_eq!(reserved_for(&run, &free), None);
        let reserved = Reservation::new();
        reserved.observe(Some("rekordbox is open".into()), Instant::now());
        assert_eq!(
            reserved_for(&run, &reserved).as_deref(),
            Some("rekordbox is open")
        );
        assert_eq!(reserved_for(&list, &reserved), None);
        assert_eq!(reserved_for(&push, &reserved), None);
        assert_eq!(
            JobError::Reserved("rekordbox is open".into()).to_string(),
            "this machine is reserved — rekordbox is open: it runs no builds or tests until it \
             is released"
        );
    }

    /// **A push and a fetch are listed as the git command they make**: every
    /// ref of one atomic push, a delete as `:<ref>`.
    #[test]
    fn a_push_and_a_fetch_name_their_git_command() {
        let push = PushJob {
            repo: "candle".into(),
            bundle: None,
            specs: vec![
                PushLine {
                    target: "refs/heads/main".into(),
                    to: Some("0123456789abcdef0123456789abcdef01234567".into()),
                    expect: None,
                },
                PushLine {
                    target: "refs/tags/v1".into(),
                    to: None,
                    expect: Some("1111111111111111111111111111111111111111".into()),
                },
            ],
        };
        assert_eq!(
            push_command(&push),
            [
                "git",
                "push",
                "--atomic",
                "origin",
                "0123456789ab:refs/heads/main",
                ":refs/tags/v1"
            ]
        );
        let one = FetchJob {
            repo: "mind".into(),
            branch: Some("main".into()),
            have: Vec::new(),
            refresh: true,
            max_commits: None,
            max_bytes: None,
        };
        assert_eq!(fetch_command(&one), ["git", "fetch", "origin", "main"]);
        let all = FetchJob {
            branch: None,
            ..one
        };
        assert_eq!(fetch_command(&all), ["git", "fetch", "origin"]);
    }

    /// **A fetch brings nothing only when it has no objects to give and every
    /// branch it names is at a commit the member holds** — a new commit, or
    /// objects to take, make it worth keeping.
    #[test]
    fn a_fetch_brings_nothing_only_when_the_member_has_it_all() {
        let a = Oid::parse("1111111111111111111111111111111111111111").unwrap();
        let b = Oid::parse("2222222222222222222222222222222222222222").unwrap();
        let main = BranchName::parse("main").unwrap();
        let at = |o: &Oid, bundle: Option<Vec<u8>>| FetchBundle {
            tips: [(main.clone(), o.clone())].into(),
            bundle,
            partial: false,
            heads: Vec::new(),
        };
        assert!(brought_nothing(&at(&a, None), std::slice::from_ref(&a)));
        assert!(!brought_nothing(&at(&b, None), std::slice::from_ref(&a)));
        assert!(!brought_nothing(
            &at(&a, Some(b"PACK".to_vec())),
            std::slice::from_ref(&a)
        ));
        assert!(!brought_nothing(&at(&a, None), &[]));
    }

    /// A log is read from any byte, at most `max` of it, with its length; a
    /// read at or past its end is empty.
    #[test]
    fn a_log_is_read_from_a_byte() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("j.log");
        std::fs::write(&path, b"one\ntwo\nthree\n").unwrap();
        assert_eq!(
            read_from(&path, 0, 1024).unwrap(),
            (b"one\ntwo\nthree\n".to_vec(), 14)
        );
        assert_eq!(read_from(&path, 4, 3).unwrap(), (b"two".to_vec(), 14));
        assert_eq!(read_from(&path, 14, 1024).unwrap(), (Vec::new(), 14));
        assert_eq!(read_from(&path, 99, 1024).unwrap(), (Vec::new(), 14));
    }
}
