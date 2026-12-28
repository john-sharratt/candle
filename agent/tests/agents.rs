//! Agents (`docs/replicated_substrate.md` §11; §14.1's agent-selection table
//! is the gateway's, in `cluster::gateway::agents`). A local bare repository
//! stands in for `origin`; the member's and the agent's checkouts are clones
//! of it.
//!
//! - A run on an agent lays a store's changes down on the agent's checkout,
//!   and what the command changed comes back as deltas the member's own store
//!   takes.
//! - A push of commits the member built is made by the agent, under its
//!   lease; an agent without push rights refuses it.
//! - Through an in-process gateway, a member's job reaches an agent over
//!   `group:agent`, a repository opened pushing through the agents pushes from
//!   there, and one opened fetching through them — a mirror with no way to
//!   origin — follows origin's branch. Cut off, a member reaches only an agent
//!   in its own process, and without one the job is `no_agent`.
//! - An admin's member lists the agents, reads each one's jobs and logs, and
//!   switches one off and on (§11.7) — through the gateway, or directly to
//!   its own agent while cut off.

use std::net::IpAddr;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use agent::checkouts::Checkouts;
use agent::client::{AgentError, Agents, At};
use agent::config::{AgentConfig, CheckoutConfig, SweepConfig};
use agent::fetcher::AgentFetch;
use agent::jobs::{JobError, Jobs};
use agent::member::{Agent, APP};
use agent::overlay::Overlay;
use agent::pusher::AgentPush;
use agent::wire::{
    encode_bundle, FetchJob, JobKind, JobView, Phase, PushJob, PushLine, RunJob, Staged, Submit,
};
use cluster::dial::Connect;
use cluster::dispatch::RouteTable;
use cluster::frame::{BuildId, Capacity, MemberState, ModelId};
use cluster::gateway::{Choice, Hub, Need};
use cluster::handshake::GroupKey;
use cluster::member::{AppMember, Identity};
use cluster::pipe::memory::{pair, MemoryRx, MemoryTx};
use tempfile::TempDir;
use tokio::runtime::Handle;
use tokio::task::spawn_blocking;
use tokio::time::sleep;
use web::cluster::{streams, Gateway};
use zend_vfs::{
    BranchName, CommandPolicy, FileDelta, GitSource, JobStatus, Lease, Oid, Priority, PushOutcome,
    PushSpec, RemoteName, Repo, Rev, VfsStore,
};

const WITHIN: Duration = Duration::from_secs(20);

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "init.defaultBranch=main",
        ])
        .args(args)
        .output()
        .expect("git runs");
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// The shell a test job runs, and its arguments to copy `from` to `to`.
fn copy(from: &str, to: &str) -> (String, Vec<String>) {
    if cfg!(windows) {
        ("cmd".into(), vec!["/C".into(), format!("copy {from} {to}")])
    } else {
        ("sh".into(), vec!["-c".into(), format!("cp {from} {to}")])
    }
}

/// `origin` with one commit on `main`, and a member's and an agent's clone.
struct Repos {
    _root: TempDir,
    origin: std::path::PathBuf,
    member: std::path::PathBuf,
    agent: std::path::PathBuf,
    jobs: std::path::PathBuf,
}

fn repos() -> Repos {
    repos_with(&[])
}

/// [`repos`], with `files` — each a path and its text — in `main`'s first
/// commit beside `in.txt`.
fn repos_with(files: &[(&str, &str)]) -> Repos {
    let root = TempDir::new().unwrap();
    let origin = root.path().join("origin.git");
    std::fs::create_dir(&origin).unwrap();
    git(&origin, &["init", "-q", "--bare", "-b", "main"]);
    let seed = root.path().join("seed");
    std::fs::create_dir(&seed).unwrap();
    git(&seed, &["init", "-q", "-b", "main"]);
    std::fs::write(seed.join("in.txt"), b"hello\n").unwrap();
    for (path, text) in files {
        let at = seed.join(path);
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::fs::write(at, text).unwrap();
    }
    git(&seed, &["add", "-A"]);
    git(&seed, &["commit", "-q", "-m", "first"]);
    git(&seed, &["push", "-q", origin.to_str().unwrap(), "main"]);
    let clone = |name: &str| {
        let dir = root.path().join(name);
        git(
            root.path(),
            &[
                "clone",
                "-q",
                origin.to_str().unwrap(),
                dir.to_str().unwrap(),
            ],
        );
        dir
    };
    let member = clone("member");
    let agent = clone("agent");
    Repos {
        jobs: root.path().join("jobs"),
        _root: root,
        origin,
        member,
        agent,
    }
}

fn jobs_over(r: &Repos, push: bool) -> Arc<Jobs> {
    let cfg = AgentConfig {
        jobs_dir: r.jobs.clone(),
        build_hold_mins: 20,
        stage_dir: Some(r.jobs.join("stage")),
        checkouts: vec![CheckoutConfig {
            name: "r".into(),
            dir: r.agent.clone(),
            push,
            journal: false,
        }],
        sweep: SweepConfig::default(),
    };
    let shell = copy("a", "b").0;
    let checkouts = Checkouts::open(&cfg, &CommandPolicy::allowing([shell.as_str()])).unwrap();
    Jobs::new(checkouts, Priority::Normal, cfg.build_hold())
}

fn main() -> BranchName {
    BranchName::parse("main").unwrap()
}

/// The member's store over `main`, with `in.txt` changed.
fn changed_store(r: &Repos) -> VfsStore {
    let store = VfsStore::on_branch(GitSource::open(&r.member).unwrap(), Rev::Branch(main()));
    store.write("in.txt", "changed\n".into()).unwrap();
    store
}

fn run_job(store: &VfsStore) -> RunJob {
    let (program, args) = copy("in.txt", "out.txt");
    RunJob {
        repo: "r".into(),
        branch: "main".into(),
        overlay: Overlay::of(&store.snapshot()),
        program,
        args,
        timeout_secs: 60,
        stage: None,
        deploy: None,
    }
}

async fn ended(jobs: &Arc<Jobs>, mut view: JobView) -> JobView {
    let deadline = Instant::now() + WITHIN;
    while !view.status.is_finished() {
        assert!(Instant::now() < deadline, "the job never ended: {view:?}");
        view = jobs.wait(&view.id, Duration::from_secs(5)).await.unwrap();
    }
    view
}

/// **A run lays the member's changes on the agent's checkout, and what the
/// command changed comes back as deltas** the member's own store takes. The
/// agent's checkout is put back as it was.
#[tokio::test]
async fn a_run_on_an_agent_comes_back_as_deltas() {
    let r = repos();
    let jobs = jobs_over(&r, false);
    let store = changed_store(&r);
    let started = jobs.submit(Submit::Run(run_job(&store))).await.unwrap();
    let view = ended(&jobs, started).await;
    assert_eq!(view.status, JobStatus::Exited { code: Some(0) }, "{view:?}");
    let outcome = view.outcome.expect("a run that ended has its outcome");
    let changed: Vec<_> = outcome.changed.iter().map(|c| c.path.as_str()).collect();
    assert_eq!(changed, ["out.txt"]);
    for c in &outcome.changed {
        store
            .apply(&c.path, std::slice::from_ref(&c.delta))
            .unwrap();
    }
    assert_eq!(store.read("out.txt").unwrap().as_deref(), Some("changed\n"));
    assert_eq!(
        std::fs::read_to_string(r.agent.join("in.txt"))
            .unwrap()
            .replace("\r\n", "\n"),
        "hello\n",
        "the agent's checkout is its own again"
    );
    assert!(!r.agent.join("out.txt").exists());
    assert!(jobs.log(&view.id).unwrap().unwrap().is_file());
    assert_eq!(view.phase, Phase::Ended);
    assert_eq!(jobs.slots(), (1, 0));
}

/// **A run on `main` after a push is of the pushed commit**
/// (`docs/battlecities_app.md` §4.3, §8). Origin's `main` moves past the
/// agent's checkout, whose own `main` the run's fetch never moves; the run's
/// line names the commit its store read — the pushed one — so a deploy of that
/// commit finds this build making it rather than cancelling it.
#[tokio::test]
async fn a_run_after_a_push_is_of_the_pushed_commit() {
    let r = repos();
    std::fs::write(r.member.join("in.txt"), b"pushed\n").unwrap();
    git(&r.member, &["commit", "-q", "-am", "second"]);
    git(&r.member, &["push", "-q", "origin", "main"]);
    let pushed = git(&r.member, &["rev-parse", "HEAD"]).trim().to_string();
    let agents_own = git(&r.agent, &["rev-parse", "main"]).trim().to_string();
    assert_ne!(pushed, agents_own, "the agent's checkout is behind");

    let jobs = jobs_over(&r, false);
    let store = VfsStore::on_branch(GitSource::open(&r.member).unwrap(), Rev::Branch(main()));
    let started = jobs.submit(Submit::Run(run_job(&store))).await.unwrap();
    let view = ended(&jobs, started).await;
    assert_eq!(view.status, JobStatus::Exited { code: Some(0) }, "{view:?}");
    let listed = jobs.list(10).jobs;
    let line = listed
        .iter()
        .find(|l| l.id == view.id)
        .expect("the run is listed");
    assert_eq!(line.base.as_deref(), Some(pushed.as_str()));
}

/// One `.agent/setup.yaml` command running `script` in the test's shell.
fn setup_command(script: &str) -> String {
    let (program, flag) = if cfg!(windows) {
        ("cmd", "/C")
    } else {
        ("sh", "-c")
    };
    format!("  - program: {program}\n    args: ['{flag}', '{script}']\n")
}

/// The test shell's script writing `done` to `file`.
fn write_marker(file: &Path) -> String {
    if cfg!(windows) {
        format!("echo done> {}", file.display())
    } else {
        format!("echo done > {}", file.display())
    }
}

/// The test shell's script failing with exit code 1.
fn fail() -> String {
    "exit 1".to_string()
}

/// **A checkout's declared setup runs at start, before a member's run on
/// it**: the run submitted at once — before the setup's command could have
/// started — waits for it, and finds what it made; both are kept and listed.
#[tokio::test]
async fn a_checkouts_setup_runs_before_a_members_run_on_it() {
    let marks = TempDir::new().unwrap();
    let marker = marks.path().join("set-up");
    let setup = format!("commands:\n{}", setup_command(&write_marker(&marker)));
    let r = repos_with(&[(".agent/setup.yaml", &setup)]);
    let jobs = jobs_over(&r, false);
    jobs.set_up();
    let (program, args) = copy(&marker.display().to_string(), "out.txt");
    let run = RunJob {
        program,
        args,
        ..run_job(&changed_store(&r))
    };
    let started = jobs.submit(Submit::Run(run)).await.unwrap();
    let view = ended(&jobs, started).await;
    assert_eq!(view.status, JobStatus::Exited { code: Some(0) }, "{view:?}");
    let listed = jobs.list(10).jobs;
    assert_eq!(listed.len(), 2, "{listed:?}");
    let setup_run = &listed[1];
    assert_eq!(setup_run.status, JobStatus::Exited { code: Some(0) });
    assert_eq!(setup_run.branch.as_deref(), Some("main"));
    assert_eq!(setup_run.command[0], copy("a", "b").0);
    assert!(setup_run.ended_ms.unwrap() <= view.ended_ms.unwrap());
    assert_eq!(
        std::fs::read_to_string(marker).unwrap().trim(),
        "done",
        "the setup's command ran"
    );
}

/// **A setup command that fails is said and the next one still runs**, each
/// kept as a run with its own status; a checkout with no setup file runs
/// nothing and holds no run back.
#[tokio::test]
async fn a_failed_setup_command_is_kept_and_the_next_one_runs() {
    let marks = TempDir::new().unwrap();
    let marker = marks.path().join("second");
    let setup = format!(
        "commands:\n{}{}",
        setup_command(&fail()),
        setup_command(&write_marker(&marker))
    );
    let r = repos_with(&[(".agent/setup.yaml", &setup)]);
    let jobs = jobs_over(&r, false);
    jobs.set_up();
    tokio::time::timeout(WITHIN, jobs.setup_ended("r"))
        .await
        .expect("the setup ends");
    let listed = jobs.list(10).jobs;
    let statuses: Vec<_> = listed.iter().rev().map(|l| l.status.clone()).collect();
    assert_eq!(
        statuses,
        [
            JobStatus::Exited { code: Some(1) },
            JobStatus::Exited { code: Some(0) }
        ]
    );
    assert!(marker.is_file(), "the command after the failed one ran");

    let bare = repos();
    let jobs = jobs_over(&bare, false);
    jobs.set_up();
    tokio::time::timeout(WITHIN, jobs.setup_ended("r"))
        .await
        .expect("no setup ends at once");
    assert!(jobs.list(10).jobs.is_empty());
    let view = ended(
        &jobs,
        jobs.submit(Submit::Run(run_job(&changed_store(&bare))))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(view.status, JobStatus::Exited { code: Some(0) }, "{view:?}");
}

/// **A run whose chains the agent lacks is refused naming them, and runs once
/// they are sent**: names alone are refused `Missing` with each digest, kept
/// as no job; the same run carrying them starts; and the names alone then
/// start too, from the chains the agent holds.
#[tokio::test]
async fn a_run_by_name_asks_for_the_chains_it_lacks() {
    let r = repos();
    let jobs = jobs_over(&r, false);
    let store = changed_store(&r);
    let job = run_job(&store);
    let named = RunJob {
        overlay: job.overlay.named(),
        ..job.clone()
    };
    let digests: Vec<String> = job.overlay.chains.values().cloned().collect();
    assert_eq!(
        jobs.submit(Submit::Run(named.clone())).await.unwrap_err(),
        JobError::Missing(digests.clone())
    );
    assert!(
        jobs.list(10).jobs.is_empty(),
        "a refused run is kept as no job"
    );
    let carrying = RunJob {
        overlay: job.overlay.carrying(&digests),
        ..job.clone()
    };
    let first = ended(&jobs, jobs.submit(Submit::Run(carrying)).await.unwrap()).await;
    assert_eq!(
        first.status,
        JobStatus::Exited { code: Some(0) },
        "{first:?}"
    );
    let again = ended(&jobs, jobs.submit(Submit::Run(named)).await.unwrap()).await;
    assert_eq!(
        again.status,
        JobStatus::Exited { code: Some(0) },
        "{again:?}"
    );
    let changed = &again.outcome.unwrap().changed;
    assert!(
        matches!(&changed[0].delta.delta, FileDelta::Replace { content } if content == "changed\n"),
        "the run by name laid the held chain down: {changed:?}"
    );
}

/// The shell a test job runs, and its arguments to wait `secs` seconds.
fn pause(secs: u32) -> (String, Vec<String>) {
    if cfg!(windows) {
        (
            "cmd".into(),
            vec!["/C".into(), format!("ping -n {} 127.0.0.1 >NUL", secs + 1)],
        )
    } else {
        ("sh".into(), vec!["-c".into(), format!("sleep {secs}")])
    }
}

/// `jobs`'s view of `id` once `done` holds of it.
async fn view_once(jobs: &Arc<Jobs>, id: &str, done: impl Fn(&JobView) -> bool) -> JobView {
    let deadline = Instant::now() + WITHIN;
    loop {
        let view = jobs.view(id).unwrap();
        if done(&view) {
            return view;
        }
        assert!(Instant::now() < deadline, "never came to pass: {view:?}");
        sleep(Duration::from_millis(20)).await;
    }
}

/// **A run is answered before origin is fetched**: its first view is the
/// fetch, with no log yet; a second run on the same checkout waits behind the
/// first, naming it; and cancelling the waiting one ends it, cancelled, while
/// the first runs on.
#[tokio::test]
async fn a_run_answers_at_once_and_says_where_it_is() {
    let r = repos();
    let jobs = jobs_over(&r, false);
    let store = changed_store(&r);
    let (program, args) = pause(3);
    let slow = RunJob {
        program,
        args,
        ..run_job(&store)
    };
    let first = jobs.submit(Submit::Run(slow.clone())).await.unwrap();
    assert_eq!(
        (first.status.clone(), first.phase.clone(), first.bytes),
        (JobStatus::Queued, Phase::Fetching, 0)
    );
    assert_eq!(
        jobs.tail(&first.id, 0).await.unwrap().size,
        0,
        "a run that has not started has no log"
    );
    view_once(&jobs, &first.id, |v| v.phase == Phase::Running).await;
    let second = jobs.submit(Submit::Run(slow)).await.unwrap();
    let waiting = view_once(&jobs, &second.id, |v| v.phase != Phase::Fetching).await;
    assert_eq!(
        waiting.phase,
        Phase::Waiting {
            behind: vec![first.id.clone()]
        }
    );
    let cancelled = jobs.cancel(&second.id).unwrap();
    assert_eq!(
        (cancelled.status, cancelled.phase),
        (JobStatus::Cancelled, Phase::Ended)
    );
    let done = ended(&jobs, first).await;
    assert_eq!(done.status, JobStatus::Exited { code: Some(0) }, "{done:?}");
    assert_eq!(jobs.slots(), (1, 0));
}

/// **A hold sets aside a run that is no deploy**
/// (`docs/build_agent.md` §3): the hold drains without waiting for it, the
/// run waits behind the restart under its own id, and once the hold ends it
/// runs again from its start and ends as it would have.
#[tokio::test]
async fn a_hold_sets_aside_a_run_that_is_no_deploy() {
    let r = repos();
    let jobs = jobs_over(&r, false);
    let store = changed_store(&r);
    let (program, args) = pause(3);
    let test = RunJob {
        program,
        args,
        ..run_job(&store)
    };
    let first = jobs.submit(Submit::Run(test)).await.unwrap();
    view_once(&jobs, &first.id, |v| v.phase == Phase::Running).await;
    let hold = jobs.hold();
    tokio::time::timeout(Duration::from_secs(2), hold.until_drained())
        .await
        .expect("a hold does not wait for a run that is no deploy");
    let set_aside = view_once(&jobs, &first.id, |v| v.phase != Phase::Running).await;
    assert_eq!(
        (set_aside.status, set_aside.phase),
        (
            JobStatus::Queued,
            Phase::Waiting {
                behind: vec!["a restart".into()]
            }
        )
    );
    assert!(!jobs.slot_free());
    drop(hold);
    let done = ended(&jobs, first).await;
    assert_eq!(done.status, JobStatus::Exited { code: Some(0) }, "{done:?}");
    assert_eq!(jobs.slots(), (1, 0));
}

/// **A hold waits for a deploy's build**, and drains once it has ended; in a
/// process that is not well, it does not wait.
#[tokio::test]
async fn a_hold_waits_for_a_deploy_unless_the_process_is_unwell() {
    let r = repos();
    let jobs = jobs_over(&r, false);
    let store = changed_store(&r);
    let (program, args) = pause(3);
    let deploy = RunJob {
        program,
        args,
        deploy: Some("battlecities".into()),
        ..run_job(&store)
    };
    let first = jobs.submit(Submit::Run(deploy.clone())).await.unwrap();
    view_once(&jobs, &first.id, |v| v.phase == Phase::Running).await;
    let hold = jobs.hold();
    sleep(Duration::from_millis(1200)).await;
    assert!(!hold.drained(), "the deploy is still building");
    assert!(
        hold.waiting_for().starts_with("battlecities deploy, "),
        "{}",
        hold.waiting_for()
    );
    let done = ended(&jobs, first).await;
    assert_eq!(done.status, JobStatus::Exited { code: Some(0) }, "{done:?}");
    tokio::time::timeout(WITHIN, hold.until_drained())
        .await
        .expect("drained once the deploy ended");
    drop(hold);

    let unwell = jobs_over(&r, false);
    unwell.set_health(Arc::new(|| false));
    let second = unwell.submit(Submit::Run(deploy)).await.unwrap();
    view_once(&unwell, &second.id, |v| v.phase == Phase::Running).await;
    let hold = unwell.hold();
    tokio::time::timeout(Duration::from_secs(2), hold.until_drained())
        .await
        .expect("an unwell process is not waited for");
}

/// **A queue waiting for its process to serve starts nothing**, and runs
/// what it took once it opens.
#[tokio::test]
async fn a_queue_starts_once_the_process_is_serving() {
    let r = repos();
    let jobs = jobs_over(&r, false);
    jobs.wait_for_serving();
    let store = changed_store(&r);
    let first = jobs.submit(Submit::Run(run_job(&store))).await.unwrap();
    let waiting = view_once(&jobs, &first.id, |v| v.phase != Phase::Fetching).await;
    assert_eq!(
        waiting.phase,
        Phase::Waiting {
            behind: vec!["the process to be serving".into()]
        }
    );
    jobs.open().await;
    let done = ended(&jobs, first).await;
    assert_eq!(done.status, JobStatus::Exited { code: Some(0) }, "{done:?}");
}

/// **A run whose fetch fails is a failed job, not a refused submit**: it was
/// accepted at once, so it ends `failed`, naming the fetch, with an empty
/// log and nothing staged.
#[tokio::test]
async fn a_run_whose_fetch_fails_ends_failed() {
    let r = repos();
    let gone = r.origin.with_extension("missing");
    git(
        &r.agent,
        &["remote", "set-url", "origin", gone.to_str().unwrap()],
    );
    let jobs = jobs_over(&r, false);
    let store = changed_store(&r);
    let job = RunJob {
        stage: Some("out.txt".into()),
        ..run_job(&store)
    };
    let view = ended(&jobs, jobs.submit(Submit::Run(job)).await.unwrap()).await;
    let JobStatus::Failed { why } = &view.status else {
        panic!("{view:?}");
    };
    assert!(why.contains("fetching"), "{why}");
    assert_eq!(view.phase, Phase::Ended);
    assert_eq!(
        view.staged,
        Some(Staged::Not(
            "the run did not start, so nothing was staged".into()
        ))
    );
    assert_eq!(jobs.log(&view.id).unwrap(), None);
    assert_eq!(jobs.slots(), (1, 0));
}

/// **A run that asks to stage what it built leaves it in the stage folder**:
/// the build output — ignored by git, as a real build's is — copied there once
/// the run exits 0, and the job's view says where.
#[tokio::test]
async fn a_run_stages_what_it_built_for_keep() {
    let r = repos();
    std::fs::create_dir(r.agent.join("build")).unwrap();
    std::fs::write(r.agent.join(".git/info/exclude"), b"build/\n").unwrap();
    let jobs = jobs_over(&r, false);
    let store = changed_store(&r);
    let built = if cfg!(windows) {
        "build\\app.bin"
    } else {
        "build/app.bin"
    };
    let (program, args) = copy("in.txt", built);
    let job = RunJob {
        program,
        args,
        stage: Some("build/app.bin".into()),
        ..run_job(&store)
    };
    let view = ended(&jobs, jobs.submit(Submit::Run(job)).await.unwrap()).await;
    let staged = r.jobs.join("stage").join("app.bin");
    assert_eq!(
        view.staged,
        Some(Staged::At(staged.display().to_string())),
        "{view:?}"
    );
    assert_eq!(
        std::fs::read_to_string(&staged)
            .unwrap()
            .replace("\r\n", "\n"),
        "changed\n"
    );
    let outside = RunJob {
        stage: Some("../escape.bin".into()),
        ..run_job(&store)
    };
    let refused = jobs.submit(Submit::Run(outside)).await.unwrap_err();
    assert_eq!(
        refused,
        JobError::Bad("`../escape.bin` is not a file inside the checkout".into())
    );
}

/// A commit the member built is pushed by the agent through a bundle, under
/// its lease; an agent without push rights refuses the push.
#[tokio::test]
async fn a_push_is_made_by_the_agent_with_its_credentials() {
    let r = repos();
    std::fs::write(r.member.join("in.txt"), b"two\n").unwrap();
    git(&r.member, &["commit", "-q", "-am", "second"]);
    let first = Oid::parse(git(&r.member, &["rev-parse", "origin/main"]).trim()).unwrap();
    let second = Oid::parse(git(&r.member, &["rev-parse", "HEAD"]).trim()).unwrap();
    let specs = [PushSpec::branch(
        second.clone(),
        main(),
        Lease::Expect(first),
    )];
    let origin = RemoteName::parse("origin").unwrap();
    let bundle = Repo::open(&r.member)
        .unwrap()
        .bundle_for_push(&origin, &specs)
        .unwrap();
    let job = PushJob {
        repo: "r".into(),
        bundle: bundle.as_deref().map(encode_bundle),
        specs: specs.iter().map(PushLine::of).collect(),
    };

    let refused = jobs_over(&r, false).submit(Submit::Push(job.clone())).await;
    assert_eq!(refused.unwrap_err(), JobError::NoPush("r".into()));

    let pushed = jobs_over(&r, true).submit(Submit::Push(job)).await.unwrap();
    assert_eq!(pushed.status, JobStatus::Exited { code: Some(0) });
    assert_eq!(pushed.pushed[0].outcome, PushOutcome::FastForward);
    assert_eq!(
        git(&r.origin, &["rev-parse", "main"]).trim(),
        second.to_string()
    );
}

fn key() -> GroupKey {
    GroupKey::from_bytes([3; 32])
}

/// A member's way to the in-process gateway, for `app`.
struct ToGateway {
    gateway: Arc<Gateway>,
    app: &'static str,
}

impl Connect for ToGateway {
    type Tx = MemoryTx;
    type Rx = MemoryRx;
    async fn connect(&mut self) -> Result<(MemoryTx, MemoryRx), String> {
        let (m, g) = pair(8 << 20);
        let gateway = self.gateway.clone();
        let app = self.app;
        let ip = IpAddr::from([10, 0, 0, 9]);
        tokio::spawn(async move {
            let hub = gateway.hub.clone();
            hub.serve(app, ip, g.tx, g.rx, move |s| {
                streams::serve(&gateway, ip, s)
            })
            .await;
        });
        Ok((m.tx, m.rx))
    }
}

/// A zend member with no tenant behind it: only its jobs go anywhere.
fn zend_member(node: u64) -> Arc<AppMember> {
    AppMember::new(
        Identity {
            app: "zend".into(),
            node,
            host: "m".into(),
            card: node,
            build: BuildId {
                count: 1,
                hash: "h".into(),
                local: String::new(),
            },
            model: Some(ModelId {
                arch: "Qwen4Exp".into(),
                weights: [1; 32],
                tokenizer: [1; 32],
                rope: "yarn".into(),
                describe: "model".into(),
            }),
            repos: Vec::new(),
            leaseholder: true,
        },
        key(),
        vec!["https://gw".into()],
        RouteTable::new(Vec::new()).unwrap(),
        Box::new(|| Capacity {
            state: MemberState::Ready,
            ..Capacity::default()
        }),
        None,
        Instant::now(),
    )
}

async fn until(what: &str, mut ok: impl FnMut() -> bool) {
    let deadline = Instant::now() + WITHIN;
    while !ok() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        sleep(Duration::from_millis(20)).await;
    }
}

/// **A zend tool runs on an agent**: a member's job goes up `group:agent`,
/// the gateway picks the agent holding the repository and claims its
/// lineage there, and the outcome and log come back. A repository opened
/// pushing through the agents pushes from the agent's checkout.
#[tokio::test]
async fn a_members_jobs_reach_an_agent_through_the_gateway() {
    let r = repos();
    let gateway = Gateway::with_hub(Hub::new(key(), "gw"));
    let jobs = jobs_over(&r, true);
    let agent = Agent::new(0xa1, "agent".into(), key(), vec!["https://gw".into()], jobs);
    agent.dial(
        0,
        ToGateway {
            gateway: gateway.clone(),
            app: APP,
        },
    );
    let member = zend_member(0x1);
    let run = member.clone();
    let to = ToGateway {
        gateway: gateway.clone(),
        app: "zend",
    };
    tokio::spawn(async move { run.run(0, to, |conn| conn.reset()).await });
    let hub = gateway.hub.clone();
    until("the agent ready and the member admitted", || {
        member.admitted() && hub.member(APP, 0xa1).is_some_and(|m| m.ready())
    })
    .await;

    let agents = Agents::new(member.clone(), None);
    let store = changed_store(&r);
    let ran = agents.run("conv-1", run_job(&store), None).await.unwrap();
    assert_eq!(ran.at, At::Agent(0xa1));
    assert_eq!(ran.view.status, JobStatus::Exited { code: Some(0) });
    let changed = &ran.outcome.as_ref().unwrap().changed;
    assert!(
        matches!(&changed[0].delta.delta, FileDelta::Replace { content } if content == "changed\n"),
        "{changed:?}"
    );
    let need = Need {
        repo: "r".into(),
        toolchain: None,
        workspace: None,
        push: false,
    };
    until("the lineage claimed by the agent", || {
        hub.pick_agent(APP, Some("conv-1"), &need) == Choice::Run(0xa1)
    })
    .await;

    // A push from the member's checkout is made by the agent.
    std::fs::write(r.member.join("in.txt"), b"three\n").unwrap();
    git(&r.member, &["commit", "-q", "-am", "third"]);
    let tip = Oid::parse(git(&r.member, &["rev-parse", "HEAD"]).trim()).unwrap();
    let before = Oid::parse(git(&r.member, &["rev-parse", "origin/main"]).trim()).unwrap();
    let pusher = AgentPush::shared(agents.clone(), Handle::current(), "r");
    let dir = r.member.clone();
    let spec = PushSpec::branch(tip.clone(), main(), Lease::Expect(before));
    let pushed = spawn_blocking(move || {
        Repo::open(&dir)
            .unwrap()
            .pushing_through(pusher)
            .push(&RemoteName::parse("origin").unwrap(), &[spec])
    })
    .await
    .unwrap()
    .unwrap();
    assert_eq!(pushed[0].outcome, PushOutcome::FastForward);
    assert_eq!(
        git(&r.origin, &["rev-parse", "main"]).trim(),
        tip.to_string()
    );

    // A mirror that cannot reach origin — its `origin` names the agent, not a
    // URL — follows origin through the agent (§10.3).
    let mirror = r.jobs.parent().unwrap().join("mirror");
    std::fs::create_dir(&mirror).unwrap();
    git(&mirror, &["init", "-q", "-b", "main"]);
    git(&mirror, &["remote", "add", "origin", "agent:r"]);
    let taken = Arc::new(AtomicUsize::new(0));
    let fetcher = AgentFetch::shared(agents.clone(), Handle::current(), "r", taken.clone());
    let pulled = spawn_blocking(move || {
        Repo::open(&mirror)
            .unwrap()
            .fetching_through(fetcher)
            .pull_branch(&main())
    })
    .await
    .unwrap()
    .unwrap();
    assert_eq!(pulled.on_origin, Some(tip.clone()));
    assert_eq!(pulled.tip, Some(tip));
    assert_eq!(taken.load(Ordering::Relaxed), 1, "one answer, one pack");
}

/// **An admin's member lists the agents, reads what one ran and its log, and
/// switches it off and on through the gateway** (§11.7). Off, the gateway
/// routes it no job and the job is `no_agent`; back on, it takes jobs again.
#[tokio::test]
async fn an_agent_is_watched_and_switched_through_the_gateway() {
    let r = repos();
    let gateway = Gateway::with_hub(Hub::new(key(), "gw"));
    let agent = Agent::new(
        0xa1,
        "build-1".into(),
        key(),
        vec!["https://gw".into()],
        jobs_over(&r, false),
    );
    agent.dial(
        0,
        ToGateway {
            gateway: gateway.clone(),
            app: APP,
        },
    );
    let member = zend_member(0x3);
    let run = member.clone();
    let to = ToGateway {
        gateway: gateway.clone(),
        app: "zend",
    };
    tokio::spawn(async move { run.run(0, to, |conn| conn.reset()).await });
    let hub = gateway.hub.clone();
    until("the agent ready and the member admitted", || {
        member.admitted() && hub.member(APP, 0xa1).is_some_and(|m| m.ready())
    })
    .await;

    let agents = Agents::new(member.clone(), None);
    let listed = agents.listing().await.unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(
        (
            listed[0].node.as_str(),
            listed[0].host.as_str(),
            listed[0].state.as_str()
        ),
        ("00000000000000a1", "build-1", "ready")
    );
    assert_eq!(listed[0].repos[0].name, "r");
    assert!(listed[0].connected_ms > 0);

    let store = changed_store(&r);
    let job = run_job(&store);
    let ran = agents.run("conv-3", job.clone(), None).await.unwrap();
    let at = agents.at(0xa1);
    assert_eq!(at, At::Agent(0xa1));
    let listing = agents.jobs_of(at, 10).await.unwrap();
    assert!(listing.enabled);
    assert_eq!((listing.slots, listing.running), (1, 0));
    let line = &listing.jobs[0];
    assert_eq!(line.id, ran.view.id);
    assert_eq!(line.kind, JobKind::Run);
    assert_eq!(line.branch.as_deref(), Some("main"));
    let want: Vec<String> = [job.program.clone()].into_iter().chain(job.args).collect();
    assert_eq!(line.command, want);
    assert_eq!(line.status, JobStatus::Exited { code: Some(0) });
    assert_eq!(line.changed, 1);
    assert!(line.ended_ms.is_some_and(|e| e >= line.started_ms));

    // The tail of an ended job is the whole log, and nothing past its end.
    let tail = agents.tail(at, &ran.view.id, 0).await.unwrap();
    assert!(tail.ended);
    assert_eq!(tail.bytes().unwrap(), ran.log);
    assert_eq!(tail.size, ran.log.len() as u64);
    let past = agents.tail(at, &ran.view.id, tail.size).await.unwrap();
    assert!(past.bytes().unwrap().is_empty() && past.ended);

    // Off: the gateway hears it at once, routes it nothing, and lists it so.
    assert!(!agents.switch(at, false).await.unwrap());
    until("the agent disabled on the gateway", || {
        hub.member(APP, 0xa1)
            .is_some_and(|m| m.state() == MemberState::Disabled)
    })
    .await;
    assert_eq!(agents.listing().await.unwrap()[0].state, "disabled");
    let refused = agents.run("conv-3", run_job(&store), None).await;
    assert!(
        matches!(refused, Err(AgentError::NoAgent(_))),
        "{refused:?}"
    );
    // What it ran can still be read.
    assert!(!agents.jobs_of(at, 10).await.unwrap().enabled);

    assert!(agents.switch(at, true).await.unwrap());
    until("the agent ready again", || {
        hub.member(APP, 0xa1).is_some_and(|m| m.ready())
    })
    .await;
    let again = agents.run("conv-3", run_job(&store), None).await.unwrap();
    assert_eq!(again.view.status, JobStatus::Exited { code: Some(0) });
}

/// Cut off, a member lists the agent in its own process and switches it
/// directly; switched off, that agent refuses a job as `no_agent`.
#[tokio::test]
async fn a_cut_off_member_watches_and_switches_its_own_agent() {
    let r = repos();
    let jobs = jobs_over(&r, false);
    let agents = Agents::new(zend_member(0x4), Some(Arc::clone(&jobs)));
    let listed = agents.listing().await.unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(
        (listed[0].host.as_str(), listed[0].state.as_str()),
        ("m", "ready")
    );
    let node = u64::from_str_radix(&listed[0].node, 16).unwrap();
    assert_eq!(agents.at(node), At::InProcess);

    let store = changed_store(&r);
    let ran = agents.run("conv-4", run_job(&store), None).await.unwrap();
    let listing = agents.jobs_of(At::InProcess, 10).await.unwrap();
    assert_eq!(listing.jobs[0].id, ran.view.id);
    assert_eq!(
        agents
            .tail(At::InProcess, &ran.view.id, 0)
            .await
            .unwrap()
            .bytes()
            .unwrap(),
        ran.log
    );

    assert!(!agents.switch(At::InProcess, false).await.unwrap());
    assert_eq!(agents.listing().await.unwrap()[0].state, "disabled");
    let refused = agents.run("conv-4", run_job(&store), None).await;
    assert!(
        matches!(refused, Err(AgentError::NoAgent(_))),
        "{refused:?}"
    );
    assert!(agents.switch(At::InProcess, true).await.unwrap());
    assert!(jobs.enabled());
}

/// **Cut off, a job pinned to another agent is refused**, not run on the
/// member's own; pinned to its own agent, it runs there, and the node it
/// answers is that agent's.
#[tokio::test]
async fn a_cut_off_member_runs_a_pinned_job_only_on_its_own_agent() {
    let r = repos();
    let jobs = jobs_over(&r, false);
    let agents = Agents::new(zend_member(0x5), Some(Arc::clone(&jobs)));
    let own = u64::from_str_radix(&agents.listing().await.unwrap()[0].node, 16).unwrap();
    let store = changed_store(&r);

    let elsewhere = agents
        .submit("conv-5", run_job(&store), Some(own ^ 1))
        .await;
    assert!(
        matches!(&elsewhere, Err(AgentError::NoAgent(why)) if why.contains("out of reach")),
        "{elsewhere:?}"
    );
    assert!(jobs.list(10).jobs.is_empty(), "nothing ran");

    let (at, view) = agents
        .submit("conv-5", run_job(&store), Some(own))
        .await
        .unwrap();
    assert_eq!(at, At::InProcess);
    assert_eq!(agents.node_of(at).unwrap(), own);
    assert_eq!(agents.at(own), At::InProcess);
    ended(&jobs, view).await;
}

/// Cut off, a member's job goes to the agent in its own process, and with
/// none it is `no_agent` — never run on the member's own checkout.
#[tokio::test]
async fn a_cut_off_member_reaches_only_its_own_agent() {
    let r = repos();
    let member = zend_member(0x2);
    let store = changed_store(&r);
    let none = Agents::new(member.clone(), None)
        .run("conv-2", run_job(&store), None)
        .await;
    assert!(matches!(none, Err(AgentError::NoAgent(_))), "{none:?}");
    let own = Agents::new(member.clone(), Some(jobs_over(&r, false)))
        .run("conv-2", run_job(&store), None)
        .await
        .unwrap();
    assert_eq!(own.at, At::InProcess);
    assert_eq!(own.view.status, JobStatus::Exited { code: Some(0) });

    // A fetch goes the same way: to its own agent, else `no_agent`.
    let job = FetchJob {
        repo: "r".into(),
        branch: Some("main".into()),
        have: Vec::new(),
        refresh: true,
        max_commits: None,
        max_bytes: None,
    };
    let none = Agents::new(member.clone(), None).fetch(job.clone()).await;
    assert!(matches!(none, Err(AgentError::NoAgent(_))), "{none:?}");
    let fetched = Agents::new(member, Some(jobs_over(&r, false)))
        .fetch(job)
        .await
        .unwrap();
    let origin_main = Oid::parse(git(&r.origin, &["rev-parse", "main"]).trim()).unwrap();
    assert_eq!(fetched.tips.get(&main()), Some(&origin_main));
    assert!(fetched.bundle.is_some(), "the member held nothing");
}
