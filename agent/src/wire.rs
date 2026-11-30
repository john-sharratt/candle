//! The job API's bodies (§11.4).
//!
//! `POST /v1/jobs` takes a [`Submit`]:
//!
//! - **`run`** — `{ repo, branch, overlay, program, args, timeout_secs }`: run
//!   `program` on the checkout, on `branch` at the base the overlay names,
//!   with the overlay's changes laid down. `overlay` is the conversation's or
//!   operation's store [`Snapshot`](zend_vfs::Snapshot), its base included, each changed path's
//!   chain named by its digest ([`Overlay`]); an agent that lacks a chain
//!   answers `409` with the digests it lacks, and the job is sent again
//!   carrying them.
//! - **`push`** — `{ repo, bundle, specs }`: take the bundle's objects — what
//!   the member built that origin lacks — and push `specs` to origin in one
//!   atomic push, each under its lease. The member builds commits and merges
//!   in its own repository; only the write to origin needs the credentials an
//!   agent holds.
//! - **`fetch`** — `{ repo, branch, have }`: fetch origin, and answer with
//!   what it holds for `branch` — every branch when `branch` is absent — and a
//!   bundle of their objects the member's `have` does not reach. A member
//!   whose repository lives with an agent reads origin through it
//!   (`docs/replicated_substrate.md` §10.3).
//! - **`list`** — `{ repo }`: answer with what origin's refs point at now,
//!   tags included, fetching nothing — `ls-remote` for a repository whose
//!   remote lives with an agent (`docs/substrate_git.md` §9).
//!
//! Every answer is a [`JobView`]: where the job stands, and once it has
//! ended, what it came to.

use std::collections::BTreeMap;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use effector_bridge::proto::wiz::{SigningKey, SIGNING_KEY};
use effector_bridge::show::arrange::Planned;
use effector_bridge::show::player::Played;
use effector_bridge::show::stage::{stage, Placed};
use effector_bridge::show::transition::Transition;
use serde::{Deserialize, Serialize};
use zend_vfs::{
    BranchName, FetchBundle, JobStatus, Lease, Oid, PushAction, PushOutcome, PushResult, PushSpec,
    PushTarget, RefName, RemoteRefs, RunOutcome,
};

use crate::overlay::Overlay;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "job", rename_all = "snake_case", deny_unknown_fields)]
pub enum Submit {
    Run(RunJob),
    Push(PushJob),
    Fetch(FetchJob),
    List(ListJob),
}

impl Submit {
    pub fn repo(&self) -> &str {
        match self {
            Submit::Run(r) => &r.repo,
            Submit::Push(p) => &p.repo,
            Submit::Fetch(f) => &f.repo,
            Submit::List(l) => &l.repo,
        }
    }
}

/// What origin's refs point at now, fetching nothing: what a repository whose
/// remote lives with an agent reads for `ls-remote` (`docs/substrate_git.md`
/// §9).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListJob {
    pub repo: String,
}

/// A listing's answer: the branch origin's `HEAD` names, and every ref under
/// `refs/`, by name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Listed {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
    pub refs: BTreeMap<String, String>,
}

impl Listed {
    pub fn of(r: &RemoteRefs) -> Listed {
        Listed {
            head: r.head_branch.as_ref().map(|b| b.as_str().to_string()),
            refs: r
                .refs
                .iter()
                .map(|(n, o)| (n.as_str().to_string(), o.to_string()))
                .collect(),
        }
    }

    pub fn refs(&self) -> Result<RemoteRefs, BadWire> {
        let head_branch = self
            .head
            .as_deref()
            .map(|b| BranchName::parse(b).map_err(|e| BadWire(format!("`{b}`: {e}"))))
            .transpose()?;
        let refs = self
            .refs
            .iter()
            .map(|(n, o)| {
                let name = RefName::parse(n).map_err(|e| BadWire(format!("`{n}`: {e}")))?;
                Ok((name, oid(o)?))
            })
            .collect::<Result<_, BadWire>>()?;
        Ok(RemoteRefs { head_branch, refs })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FetchJob {
    pub repo: String,
    /// The branch asked for; `None`: every branch.
    pub branch: Option<String>,
    /// Commits the member holds: what the bundle leaves out.
    pub have: Vec<String>,
    /// Fetch origin before answering. A long history's first slice does; every
    /// later slice of the same run answers from what that fetch brought, so a
    /// first pull asks origin once, not once a slice — a round trip to GitHub
    /// was half of every slice's time.
    pub refresh: bool,
    /// At most this many commits the member lacks in one answer, oldest first;
    /// a longer history comes back [`partial`](Fetched::partial), in slices an
    /// answer can carry (`docs/substrate_git.md` §5.1). Unbounded when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_commits: Option<u32>,
    /// At most this many bytes of bundle in one answer: a slice that bundles
    /// larger is cut again, half its commits each time, until it fits — a
    /// member keeps each answer as one pack of a log whose records are
    /// bounded. Unbounded when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<u64>,
}

/// What origin holds for a fetch, and the objects the member lacks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fetched {
    /// Each branch's commit on origin.
    pub tips: BTreeMap<String, String>,
    /// A git bundle in base64; `None` when the member lacks nothing.
    pub bundle: Option<String>,
    /// A slice of the history, not all of it: take it and ask again
    /// ([`zend_vfs::FetchBundle::partial`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub partial: bool,
    /// For a partial answer, every commit its bundle is cut from: what the
    /// member names as held when it asks again
    /// ([`zend_vfs::FetchBundle::heads`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heads: Vec<String>,
}

impl Fetched {
    pub fn of(f: &FetchBundle) -> Fetched {
        Fetched {
            tips: f
                .tips
                .iter()
                .map(|(b, o)| (b.as_str().to_string(), o.to_string()))
                .collect(),
            bundle: f.bundle.as_deref().map(encode_bundle),
            partial: f.partial,
            heads: f.heads.iter().map(|o| o.to_string()).collect(),
        }
    }

    pub fn bundle(&self) -> Result<FetchBundle, BadWire> {
        let tips = self
            .tips
            .iter()
            .map(|(b, o)| {
                let branch = BranchName::parse(b).map_err(|e| BadWire(format!("`{b}`: {e}")))?;
                Ok((branch, oid(o)?))
            })
            .collect::<Result<_, BadWire>>()?;
        Ok(FetchBundle {
            tips,
            bundle: self.bundle.as_deref().map(decode_bundle).transpose()?,
            partial: self.partial,
            heads: self
                .heads
                .iter()
                .map(|o| oid(o))
                .collect::<Result<_, _>>()?,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunJob {
    pub repo: String,
    pub branch: String,
    pub overlay: Overlay,
    pub program: String,
    pub args: Vec<String>,
    pub timeout_secs: u64,
    /// A file the run builds, relative to the checkout —
    /// `target/release/motherd.exe` — copied to the agent's `stage_dir` once
    /// the run exits 0, for this machine's keep to try.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    /// The service this run is a deploy of: once it has staged its binary,
    /// the agent asks its machine's keep for the trial itself, under the
    /// deploy's id (`docs/build_agent.md` §7). A planned restart waits for a
    /// deploy's build, and sets any other run aside.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deploy: Option<String>,
}

/// What came of a deploy's handoff to keep.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tried {
    /// keep took the trial: it is on keep's board under the deploy's id.
    Asked,
    /// keep refused it, and why.
    Refused(String),
}

/// A queue parked on keep while its process restarts
/// (`docs/build_agent.md` §6): `POST /park` on keep's local port carries it,
/// and the agent's next process takes it back with `POST /unpark {node}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Park {
    /// The agent's node, as 16 hex digits.
    pub node: String,
    /// The runs waiting, in their order, each under its id.
    pub runs: Vec<ParkedRun>,
    /// The runs that ended, so a handle from before the restart is answered.
    pub ended: Vec<ParkedEnded>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParkedRun {
    pub id: String,
    pub run: RunJob,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParkedEnded {
    pub line: JobLine,
    pub view: JobView,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PushJob {
    pub repo: String,
    /// The objects origin lacks, as a git bundle in base64; `None` when it
    /// lacks none.
    pub bundle: Option<String>,
    pub specs: Vec<PushLine>,
}

/// One ref a push changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PushLine {
    /// The full ref on origin: `refs/heads/<b>` or `refs/tags/<t>`.
    pub target: String,
    /// The object it is set to; `None` deletes it.
    pub to: Option<String>,
    /// What origin must hold for the push to go ahead; `None`: nothing.
    pub expect: Option<String>,
}

/// A ref's push, as it came out.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pushed {
    pub target: String,
    pub outcome: PushOutcome,
}

/// Where a job stands, and what it came to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobView {
    pub id: String,
    pub repo: String,
    #[serde(flatten)]
    pub status: JobStatus,
    /// Lines and bytes written to its log so far.
    pub lines: u64,
    pub bytes: u64,
    /// A run's outcome, once it has ended.
    pub outcome: Option<RunOutcome>,
    /// A push's refs, once it has been made.
    pub pushed: Vec<Pushed>,
    /// A fetch's answer, on the answer to its submit only.
    pub fetched: Option<Fetched>,
    /// A listing's answer, on the answer to its submit only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub listed: Option<Listed>,
    /// A run that asked to stage what it built, once it has ended: the staged
    /// file's path on the agent's machine, or why nothing was staged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staged: Option<Staged>,
    /// A deploy's handoff to keep, once it has been made.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tried: Option<Tried>,
    /// Where it has got to (see [`Phase`]).
    #[serde(default)]
    pub phase: Phase,
    /// Its command line and its times, as [`JobLine`] has them: what a reader
    /// of one job needs to say what it is and how long it has run.
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub started_ms: u64,
    #[serde(default)]
    pub ended_ms: Option<u64>,
}

/// Where a job has got to, finer than its status: a run is accepted before
/// origin is fetched, so its first answer comes back at once and its fetch,
/// its wait for the checkout and its staging are each a phase a reader sees.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "at", rename_all = "snake_case")]
pub enum Phase {
    /// Fetching origin, so the base it runs on is held here.
    Fetching,
    /// Waiting for the build slot or its checkout, which the runs `behind`
    /// hold — or a restart holding the queue — as one build runs at a time.
    Waiting { behind: Vec<String> },
    /// Its command is running.
    Running,
    /// Its command exited 0 and what it built is being copied to the stage
    /// folder.
    Staging,
    /// Ended, one way or another: the status says which.
    #[default]
    Ended,
}

/// What a run's staging came to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Staged {
    /// The file is at this path, for keep to try.
    At(String),
    /// Nothing was staged, and why.
    Not(String),
}

/// What a job does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    Run,
    Push,
    Fetch,
}

/// One job as `GET /v1/jobs` lists it: what it runs, and where it stands —
/// without a run's outcome, which only the member that sent it reads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobLine {
    pub id: String,
    pub repo: String,
    pub kind: JobKind,
    /// The branch a run's store is on; `None` for a push or a fetch.
    pub branch: Option<String>,
    /// The commit that branch held once the run had fetched origin: what it is
    /// a run of. Absent for a push or a fetch, for a run that has not fetched
    /// yet, and from an agent that records none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
    /// Its command line: a run's program and arguments, or the git command a
    /// push or a fetch makes.
    pub command: Vec<String>,
    #[serde(flatten)]
    pub status: JobStatus,
    /// Lines and bytes written to its log so far.
    pub lines: u64,
    pub bytes: u64,
    /// When it started and ended, in Unix milliseconds.
    pub started_ms: u64,
    /// When a run took the build slot: what its build took is counted from
    /// here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_ms: Option<u64>,
    pub ended_ms: Option<u64>,
    /// The files a run changed, once it has ended.
    pub changed: usize,
    /// Where it has got to.
    #[serde(default)]
    pub phase: Phase,
}

/// `GET /v1/jobs`: whether the agent takes jobs, its slots, and the jobs it
/// keeps, newest first.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentJobs {
    pub enabled: bool,
    pub slots: u32,
    pub running: u32,
    pub jobs: Vec<JobLine>,
}

/// `GET /v1/jobs/:id/tail?from=<byte>`: a job's log from byte `from`, up to
/// [`TAIL_MAX`](crate::jobs::TAIL_MAX) of it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogChunk {
    pub from: u64,
    /// The bytes read, in base64: a command's output need not be UTF-8, and a
    /// chunk can end inside a character.
    pub data: String,
    /// The log's length when it was read.
    pub size: u64,
    /// The job had ended before the log was read, so `size` is all of it.
    pub ended: bool,
}

impl LogChunk {
    pub fn of(from: u64, bytes: &[u8], size: u64, ended: bool) -> LogChunk {
        LogChunk {
            from,
            data: STANDARD.encode(bytes),
            size,
            ended,
        }
    }

    pub fn bytes(&self) -> Result<Vec<u8>, BadWire> {
        STANDARD
            .decode(&self.data)
            .map_err(|e| BadWire(format!("the log chunk is not base64: {e}")))
    }
}

/// `PUT /v1/agent`: switch the agent on or off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Switching {
    pub enabled: bool,
}

/// `POST /v1/bridge`: a member's device-bridge job (`docs/zen_moon_mind.md`
/// §15). The agent runs `effector_bridge` for it — the device I/O happening on a
/// machine inside the house — the way it runs the git jobs.
///
/// - **`work`** — do `action` (`status`, `play`, `volume`, …) on the device of
///   `profile` named `name` at `address`, with `args`.
/// - **`wake`** — wake the sleeping machine `name` by its hardware address.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "do", rename_all = "snake_case", deny_unknown_fields)]
pub enum BridgeCall {
    Work {
        profile: String,
        name: String,
        address: String,
        action: String,
        #[serde(default)]
        args: serde_json::Map<String, serde_json::Value>,
    },
    Wake {
        name: String,
        mac: String,
    },
    /// Pair with a device of `profile` at `address` to earn its credentials
    /// (`docs/zen_moon_mind.md` §15). webOS pairs in one call (accept the prompt
    /// on the TV). An Android TV is two: the first shows a code on the TV and
    /// the agent holds the session open; the second carries that `code`. The
    /// credentials come back in [`Bridged::creds`], for the world to keep.
    Pair {
        profile: String,
        address: String,
        #[serde(default)]
        code: Option<String>,
    },
    /// List the checks of the machine the agent runs on
    /// (`docs/zen_everywhere.md` §5, [`crate::checks`]): each comes back in
    /// [`Bridged::checks`] with what it reports and what its arguments may be.
    Checks,
    /// Run the machine's check `name` with `args`: a named, read-only look at
    /// the machine, whose report — leading with what changed since it last ran
    /// — is [`Bridged::line`].
    Check {
        name: String,
        #[serde(default)]
        args: std::collections::BTreeMap<String, String>,
    },
    /// What this agent's build can work ([`effector_bridge::abilities`]),
    /// answered in [`Bridged::abilities`]. A member sends a device call only to
    /// an agent declaring the ability it needs ([`BridgeCall::needs`]); an
    /// agent built before this call refuses it, and so declares nothing.
    Abilities,
    /// Take `asks` onto the house's light show (`docs/house_lights.md`
    /// §6.9) on its WiZ bulbs `lights` — each placed in the room, at its
    /// address — signing with the home's key in `args`; everything scheduled
    /// at or after `clear_from` is let go first. Each ask is a score in the
    /// show's dialect, when it begins, whether it repeats and its transition.
    /// Answered as soon as the asks are taken; every light is put back as it
    /// was when the show ends.
    Show {
        lights: Vec<Placed>,
        asks: Vec<Planned>,
        #[serde(default)]
        clear_from: Option<f64>,
        #[serde(default)]
        args: serde_json::Map<String, serde_json::Value>,
    },
    /// End the light show this agent plays, handing the room back by
    /// `transition`.
    ShowStop {
        transition: Transition,
    },
    /// What the light show this agent plays is playing, and what waits.
    ShowStatus,
}

impl BridgeCall {
    /// The ability an agent must declare to be sent this call; `None` for a
    /// call that is no device's — a machine's own checks, which go to the
    /// agent on that machine, and the asking itself.
    pub fn needs(&self) -> Option<String> {
        let ability = match self {
            BridgeCall::Work { profile, .. } | BridgeCall::Pair { profile, .. } => {
                effector_bridge::needed_for(profile)?
            }
            BridgeCall::Wake { .. } => effector_bridge::abilities::WAKE,
            BridgeCall::Show { .. } | BridgeCall::ShowStop { .. } | BridgeCall::ShowStatus => {
                effector_bridge::abilities::WIZ_SHOW
            }
            BridgeCall::Checks | BridgeCall::Check { .. } | BridgeCall::Abilities => return None,
        };
        Some(ability.to_string())
    }
}

/// What a [`BridgeCall`] came to: whether the device did it, and the line the
/// caller reads — the bridge's own words, refusal included (a device that will
/// not answer is `ok: false`, not a failed job).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bridged {
    pub ok: bool,
    pub line: String,
    /// Credentials a [`BridgeCall::Pair`] earned, for the world to store on the
    /// device — empty for an ordinary `work`/`wake`.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub creds: std::collections::BTreeMap<String, String>,
    /// The machine's checks, for a [`BridgeCall::Checks`] — empty for every
    /// other call.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<crate::checks::CheckLine>,
    /// What the agent's build can work, for a [`BridgeCall::Abilities`] —
    /// empty for every other call.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub abilities: Vec<String>,
}

impl Bridged {
    /// A call that was done, with the line its caller reads.
    pub fn did(line: impl Into<String>) -> Bridged {
        Bridged {
            ok: true,
            line: line.into(),
            creds: Default::default(),
            checks: Vec::new(),
            abilities: Vec::new(),
        }
    }

    /// A call that was refused, with why.
    pub fn refused(line: impl Into<String>) -> Bridged {
        Bridged {
            ok: false,
            line: line.into(),
            creds: Default::default(),
            checks: Vec::new(),
            abilities: Vec::new(),
        }
    }
}

/// Run `call` on this machine: the device bridges through
/// [`effector_bridge`], a machine's checks through [`crate::checks`] from the
/// agent's own folder `agent_dir`. Pairing holds a session between its two
/// calls and is the routes' own ([`crate::routes::pair`]).
pub async fn bridge_here(call: &BridgeCall, agent_dir: &std::path::Path) -> Bridged {
    let nets = effector_bridge::nets();
    let worked = match call {
        BridgeCall::Pair {
            profile,
            address,
            code,
        } => return crate::routes::pair(profile, address, code.clone(), &nets).await,
        BridgeCall::Checks => {
            let checks = crate::checks::listed(agent_dir);
            return Bridged {
                checks,
                ..Bridged::did("This machine's checks.")
            };
        }
        BridgeCall::Check { name, args } => {
            return match crate::checks::run(agent_dir, name, args).await {
                Ok(report) => Bridged::did(report),
                Err(why) => Bridged::refused(why),
            }
        }
        BridgeCall::Abilities => {
            return Bridged {
                abilities: effector_bridge::abilities(),
                ..Bridged::did("What this agent can work.")
            };
        }
        BridgeCall::ShowStop { transition } => {
            return match stage().stop(*transition) {
                Ok(line) => Bridged::did(line),
                Err(why) => Bridged::refused(why),
            };
        }
        BridgeCall::ShowStatus => return Bridged::did(stage().status()),
        BridgeCall::Show {
            lights,
            asks,
            clear_from,
            args,
        } => {
            let key = match args.get(SIGNING_KEY).and_then(|k| k.as_str()) {
                Some(k) => match SigningKey::parse(k) {
                    Ok(k) => Some(k),
                    Err(e) => return Bridged::refused(format!("the home's key: {e}")),
                },
                None => None,
            };
            let ended = |came: Result<Played, String>| match came {
                Ok(p) => tracing::info!(
                    frames = p.frames,
                    sent = p.sent,
                    restored = p.restored,
                    "a light show ended and the room was put back"
                ),
                Err(e) => tracing::warn!("a light show stopped: {e}"),
            };
            return match stage().ask(lights, key, &nets, asks, *clear_from, ended) {
                Ok(line) => Bridged::did(line),
                Err(why) => Bridged::refused(why),
            };
        }
        BridgeCall::Work {
            profile,
            name,
            address,
            action,
            args,
        } => effector_bridge::work(profile, name, address, action, args, &nets).await,
        BridgeCall::Wake { name, mac } => effector_bridge::wake(name, mac, &nets),
    };
    match worked {
        Ok(line) => Bridged::did(line),
        Err(e) => Bridged::refused(e.to_string()),
    }
}

/// Why a [`PushLine`], [`Pushed`] or [`Fetched`] does not read as one.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct BadWire(pub String);

fn target_of(name: &str) -> Result<PushTarget, BadWire> {
    RefName::parse(name)
        .ok()
        .and_then(|r| PushTarget::from_ref(&r))
        .ok_or_else(|| BadWire(format!("`{name}` is not a branch or a tag")))
}

fn oid(text: &str) -> Result<Oid, BadWire> {
    Oid::parse(text).map_err(|e| BadWire(format!("`{text}`: {e}")))
}

impl PushLine {
    pub fn of(spec: &PushSpec) -> PushLine {
        PushLine {
            target: spec.target.to_ref().to_string(),
            to: match &spec.action {
                PushAction::Update(o) => Some(o.to_string()),
                PushAction::Delete => None,
            },
            expect: match &spec.lease {
                Lease::Expect(o) => Some(o.to_string()),
                Lease::Absent => None,
            },
        }
    }

    pub fn spec(&self) -> Result<PushSpec, BadWire> {
        Ok(PushSpec {
            target: target_of(&self.target)?,
            action: match &self.to {
                Some(o) => PushAction::Update(oid(o)?),
                None => PushAction::Delete,
            },
            lease: match &self.expect {
                Some(o) => Lease::Expect(oid(o)?),
                None => Lease::Absent,
            },
        })
    }
}

impl Pushed {
    pub fn of(result: &PushResult) -> Pushed {
        Pushed {
            target: result.target.to_ref().to_string(),
            outcome: result.outcome.clone(),
        }
    }

    pub fn result(&self) -> Result<PushResult, BadWire> {
        Ok(PushResult {
            target: target_of(&self.target)?,
            outcome: self.outcome.clone(),
        })
    }
}

/// A bundle's bytes as the wire carries them.
pub fn encode_bundle(bytes: &[u8]) -> String {
    STANDARD.encode(bytes)
}

pub fn decode_bundle(text: &str) -> Result<Vec<u8>, BadWire> {
    STANDARD
        .decode(text)
        .map_err(|e| BadWire(format!("the bundle is not base64: {e}")))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;
    use zend_vfs::{BranchName, Rejection};

    use super::*;

    const A: &str = "1111111111111111111111111111111111111111";
    const B: &str = "2222222222222222222222222222222222222222";

    /// A run carries its overlay; a push its bundle and leases — exactly
    /// these bytes.
    #[test]
    fn a_submit_is_its_json() {
        let run = Submit::Run(RunJob {
            repo: "candle".into(),
            branch: "zen/x".into(),
            overlay: Overlay::default(),
            program: "cargo".into(),
            args: vec!["test".into()],
            timeout_secs: 600,
            stage: None,
            deploy: None,
        });
        assert_eq!(
            serde_json::to_value(&run).unwrap(),
            json!({
                "job": "run", "repo": "candle", "branch": "zen/x",
                "overlay": {},
                "program": "cargo", "args": ["test"], "timeout_secs": 600
            })
        );
        let staging = Submit::Run(RunJob {
            repo: "candle".into(),
            branch: "main".into(),
            overlay: Overlay::default(),
            program: "cargo".into(),
            args: vec!["build".into()],
            timeout_secs: 600,
            stage: Some("target/release/motherd.exe".into()),
            deploy: Some("motherd".into()),
        });
        let wire = serde_json::to_value(&staging).unwrap();
        assert_eq!(wire["stage"], "target/release/motherd.exe");
        assert_eq!(wire["deploy"], "motherd");
        assert_eq!(serde_json::from_value::<Submit>(wire).unwrap(), staging);
        let push = Submit::Push(PushJob {
            repo: "candle".into(),
            bundle: Some(encode_bundle(b"PACK")),
            specs: vec![PushLine::of(&PushSpec::branch(
                Oid::parse(B).unwrap(),
                BranchName::parse("main").unwrap(),
                Lease::Expect(Oid::parse(A).unwrap()),
            ))],
        });
        let wire = serde_json::to_value(&push).unwrap();
        assert_eq!(
            wire,
            json!({
                "job": "push", "repo": "candle", "bundle": "UEFDSw==",
                "specs": [{ "target": "refs/heads/main", "to": B, "expect": A }]
            })
        );
        assert_eq!(serde_json::from_value::<Submit>(wire).unwrap(), push);
    }

    /// A line names its spec back, deletes and absent leases included, and a
    /// ref that is neither a branch nor a tag is refused.
    #[test]
    fn push_lines_round_trip_and_bad_refs_are_refused() {
        let main = BranchName::parse("main").unwrap();
        for spec in [
            PushSpec::branch(Oid::parse(A).unwrap(), main.clone(), Lease::Absent),
            PushSpec::delete_branch(main, Oid::parse(B).unwrap()),
        ] {
            assert_eq!(PushLine::of(&spec).spec().unwrap(), spec);
        }
        let bad = PushLine {
            target: "refs/notes/x".into(),
            to: None,
            expect: Some(A.into()),
        };
        assert!(bad.spec().is_err());
        let rejected = Pushed {
            target: "refs/heads/main".into(),
            outcome: PushOutcome::Rejected(Rejection::Stale),
        };
        assert_eq!(Pushed::of(&rejected.result().unwrap()), rejected);
    }

    /// A view's status is flattened beside its counts.
    #[test]
    fn a_view_flattens_its_status() {
        let view = JobView {
            id: "AAAAAAAAAAA".into(),
            repo: "candle".into(),
            status: JobStatus::Exited { code: Some(0) },
            lines: 3,
            bytes: 40,
            outcome: None,
            pushed: Vec::new(),
            fetched: None,
            listed: None,
            staged: None,
            tried: None,
            phase: Phase::Ended,
            command: vec!["cargo".into(), "check".into()],
            started_ms: 5,
            ended_ms: Some(9),
        };
        let wire = serde_json::to_value(&view).unwrap();
        assert_eq!(
            wire,
            json!({
                "id": "AAAAAAAAAAA", "repo": "candle", "status": "exited", "code": 0,
                "lines": 3, "bytes": 40, "outcome": null, "pushed": [], "fetched": null,
                "phase": {"at": "ended"}, "command": ["cargo", "check"],
                "started_ms": 5, "ended_ms": 9
            })
        );
        assert_eq!(serde_json::from_value::<JobView>(wire).unwrap(), view);
        let staged = JobView {
            staged: Some(Staged::At("D:/keep/stage/motherd.exe".into())),
            ..view
        };
        let wire = serde_json::to_value(&staged).unwrap();
        assert_eq!(wire["staged"], json!({"at": "D:/keep/stage/motherd.exe"}));
        assert_eq!(serde_json::from_value::<JobView>(wire).unwrap(), staged);
        // A deploy says what came of its handoff to keep.
        let refused = JobView {
            tried: Some(Tried::Refused("a trial of x is already running".into())),
            ..staged.clone()
        };
        let wire = serde_json::to_value(&refused).unwrap();
        assert_eq!(
            wire["tried"],
            json!({"refused": "a trial of x is already running"})
        );
        assert_eq!(serde_json::from_value::<JobView>(wire).unwrap(), refused);
        let asked = JobView {
            tried: Some(Tried::Asked),
            ..staged
        };
        assert_eq!(
            serde_json::to_value(&asked).unwrap()["tried"],
            json!("asked")
        );
    }

    /// A fetch asks for a branch past what the member holds; its answer
    /// names each branch's commit and carries the bundle — exactly these
    /// bytes — and reads back as the bundle the member takes.
    #[test]
    fn a_fetch_and_its_answer_are_their_json() {
        let fetch = Submit::Fetch(FetchJob {
            repo: "mind".into(),
            branch: Some("main".into()),
            have: vec![A.into()],
            refresh: true,
            max_commits: None,
            max_bytes: None,
        });
        assert_eq!(
            serde_json::to_value(&fetch).unwrap(),
            json!({ "job": "fetch", "repo": "mind", "branch": "main", "have": [A], "refresh": true })
        );
        let answer = Fetched {
            tips: BTreeMap::from([("main".to_string(), B.to_string())]),
            bundle: Some(encode_bundle(b"PACK")),
            partial: false,
            heads: Vec::new(),
        };
        assert_eq!(
            serde_json::to_value(&answer).unwrap(),
            json!({ "tips": { "main": B }, "bundle": "UEFDSw==" })
        );
        // A slice names every head its bundle is cut from.
        let slice = Fetched {
            partial: true,
            heads: vec![A.to_string(), B.to_string()],
            ..answer.clone()
        };
        assert_eq!(
            serde_json::to_value(&slice).unwrap(),
            json!({ "tips": { "main": B }, "bundle": "UEFDSw==", "partial": true, "heads": [A, B] })
        );
        let taken_slice = slice.bundle().unwrap();
        assert_eq!(
            taken_slice.heads,
            vec![Oid::parse(A).unwrap(), Oid::parse(B).unwrap()]
        );
        assert_eq!(Fetched::of(&taken_slice), slice);
        let taken = answer.bundle().unwrap();
        assert_eq!(
            taken.tips,
            BTreeMap::from([(BranchName::parse("main").unwrap(), Oid::parse(B).unwrap())])
        );
        assert_eq!(taken.bundle.as_deref(), Some(&b"PACK"[..]));
        assert_eq!(Fetched::of(&taken), answer);
        let bad = Fetched {
            tips: BTreeMap::from([("main".to_string(), "zz".to_string())]),
            bundle: None,
            partial: false,
            heads: Vec::new(),
        };
        assert!(bad.bundle().is_err());
    }

    /// **A listed job is its JSON**: its kind, its command line and its times
    /// beside the flattened status.
    #[test]
    fn a_listed_job_is_its_json() {
        let jobs = AgentJobs {
            enabled: false,
            slots: 4,
            running: 1,
            jobs: vec![JobLine {
                id: "AAAAAAAAAAA".into(),
                repo: "candle".into(),
                kind: JobKind::Run,
                branch: Some("zen/x".into()),
                base: None,
                command: vec!["cargo".into(), "test".into()],
                status: JobStatus::Running,
                lines: 2,
                bytes: 17,
                started_ms: 1_700_000_000_000,
                slot_ms: None,
                ended_ms: None,
                changed: 0,
                phase: Phase::Waiting {
                    behind: vec!["BBBBBBBBBBB".into()],
                },
            }],
        };
        let wire = serde_json::to_value(&jobs).unwrap();
        assert_eq!(
            wire,
            json!({
                "enabled": false, "slots": 4, "running": 1,
                "jobs": [{
                    "id": "AAAAAAAAAAA", "repo": "candle", "kind": "run", "branch": "zen/x",
                    "command": ["cargo", "test"], "status": "running",
                    "lines": 2, "bytes": 17, "started_ms": 1_700_000_000_000u64,
                    "ended_ms": null, "changed": 0,
                    "phase": {"at": "waiting", "behind": ["BBBBBBBBBBB"]}
                }]
            })
        );
        assert_eq!(serde_json::from_value::<AgentJobs>(wire).unwrap(), jobs);
        // A run that has fetched origin names the commit it is of.
        let of = JobLine {
            base: Some(A.into()),
            ..jobs.jobs[0].clone()
        };
        let wire = serde_json::to_value(&of).unwrap();
        assert_eq!(wire["base"], json!(A));
        assert_eq!(serde_json::from_value::<JobLine>(wire).unwrap(), of);
    }

    /// **A view from an agent that names no phase reads as ended**, so a
    /// member reading an agent one build behind it still decodes its jobs.
    #[test]
    fn a_view_with_no_phase_reads_as_ended() {
        let wire = json!({
            "id": "AAAAAAAAAAA", "repo": "candle", "status": "running",
            "lines": 0, "bytes": 0, "outcome": null, "pushed": [], "fetched": null
        });
        let view: JobView = serde_json::from_value(wire).unwrap();
        assert_eq!(view.phase, Phase::Ended);
    }

    /// A log chunk carries its bytes in base64 — exactly these — and reads
    /// them back, a split character and all.
    #[test]
    fn a_log_chunk_carries_its_bytes() {
        let bytes = [b'o', b'k', b'\n', 0xE2, 0x80];
        let chunk = LogChunk::of(9, &bytes, 14, false);
        assert_eq!(
            serde_json::to_value(&chunk).unwrap(),
            json!({ "from": 9, "data": "b2sK4oA=", "size": 14, "ended": false })
        );
        assert_eq!(chunk.bytes().unwrap(), bytes);
    }

    /// **The question of what an agent can work is these bytes, and its
    /// answer lists them** — while every other answer carries no list.
    #[test]
    fn the_abilities_call_and_answer_are_their_json() {
        assert_eq!(
            serde_json::to_string(&BridgeCall::Abilities).unwrap(),
            r#"{"do":"abilities"}"#
        );
        let answer = Bridged {
            abilities: vec!["wiz-signed".into(), "wake".into()],
            ..Bridged::did("What this agent can work.")
        };
        assert_eq!(
            serde_json::to_value(&answer).unwrap(),
            json!({ "ok": true, "line": "What this agent can work.",
                    "abilities": ["wiz-signed", "wake"] })
        );
        assert_eq!(
            serde_json::to_value(Bridged::did("done")).unwrap(),
            json!({ "ok": true, "line": "done" })
        );
    }

    /// **A show is its score, its lights each placed and at its address, and
    /// the home's key** — exactly these bytes.
    #[test]
    fn a_show_is_its_json() {
        let json = r#"{"do":"show","lights":[{"name":"wiz_d422c8","angle":38.5,"depth":0.25,"run":"lounge","address":"192.168.1.54"}],"asks":[{"name":"drop","score":"1 bar: hit","when":"at","ms":1000.0,"repeat":true,"transition":{"kind":"fade","beats":2.0}}],"clear_from":1000.0,"args":{"signing_key":"00"}}"#;
        let call: BridgeCall = serde_json::from_str(json).unwrap();
        let BridgeCall::Show { lights, asks, .. } = &call else {
            panic!("a show")
        };
        assert_eq!(lights[0].address, "192.168.1.54");
        assert_eq!(lights[0].light.run, "lounge");
        assert_eq!(asks[0].transition, Transition::Fade(2.0));
        assert_eq!(serde_json::to_string(&call).unwrap(), json);
        let stop = r#"{"do":"show_stop","transition":{"kind":"cut"}}"#;
        let call: BridgeCall = serde_json::from_str(stop).unwrap();
        assert_eq!(
            call,
            BridgeCall::ShowStop {
                transition: Transition::Cut
            }
        );
        assert_eq!(
            serde_json::to_string(&BridgeCall::ShowStatus).unwrap(),
            r#"{"do":"show_status"}"#
        );
    }

    /// **A device call needs the ability of its device's kind** — a WiZ bulb
    /// an agent that signs — and a machine's own checks, or the question
    /// itself, need none.
    #[test]
    fn a_device_call_needs_its_kinds_ability() {
        let work = |profile: &str| BridgeCall::Work {
            profile: profile.into(),
            name: "spot 1".into(),
            address: "192.168.1.54".into(),
            action: "on".into(),
            args: serde_json::Map::new(),
        };
        assert_eq!(work("wiz").needs().as_deref(), Some("wiz-signed"));
        assert_eq!(work("sonos").needs().as_deref(), Some("sonos"));
        assert_eq!(work("toaster").needs(), None);
        let wake = BridgeCall::Wake {
            name: "pc".into(),
            mac: "01:02:03:04:05:06".into(),
        };
        assert_eq!(wake.needs().as_deref(), Some("wake"));
        let pair = BridgeCall::Pair {
            profile: "androidtv".into(),
            address: "192.168.0.214".into(),
            code: None,
        };
        assert_eq!(pair.needs().as_deref(), Some("androidtv"));
        assert_eq!(BridgeCall::Checks.needs(), None);
        assert_eq!(BridgeCall::Abilities.needs(), None);
        let show = BridgeCall::Show {
            lights: Vec::new(),
            asks: Vec::new(),
            clear_from: None,
            args: serde_json::Map::new(),
        };
        assert_eq!(show.needs().as_deref(), Some("wiz-show"));
        assert_eq!(BridgeCall::ShowStatus.needs().as_deref(), Some("wiz-show"));
        let check = BridgeCall::Check {
            name: "disk".into(),
            args: BTreeMap::new(),
        };
        assert_eq!(check.needs(), None);
    }
}
