//! keep's routes on its cluster socket (`docs/claude_zend_gateway.md` §8.4), so
//! an Admin's operations tools reach every machine's keep through the gateway:
//!
//! | Route | |
//! |---|---|
//! | `GET /v1/keep/state` | each service: its stable file and build, whether it runs, its trials |
//! | `POST /v1/keep/trial {service, artifact, deploy?}` | a trial, run as a job: accepted at once, its end read from the state |
//! | `POST /v1/keep/trial/cancel {service}` | stop the running trial: it is rolled back, and its end says it was cancelled |
//! | `POST /v1/keep/trial/log {service, ask}` | a [`LogAsk`] of the service's trial log — its stderr since its last trial — answered here |
//! | `POST /v1/keep/service/:name/:action` | `restart`, `stop` or `start` |
//! | `POST /v1/keep/set`, `PUT /v1/keep/set/…` | the files that go in with a service's binary, brought here (`set`) |
//!
//! Only a cluster member's request is served — one the gateway stamped with
//! the member it came from; who may send one is the member's to check. A trial
//! is refused for an artifact not built exactly from a commit on `origin/main`:
//! a local build never becomes a candidate, yet serves real traffic while it
//! runs, and what it writes replicates and is permanent. `/accept` and `/exit`
//! are not here: an install with no trial, and keep restarting itself, are done
//! on the machine.

use std::convert::Infallible;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

use cluster::dispatch::{Dispatch, Route as Declared, RouteTable};
use cluster::log_read::{self, LogAsk, LogRead};
use cluster::member::FROM_MEMBER;
use cluster::upgrade::artifacts::{Probe, RunProbe};
use cluster::version::this_build;
use http_body_util::{BodyExt, Full};
use hyper::body::{Bytes, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncWrite};

use crate::board::BOARD;
use crate::local_only::posted_path;
use crate::procs::find;
use crate::set::digest::READ_FOR;
use crate::set::piece::{ask_of, receive};
use crate::set::receive::declare;
use crate::set::waiting::{self, Waiting};
use crate::set::{Declared as DeclaredSet, Refusal, Told, PIECE, SET};
use crate::{begin, companions_for, service_request, switch, target, Action, Answer, Hand, Slot};

pub const STATE: &str = "/v1/keep/state";
pub const TRIAL: &str = "/v1/keep/trial";
pub const TRIAL_CANCEL: &str = "/v1/keep/trial/cancel";
pub const TRIAL_LOG: &str = "/v1/keep/trial/log";
const SERVICE: &str = "/v1/keep/service/";

/// The routes keep declares, so the gateway knows what its socket takes.
pub fn table() -> RouteTable {
    RouteTable::new(vec![
        Declared::new(&["GET"], STATE, Dispatch::Any),
        Declared::new(&["POST"], TRIAL, Dispatch::Any),
        Declared::new(&["POST"], TRIAL_CANCEL, Dispatch::Any),
        Declared::new(&["POST"], TRIAL_LOG, Dispatch::Any),
        Declared::new(&["POST"], "/v1/keep/service/:name/:action", Dispatch::Any),
        Declared::new(&["POST"], SET, Dispatch::Any),
        Declared::new(&["PUT"], PIECE, Dispatch::Any),
    ])
    .expect("keep's routes are distinct")
}

/// Serve `conn`, a stream a gateway opened, until it ends.
pub fn serve<C>(conn: C, slots: Arc<Vec<Slot>>)
where
    C: AsyncRead + AsyncWrite + Send + Unpin + 'static,
{
    tokio::spawn(async move {
        let svc = service_fn(move |req: Request<Incoming>| {
            let slots = Arc::clone(&slots);
            async move { Ok::<_, Infallible>(answer(req, slots).await) }
        });
        let _ = http1::Builder::new()
            .serve_connection(TokioIo::new(conn), svc)
            .await;
    });
}

fn reply(status: StatusCode, body: Value) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body.to_string())))
        .expect("a response builds")
}

/// The HTTP status of a supervisor's `answer`.
fn status_of(answer: &Answer) -> StatusCode {
    StatusCode::from_u16(answer.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
}

fn refuse(status: StatusCode, detail: impl Into<String>) -> Response<Full<Bytes>> {
    reply(status, json!({"error": "refused", "detail": detail.into()}))
}

async fn answer(req: Request<Incoming>, slots: Arc<Vec<Slot>>) -> Response<Full<Bytes>> {
    let Some(from) = req.headers().get(FROM_MEMBER) else {
        return refuse(StatusCode::FORBIDDEN, "keep is a cluster member's to reach");
    };
    let from = String::from_utf8_lossy(from.as_bytes()).into_owned();
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    // Its body is a file's bytes, written as they come and never gathered.
    if method == Method::PUT && path.starts_with(SET) {
        return piece(req, &path, &slots).await;
    }
    let body = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(e) => {
            return refuse(
                StatusCode::BAD_REQUEST,
                format!("the body did not arrive: {e}"),
            )
        }
    };
    let run = move || match (&method, path.as_str()) {
        (&Method::POST, SET) => set(&body, &slots, &from),
        _ => route(&method, &path, &body, &slots),
    };
    match tokio::task::spawn_blocking(run).await {
        Ok(r) => r,
        Err(e) => refuse(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("the request stopped: {e}"),
        ),
    }
}

fn refused_set(refusal: Refusal) -> Response<Full<Bytes>> {
    let status = StatusCode::from_u16(refusal.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    refuse(status, refusal.why)
}

/// The slot a set is for, if its service takes one.
fn set_slot<'a>(slots: &'a [Slot], service: &str) -> Result<&'a Slot, Refusal> {
    slot_of(slots, service)
        .filter(|slot| slot.companions.is_some())
        .ok_or_else(|| Refusal::new(404, format!("no service `{service}` takes a set here")))
}

/// Take the bytes of a set's file.
async fn piece(req: Request<Incoming>, path: &str, slots: &[Slot]) -> Response<Full<Bytes>> {
    let ask = ask_of(path).and_then(|ask| {
        let cfg = set_slot(slots, &ask.service)?.companions.clone();
        Ok((cfg, ask))
    });
    let held = match ask {
        Ok((Some(cfg), ask)) => receive(cfg, ask, req).await,
        Ok((None, ask)) => Err(Refusal::new(404, format!("`{}` takes no set", ask.service))),
        Err(refusal) => Err(refusal),
    };
    match held {
        Ok(held) => reply(StatusCode::OK, json!({"held": held})),
        Err(refusal) => refused_set(refusal),
    }
}

/// Answer a declared set, sent by member `from`.
fn set(body: &[u8], slots: &[Slot], from: &str) -> Response<Full<Bytes>> {
    let declared: DeclaredSet = match serde_json::from_slice(body) {
        Ok(declared) => declared,
        Err(e) => {
            return refuse(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("a set is {{service, commit, files}}: {e}"),
            )
        }
    };
    let told = set_slot(slots, &declared.service).and_then(|slot| {
        let Some(cfg) = &slot.companions else {
            return Err(Refusal::new(404, format!("{} takes no set", slot.name)));
        };
        let told = declare(cfg, &declared, Instant::now() + READ_FOR)?;
        let Told::Whole { .. } = told else {
            return Ok(told);
        };
        eprintln!(
            "keep: {}: the set of {} is whole, sent by member {from}",
            slot.name, declared.commit
        );
        let waited = waiting::read(&slot.waiting)
            .filter(|w| declared.commit.starts_with(&w.commit))
            .map(|w| w.deploy.unwrap_or_else(|| "a trial".into()));
        Ok(Told::Whole { waited })
    });
    match told {
        Ok(told) => reply(StatusCode::OK, json!(told)),
        Err(refusal) => refused_set(refusal),
    }
}

/// What a request asks of keep, answered on a thread that may block.
fn route(method: &Method, path: &str, body: &[u8], slots: &[Slot]) -> Response<Full<Bytes>> {
    match (method, path) {
        (&Method::GET, STATE) => reply(StatusCode::OK, state(slots, &RunProbe)),
        (&Method::POST, TRIAL) => trial(body, slots, &RunProbe),
        (&Method::POST, TRIAL_CANCEL) => cancel(body, slots),
        (&Method::POST, TRIAL_LOG) => trial_log(body, slots),
        (&Method::POST, p) if p.starts_with(SERVICE) => {
            let rest = &p[SERVICE.len()..];
            let Some((name, action)) = rest.split_once('/') else {
                return refuse(
                    StatusCode::NOT_FOUND,
                    "POST /v1/keep/service/<name>/<action>",
                );
            };
            let action = match action {
                "restart" => Action::Restart,
                "stop" => Action::Stop,
                "start" => Action::Start,
                other => {
                    return refuse(
                        StatusCode::NOT_FOUND,
                        format!("`{other}` is not restart, stop or start"),
                    )
                }
            };
            match service_within(action, name, slots, SERVICE_ANSWER) {
                Some(done) => reply(
                    status_of(&done),
                    json!({"service": name, "answer": done.body.trim()}),
                ),
                None => reply(
                    StatusCode::ACCEPTED,
                    json!({
                        "service": name,
                        "answer": "accepted: it waits for the deploy build running there to \
                                   hand off, then goes ahead; read the state for how it ended",
                        "read": STATE,
                    }),
                ),
            }
        }
        _ => refuse(
            StatusCode::NOT_FOUND,
            format!("keep has no {method} {path}"),
        ),
    }
}

/// The longest a cluster request to restart, stop or start a service is held
/// for its answer: a stop waits for the builds the service runs
/// (`docs/build_agent.md` §4), which can take longer than a gateway holds a
/// request, so past this the request is answered accepted and goes on.
const SERVICE_ANSWER: Duration = Duration::from_secs(25);

/// `action` on `name`, on a thread of its own: its answer if it came within
/// `within`, `None` while it still runs.
fn service_within(action: Action, name: &str, slots: &[Slot], within: Duration) -> Option<Answer> {
    let (tx, rx) = mpsc::channel();
    let (name, slots) = (name.to_string(), slots.to_vec());
    thread::spawn(move || {
        let _ = tx.send(service_request(action, &name, &slots, false));
    });
    rx.recv_timeout(within).ok()
}

/// Every service as it stands.
pub fn state(slots: &[Slot], probe: &dyn Probe) -> Value {
    let services: Vec<Value> = slots
        .iter()
        .map(|s| {
            let build = probe.build_info(&s.stable).map(
                |b| json!({"count": b.count, "hash": b.hash, "local": b.local, "kind": b.kind}),
            );
            json!({
                "name": s.name,
                "stable": s.stable.display().to_string(),
                "running": find(&s.file).map(|f| f.pid),
                "build": build,
                "trials": BOARD.trials(&s.name),
                "waiting": waiting::read(&s.waiting),
            })
        })
        .collect();
    json!({"keep": keep_build(), "services": services})
}

/// This keep's own build. A member reads it before a deploy: a keep that names
/// no build of its own records no deploy on its trials, so the deploy could not
/// find the trial it asked for.
fn keep_build() -> Value {
    let b = this_build();
    json!({"count": b.count, "hash": b.hash, "local": b.local})
}

#[derive(Deserialize)]
struct TrialAsk {
    service: String,
    artifact: PathBuf,
    /// The deploy asking for it, kept on the board with the trial.
    #[serde(default)]
    deploy: Option<String>,
}

#[derive(Deserialize)]
struct CancelAsk {
    service: String,
}

#[derive(Deserialize)]
struct LogOf {
    service: String,
    ask: LogAsk,
}

/// The slot of `service`, in any case.
fn slot_of<'a>(slots: &'a [Slot], service: &str) -> Option<&'a Slot> {
    slots.iter().find(|s| s.name.eq_ignore_ascii_case(service))
}

/// Ask the trial on a service to stop: its supervisor rolls it back.
fn cancel(body: &[u8], slots: &[Slot]) -> Response<Full<Bytes>> {
    let ask: CancelAsk = match serde_json::from_slice(body) {
        Ok(a) => a,
        Err(e) => {
            return refuse(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("a cancel is {{service}}: {e}"),
            )
        }
    };
    let Some(slot) = slot_of(slots, &ask.service) else {
        return refuse(
            StatusCode::NOT_FOUND,
            format!("no service `{}`", ask.service),
        );
    };
    match BOARD.cancel(&slot.name) {
        Ok(trial) => reply(
            StatusCode::ACCEPTED,
            json!({"service": slot.name, "cancelled": trial, "read": STATE}),
        ),
        Err(e) => refuse(StatusCode::CONFLICT, e),
    }
}

/// Answer a [`LogAsk`] of a service's trial log, read here.
fn trial_log(body: &[u8], slots: &[Slot]) -> Response<Full<Bytes>> {
    let ask: LogOf = match serde_json::from_slice(body) {
        Ok(a) => a,
        Err(e) => {
            return refuse(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("a log read is {{service, ask}}: {e}"),
            )
        }
    };
    let Some(slot) = slot_of(slots, &ask.service) else {
        return refuse(
            StatusCode::NOT_FOUND,
            format!("no service `{}`", ask.service),
        );
    };
    match read_trial_log(
        &slot.trial_log,
        &ask.ask,
        BOARD.trials(&slot.name).running.is_none(),
    ) {
        Ok(read) => reply(StatusCode::OK, json!(read)),
        Err(e) => refuse(
            StatusCode::NOT_FOUND,
            format!("{}'s trial log: {e}", slot.name),
        ),
    }
}

/// `ask` of the log at `path`, as long as it was when measured; `ended` when
/// no trial is running to write more of it as a trial.
pub fn read_trial_log(path: &Path, ask: &LogAsk, ended: bool) -> io::Result<LogRead> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    let read = log_read::read(BufReader::new(file.take(size)), ask)?;
    Ok(LogRead {
        size,
        ended,
        ..read
    })
}

/// Refuse `artifact` unless it is a build of a commit on `origin/main`.
pub fn mainline(artifact: &Path, probe: &dyn Probe) -> Result<(), String> {
    let Some(info) = probe.build_info(artifact) else {
        return Err(format!(
            "{} does not answer --build-info: it is not a build keep can check",
            artifact.display()
        ));
    };
    if info.local.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} is a local build ({}-{}, local {}): only a build of a commit on origin/main is \
             tried from the cluster — a local one serves real traffic while it runs, and what it \
             writes replicates",
            artifact.display(),
            info.count,
            info.hash,
            info.local
        ))
    }
}

/// Start a trial as a job; its end is read from [`state`].
fn trial(body: &[u8], slots: &[Slot], probe: &dyn Probe) -> Response<Full<Bytes>> {
    let (status, body) = trial_job(body, slots, probe);
    reply(
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        body,
    )
}

/// [`trial`]'s status and body, for the cluster route and for keep's local
/// `/trial`, which a deploy's build agent on this machine asks
/// (`docs/build_agent.md` §7). It answers once the trial is on the board, and
/// the trial runs on a thread of its own, so a trial that holds the builds of
/// the process that asked never waits on that process's answer.
pub fn trial_job(body: &[u8], slots: &[Slot], probe: &dyn Probe) -> (u16, Value) {
    let (status, body) = trial_answer(body, slots, probe);
    (status.as_u16(), body)
}

fn refusal(status: StatusCode, detail: impl Into<String>) -> (StatusCode, Value) {
    (status, json!({"error": "refused", "detail": detail.into()}))
}

/// Write down the trial `ask`, refused for want of its set, to be taken up once
/// the set is here (`set::waiting`); whether it was.
fn wait_for_set(ask: &TrialAsk, slot: &Slot, probe: &dyn Probe) -> bool {
    let Some(build) = probe.build_info(&ask.artifact) else {
        return false;
    };
    let waiting = Waiting {
        artifact: ask.artifact.clone(),
        commit: build.hash,
        deploy: ask.deploy.clone(),
    };
    match waiting::write(&slot.waiting, &waiting) {
        Ok(()) => true,
        Err(e) => {
            eprintln!("keep: {} was not written: {e}", slot.waiting.display());
            false
        }
    }
}

fn trial_answer(body: &[u8], slots: &[Slot], probe: &dyn Probe) -> (StatusCode, Value) {
    let refuse = refusal;
    let ask: TrialAsk = match serde_json::from_slice(body) {
        Ok(a) => a,
        Err(e) => {
            return refuse(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("a trial is {{service, artifact}}: {e}"),
            )
        }
    };
    let Some(slot) = slots
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(&ask.service))
    else {
        return refuse(
            StatusCode::NOT_FOUND,
            format!("no service `{}`", ask.service),
        );
    };
    let named = ask
        .artifact
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case(&slot.file));
    if !named {
        return refuse(
            StatusCode::BAD_REQUEST,
            format!("{}'s artifact is named {}", slot.name, slot.file),
        );
    }
    // Before the probe runs the file to ask its build: a path that leads off
    // this machine is neither opened nor run.
    if let Err(refused) = posted_path(&ask.artifact.to_string_lossy()) {
        return refuse(status_of(&refused), refused.body.trim().to_string());
    }
    if let Err(e) = mainline(&ask.artifact, probe) {
        return refuse(StatusCode::CONFLICT, e);
    }
    if let Some(why) = slot.declined() {
        return refuse(StatusCode::CONFLICT, why.trim().to_string());
    }
    let companions = match companions_for(&ask.artifact, slot, probe) {
        Ok(companions) => companions,
        Err(why) if wait_for_set(&ask, slot, probe) => {
            return refuse(
                StatusCode::CONFLICT,
                format!("{why}; keep starts this trial itself once that set has been sent here"),
            )
        }
        Err(why) => return refuse(StatusCode::CONFLICT, why),
    };
    // Checked and on the board before the answer, so a trial accepted is a
    // trial the state shows — running, then ended.
    let artifact = ask.artifact.display().to_string();
    let deploy = ask.deploy.as_deref();
    let (path, tried) = match target(&artifact, slots).and_then(|(path, tried)| {
        begin(tried, &artifact, deploy)?;
        Ok((path, tried.clone()))
    }) {
        Ok(t) => t,
        Err(refused) => return refuse(status_of(&refused), refused.body.trim().to_string()),
    };
    thread::spawn(move || {
        switch(path, companions, &tried, Hand::Trial, false);
    });
    (
        StatusCode::ACCEPTED,
        json!({"service": slot.name, "artifact": artifact, "read": STATE}),
    )
}

#[cfg(test)]
mod tests {
    use cluster::version::info::{BuildInfo, Opens};

    use super::*;

    struct Says(Option<&'static str>);

    impl Probe for Says {
        fn build_info(&self, _exe: &Path) -> Option<BuildInfo> {
            self.0.map(|local| BuildInfo {
                kind: "motherd".into(),
                count: 12,
                hash: "abc1234".into(),
                local: local.into(),
                platform: "windows-x86_64".into(),
                opens: Opens::default(),
            })
        }
    }

    /// **Only a build of a commit on `origin/main` is tried**: a local build,
    /// or a file that is no build, is refused before anything runs.
    #[test]
    fn a_trial_is_of_a_mainline_build_only() {
        let a = Path::new("stage/motherd.exe");
        assert!(mainline(a, &Says(Some(""))).is_ok());
        let err = mainline(a, &Says(Some("ffee"))).unwrap_err();
        assert!(
            err.contains("is a local build (12-abc1234, local ffee)"),
            "{err}"
        );
        assert!(mainline(a, &Says(None))
            .unwrap_err()
            .contains("--build-info"));
    }

    /// **keep's state names keep's own build** beside its services, so a
    /// deploy can tell it records the deploy on each trial.
    #[test]
    fn the_state_names_keeps_own_build() {
        let b = this_build();
        assert_eq!(
            state(&[], &Says(None)),
            json!({
                "keep": {"count": b.count, "hash": b.hash, "local": b.local},
                "services": []
            })
        );
    }

    #[test]
    fn keep_declares_its_routes() {
        let t = table();
        assert!(t.lookup("GET", STATE).is_some());
        assert!(t.lookup("POST", TRIAL).is_some());
        assert!(t.lookup("POST", TRIAL_CANCEL).is_some());
        assert!(t.lookup("POST", TRIAL_LOG).is_some());
        assert!(t
            .lookup("POST", "/v1/keep/service/motherd/restart")
            .is_some());
        assert!(t.lookup("POST", "/accept").is_none());
        assert!(t.lookup("POST", STATE).is_none());
    }

    /// **A trial's log is read where it is written**: numbered lines, the
    /// file's length, and whether a trial is still writing it.
    #[test]
    fn a_trial_log_is_read_here() {
        let dir = std::env::temp_dir().join(format!("keep-trial-log-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("motherd.trial.log");
        std::fs::write(&path, b"loading\nsyncing 3\nINFO serving\n").unwrap();
        let read = read_trial_log(&path, &LogAsk::Tail { lines: 2 }, false).unwrap();
        let missing = read_trial_log(&dir.join("none.log"), &LogAsk::Summary, true);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            read.lines
                .iter()
                .map(|l| (l.n, l.text.as_str()))
                .collect::<Vec<_>>(),
            [(2, "syncing 3"), (3, "INFO serving")]
        );
        assert_eq!((read.total, read.size, read.ended), (3, 31, false));
        assert!(missing.is_err());
    }
}
