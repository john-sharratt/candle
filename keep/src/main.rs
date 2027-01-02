//! `keep` — the failsafe for `web`, `motherd` and `mcp`.
//!
//! On startup it runs the executable at each service's stable path, with the
//! arguments from its config. That child is detached: stdout and stderr are
//! not inherited, and this process does not read or write them. A switch is
//! one request to `127.0.0.1:8092` whose body is the path of a new executable.
//! That file is the trial. The stable file is set aside, the trial's bytes are
//! installed on the stable path, and it is started from there — the path the
//! firewall allows — its stderr written to a file under keep's state, which
//! must contain the line `INFO serving` within ten minutes. Those processes
//! print it only once they are serving. The trial is then the service: the
//! set-aside file is let go and the process goes on running — a promotion
//! never restarts it. No line, or the process dying, stops the trial, puts the
//! set-aside file back and starts it.
//!
//! `POST /accept`, with the same body, takes the new executable as the service
//! with no trial: the service is stopped, the new bytes installed on the stable
//! path — the file they replace kept as `<name>.last` for a rollback by hand —
//! and started. Nothing waits on a proof line and nothing is rolled back: for a
//! build that cannot prove itself inside the trial's ten minutes, such as a
//! first start on a fresh substrate.
//!
//! A service whose config names `launched_by` is started by that process,
//! never by keep — `zenj`, which must run in the console session keep cannot
//! launch into (`docs/zenj.md` §3.2). keep owns its stable file and its trials
//! all the same: it swaps the file, stops the process for its launcher to start
//! the trial, and reads the proof from the stderr file the launcher writes
//! (`launched`). It refuses to hold one down; that is the launcher's.
//!
//! **A service may have companions** (`companions`): files built apart from its
//! binary that go in with it, before it is started, and come back with it when
//! the trial fails (`swap`). And its config may name data to copy aside before
//! it is switched (`copies`), which is done while the old build still serves.
//! The machine that built the companions sends them here with `keep send`, this
//! binary run there as a command (`set`): they are taken from a member of the
//! cluster alone, and a trial refused for want of them is started once they
//! are here.
//!
//! A switch, an accept, a restart or a stop by hand is refused while it would
//! take down the only member serving an app (`guard`), for a service whose
//! config names its `status` address.
//!
//! While a guard reserves the machine (`cluster::reserve`), every switch,
//! accept, restart, stop and trial is refused unless forced. Nothing is held
//! down for it: motherd steps aside by itself, and only while another member
//! is ready for every app it serves (`docs/house_modes.md` §4).
//!
//! `POST /restart/<service>` stops that service and starts its stable file
//! again — no trial, since the binary is the one already kept. `POST
//! /stop/<service>` stops it and holds it down until `POST /start/<service>`
//! (or a restart or switch) asks for it again. `POST /exit` makes keep itself
//! exit; its services keep running, and its supervisor starts keep again,
//! which adopts them — how a new keep binary is put in place.
//!
//! Every local request is one a program on this machine wrote, never a web
//! page's: its `Host` is keep's own loopback address and it carries no
//! `Origin`, or it is refused 403 before it is routed; and an executable's
//! path is a full path on a fixed drive of this machine, never a share
//! (`local_only`).
//!
//! What keep starts is manageable by the account it runs as from any of its
//! sessions (`owner_access`), so a restart, a look at a service's threads or a
//! stack sample needs no elevation.
//!
//! It does not certify, roll out, or choose a canary. It joins the gateway as
//! the app `keep`, so the cluster page lists it, and serves an Admin's
//! operations tools on that socket: its state, a trial run as a job, a
//! service's restart, stop or start, and the sets it is sent (`remote`).

use std::fs;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use board::{now_ms, BOARD};
use clap::Parser;
use cluster::reserve::watch::{read_once, watch};
use cluster::reserve::{machine as reservation, Reservation};
use cluster::upgrade::artifacts::{Probe, RunProbe};
use cluster::upgrade::switch::{SWITCH_ADDR, SWITCH_PORT};
use companions::{changed, planned, Companion, CompanionsCfg};
use copies::{take, CopyCfg};
use hyper::StatusCode;
use launched::{accept_launched, switch_launched, LAUNCH_WAIT};
use local_only::{posted_path, refused};
use place::{discard_failed, same_file, swap_back};
use procs::{alive, find, kill_pid, ByName};
use serde::Deserialize;
use set::manifest::still_fits;
use set::send::{self, SendArgs, SEND};
use set::waiting::{self, waiting_of};
use swap::{cut_short, record_of, recover, Swap};
use trial::{spawn_detached, switch_to, Ended, Running};

mod board;
mod companions;
mod copies;
mod graceful;
mod guard;
mod hold;
mod launched;
mod local_only;
#[cfg(windows)]
mod owner_access;
mod park;
mod place;
mod presence;
mod procs;
mod remote;
#[cfg(test)]
mod scratch;
mod set;
mod swap;
mod trial;

/// How long a trial may run before it is stopped and the stable file is
/// started. Not a config value.
const TRIAL: Duration = Duration::from_secs(10 * 60);

/// The largest body a local request may carry: a parked queue's runs.
const BODY_MAX: usize = 16 << 20;

#[derive(Debug, Deserialize)]
struct ServiceCfg {
    name: String,
    stable: PathBuf,
    #[serde(default)]
    args: Vec<String>,
    cwd: PathBuf,
    /// The `host:port` its `/v1/status` answers on, which arms the last-member
    /// guard (`guard`) and is where keep asks it to stop cleanly
    /// (`graceful`). Absent for a service with no quorum.
    #[serde(default)]
    status: Option<String>,
    /// The `host:port` of the build agent the service runs, which keep asks
    /// to hold its builds before it stops the service (`hold`,
    /// `docs/build_agent.md` §5). Absent for a service that runs none.
    #[serde(default)]
    agent: Option<String>,
    /// The process that starts this service, when keep does not (`launched`):
    /// keep owns its stable file and its trials, finds it by name, and never
    /// starts it. Absent for a service keep starts itself.
    #[serde(default)]
    launched_by: Option<String>,
    /// The files that go in with its binary (`companions`).
    #[serde(default)]
    companions: Option<CompanionsCfg>,
    /// What is copied aside before it is switched (`copies`).
    #[serde(default)]
    copy_first: Option<CopyCfg>,
}

#[derive(Debug, Deserialize)]
struct Config {
    state: PathBuf,
    services: Vec<ServiceCfg>,
    #[serde(default)]
    cluster: Option<presence::ClusterJoin>,
    /// The `host:port` statuses of processes keep does not run that reserve
    /// the machine while they refuse (`cluster::reserve`): `zenj`, while
    /// rekordbox is open.
    #[serde(default)]
    guards: Vec<String>,
}

struct Service {
    name: String,
    /// `web.exe`, taken from the stable path.
    file: String,
    stable: PathBuf,
    args: Vec<std::ffi::OsString>,
    cwd: PathBuf,
    /// Where a trial's stderr is written, and read for the proof line.
    trial_log: PathBuf,
    /// See [`ServiceCfg::agent`].
    agent: Option<String>,
    /// Where keep asks the service to stop cleanly before it would kill it
    /// (`graceful`): the host's own port, which [`ServiceCfg::status`] names,
    /// or [`ServiceCfg::agent`] — a build agent runs in a host, on its port.
    stop_at: Option<String>,
    /// See [`ServiceCfg::launched_by`].
    launched_by: Option<String>,
    /// Where a swap with companions is recorded (`swap`).
    record: PathBuf,
}

struct Slot {
    name: String,
    file: String,
    stable: PathBuf,
    tx: Sender<Req>,
    /// See [`ServiceCfg::status`].
    status: Option<String>,
    /// The machine's, shared by every slot.
    reservation: Arc<Reservation>,
    /// See [`Service::trial_log`]: read back for the cluster.
    trial_log: PathBuf,
    /// See [`ServiceCfg::companions`].
    companions: Option<CompanionsCfg>,
    /// See [`ServiceCfg::copy_first`].
    copy_first: Option<CopyCfg>,
    /// Where a deploy waiting for its companions is written (`set::waiting`).
    waiting: PathBuf,
}

impl Slot {
    /// Why switching, restarting or stopping this service is refused by a
    /// process that says so itself — the service, or a guard reserving the
    /// machine — if one does.
    fn declined(&self) -> Option<String> {
        self.status
            .as_deref()
            .and_then(guard::own_refusal)
            .or_else(|| self.reservation.refusal(Instant::now()))
    }

    /// The files that go in with a binary built from commit `hash`, or why it
    /// may not go in.
    fn companions_of(&self, hash: &str) -> Result<Vec<Companion>, String> {
        match &self.companions {
            Some(cfg) => {
                let companions = planned(cfg, hash)?;
                still_fits(cfg, hash)?;
                Ok(companions)
            }
            None => Ok(Vec::new()),
        }
    }
}

/// What a service's supervisor is asked to do. A request that stops the
/// service carries whether it was forced: one that was not first holds the
/// builds the service runs (`hold`).
enum Req {
    /// Run `path` as a trial on the stable path (`POST /`, the path as body).
    Switch {
        path: PathBuf,
        companions: Vec<Companion>,
        forced: bool,
        reply: Sender<Answer>,
    },
    /// Install `path` on the stable path and start it, with no trial
    /// (`POST /accept`, the path as body).
    Accept {
        path: PathBuf,
        companions: Vec<Companion>,
        forced: bool,
        reply: Sender<Answer>,
    },
    /// Stop the service and start its stable file again
    /// (`POST /restart/<name>`): no trial, the binary is the one already kept.
    Restart { forced: bool, reply: Sender<Answer> },
    /// Stop the service and hold it down (`POST /stop/<name>`): it is not
    /// started again until a start, restart or switch asks for it.
    Stop { forced: bool, reply: Sender<Answer> },
    /// Lift a hold and start the stable file (`POST /start/<name>`).
    Start { reply: Sender<Answer> },
}

struct Answer {
    status: u16,
    reason: &'static str,
    body: String,
}

enum Live {
    Child(std::process::Child),
    Adopted(u32),
}

fn main() -> anyhow::Result<()> {
    let asked = std::env::args().nth(1);
    if asked.as_deref() == Some(SEND) {
        return send::run(SendArgs::parse_from(std::env::args_os().skip(1)));
    }
    let config = asked.unwrap_or_else(|| "keep/keep.yaml".into());
    let text = fs::read_to_string(&config).map_err(|e| anyhow::anyhow!("reading {config}: {e}"))?;
    let cfg: Config =
        serde_yaml::from_str(&text).map_err(|e| anyhow::anyhow!("in {config}: {e}"))?;
    fs::create_dir_all(&cfg.state)?;
    // Before any child starts: what they create is then manageable by this
    // account from any of its sessions, not only from keep's.
    #[cfg(windows)]
    owner_access::grant_owner()
        .map_err(|e| anyhow::anyhow!("granting the owner its children: {e}"))?;
    let mut slots = Vec::new();
    let reservation = reservation();
    // Read before anything is asked of keep, so a request arriving under a
    // reservation already standing is refused.
    read_once(&cfg.guards, &reservation);
    if let Err(e) = watch(cfg.guards.clone(), reservation.clone(), |why| match why {
        Some(why) => eprintln!("keep: this machine is reserved: {why}"),
        None => eprintln!("keep: this machine's reservation is released"),
    }) {
        eprintln!("keep: the guards are not watched: {e}");
    }
    for svc in cfg.services {
        let status = svc.status.clone();
        let (companions, copy_first) = (svc.companions.clone(), svc.copy_first.clone());
        let svc = prepare(&cfg.state, svc)?;
        let (tx, rx) = mpsc::channel();
        slots.push(Slot {
            name: svc.name.clone(),
            file: svc.file.clone(),
            stable: svc.stable.clone(),
            tx,
            status,
            reservation: reservation.clone(),
            trial_log: svc.trial_log.clone(),
            companions,
            copy_first,
            waiting: waiting_of(&cfg.state, &svc.name),
        });
        let name = svc.name.clone();
        thread::Builder::new()
            .name(format!("keep-{name}"))
            .spawn(move || supervise(svc, rx))
            .map_err(|e| anyhow::anyhow!("starting {name}: {e}"))?;
    }
    if slots.iter().any(|slot| slot.companions.is_some()) {
        waiting::watch(slots.clone())
            .map_err(|e| anyhow::anyhow!("the sets waited for are not watched: {e}"))?;
    }
    if let Some(cluster) = cfg.cluster.clone() {
        presence::start(cluster, &cfg.state, Arc::new(slots.clone()));
    }
    let listener = bind_switch()?;
    let addr = listener.local_addr()?;
    eprintln!("keep: listening on {addr}");
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let slots = slots.clone();
        thread::spawn(move || handle(stream, &slots));
    }
    Ok(())
}

impl Clone for Slot {
    fn clone(&self) -> Self {
        Slot {
            name: self.name.clone(),
            file: self.file.clone(),
            stable: self.stable.clone(),
            tx: self.tx.clone(),
            status: self.status.clone(),
            reservation: self.reservation.clone(),
            trial_log: self.trial_log.clone(),
            companions: self.companions.clone(),
            copy_first: self.copy_first.clone(),
            waiting: self.waiting.clone(),
        }
    }
}

fn prepare(state: &Path, cfg: ServiceCfg) -> anyhow::Result<Service> {
    // Its launcher starts it from the stable file whenever it stops, so nothing
    // could go in beside that file before it is started.
    anyhow::ensure!(
        cfg.launched_by.is_none() || cfg.companions.is_none(),
        "{}: a service its launcher starts takes no companions",
        cfg.name
    );
    let file = cfg
        .stable
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow::anyhow!("{}: the stable path has no file name", cfg.name))?
        .to_string();
    let stable = if cfg.stable.is_absolute() {
        cfg.stable
    } else {
        std::env::current_dir()?.join(cfg.stable)
    };
    let cwd = if cfg.cwd.is_absolute() {
        cfg.cwd
    } else {
        std::env::current_dir()?.join(cfg.cwd)
    };
    Ok(Service {
        trial_log: state.join(format!("{}.trial.log", cfg.name)),
        record: record_of(state, &cfg.name),
        name: cfg.name,
        file,
        stable,
        args: cfg.args.into_iter().map(std::ffi::OsString::from).collect(),
        cwd,
        stop_at: cfg.status.or_else(|| cfg.agent.clone()),
        agent: cfg.agent,
        launched_by: cfg.launched_by,
    })
}

fn bind_switch() -> io::Result<TcpListener> {
    let addr: std::net::SocketAddr = SWITCH_ADDR
        .parse()
        .expect("the switch address is 127.0.0.1:8092");
    if !addr.ip().is_loopback() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "keep listens on loopback only",
        ));
    }
    TcpListener::bind(addr)
}

/// Run `svc`, answering what `rx` asks of it.
fn supervise(svc: Service, rx: Receiver<Req>) {
    roll_back_interrupted_trial(&svc);
    let mut live = ensure(&svc);
    // Held down by a stop: the watchdog leaves the service stopped.
    let mut held = false;
    loop {
        match rx.recv_timeout(Duration::from_secs(1)) {
            Ok(Req::Switch {
                path,
                companions,
                forced,
                reply,
            }) => {
                held = false;
                live = apply(&svc, live, &path, &companions, forced, reply);
            }
            Ok(Req::Accept {
                path,
                companions,
                forced,
                reply,
            }) => {
                held = false;
                live = accept_build(&svc, live, &path, &companions, forced, reply);
            }
            Ok(Req::Restart { forced, reply }) => {
                held = false;
                live = restart(&svc, live, forced, reply);
            }
            Ok(Req::Stop { forced, reply }) => {
                held = true;
                live = hold(&svc, live, forced, reply);
            }
            Ok(Req::Start { reply }) => {
                held = false;
                live = start(&svc, live, reply);
            }
            Err(mpsc::RecvTimeoutError::Timeout) if held => {}
            Err(mpsc::RecvTimeoutError::Timeout) => {
                live = restart_if_gone(&svc, live);
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        }
    }
}

/// Stop the service and leave it stopped. A launched service is its
/// launcher's to hold down, and is refused.
fn hold(svc: &Service, live: Option<Live>, forced: bool, reply: Sender<Answer>) -> Option<Live> {
    if let Some(launcher) = &svc.launched_by {
        let _ = reply.send(Answer {
            status: 409,
            reason: "Conflict",
            body: format!(
                "refused: {} is started by {launcher}, which would start it again; stop it there\n",
                svc.name
            ),
        });
        return live;
    }
    hold::before_stop(&svc.name, svc.agent.as_deref(), forced);
    if let Some(mut live) = live {
        stop(svc, &mut live);
    }
    // One found by name is the service too, whoever started it.
    if let Some(found) = find(&svc.file) {
        stop(svc, &mut Live::Adopted(found.pid));
    }
    eprintln!("keep: {} stopped and held", svc.name);
    let _ = reply.send(Answer {
        status: 200,
        reason: "OK",
        body: "stopped; held until a start, restart or switch\n".to_string(),
    });
    None
}

/// Start the service if it is not running; a running one is left as it is.
fn start(svc: &Service, live: Option<Live>, reply: Sender<Answer>) -> Option<Live> {
    let live = restart_if_gone(svc, live);
    let answer = match &live {
        Some(_) => Answer {
            status: 200,
            reason: "OK",
            body: "running\n".to_string(),
        },
        None => Answer {
            status: 500,
            reason: "Internal Server Error",
            body: "the stable file did not start\n".to_string(),
        },
    };
    eprintln!("keep: {} {}", svc.name, answer.body.trim());
    let _ = reply.send(answer);
    live
}

/// A set-aside stable file exists only while a trial is unproven, so one still
/// there after a trial ended is a roll-back that failed, and one
/// found at startup is a trial this keep's predecessor was stopped in the
/// middle of. It never proved itself: whatever runs from it is stopped and
/// the set-aside file put back, its companions' with it — but for a swap whose
/// record says it was proven, which is finished (`swap::recover`).
fn roll_back_interrupted_trial(svc: &Service) {
    if !cut_short(&svc.stable, &svc.record) {
        return;
    }
    eprintln!(
        "keep: {}: a trial that did not prove itself still stands; rolling it back",
        svc.name
    );
    if svc.launched_by.is_some() {
        // Renames first, so what its launcher starts next is the previous file.
        if let Err(e) = swap_back(&svc.stable) {
            eprintln!(
                "keep: {}: the previous stable file was not put back: {e}",
                svc.name
            );
        }
        if let Some(found) = find(&svc.file) {
            launched::stop(&ByName(&svc.file), found.pid);
        }
        if let Err(e) = discard_failed(&svc.stable) {
            eprintln!("keep: {}: the trial's file was not removed: {e}", svc.name);
        }
        return;
    }
    if let Some(found) = find(&svc.file) {
        stop(svc, &mut Live::Adopted(found.pid));
    }
    if let Err(e) = recover(&svc.stable, &svc.record) {
        eprintln!(
            "keep: {}: the previous stable file was not put back: {e}",
            svc.name
        );
    }
}

/// Stop the service and start its stable file again. Answers once the new
/// process has started; it is not a trial, so nothing waits on its proof line.
fn restart(svc: &Service, live: Option<Live>, forced: bool, reply: Sender<Answer>) -> Option<Live> {
    if let Some(launcher) = &svc.launched_by {
        let body = match find(&svc.file) {
            Some(found) => {
                launched::stop(&ByName(&svc.file), found.pid);
                format!("restarted: stopped, for {launcher} to start again\n")
            }
            None => format!("not running: {launcher} starts it\n"),
        };
        eprintln!("keep: {} {}", svc.name, body.trim());
        let _ = reply.send(Answer {
            status: 200,
            reason: "OK",
            body,
        });
        return ensure(svc);
    }
    hold::before_stop(&svc.name, svc.agent.as_deref(), forced);
    if let Some(mut live) = live {
        stop(svc, &mut live);
    }
    let started = ensure(svc);
    let answer = match &started {
        Some(_) => Answer {
            status: 200,
            reason: "OK",
            body: "restarted\n".to_string(),
        },
        None => Answer {
            status: 500,
            reason: "Internal Server Error",
            body: "stopped, and the stable file did not start\n".to_string(),
        },
    };
    eprintln!("keep: {} {}", svc.name, answer.body.trim());
    let _ = reply.send(answer);
    started
}

/// Stop the service, install `path` on the stable path, and `companions` with
/// it, and start it: no trial. A failed install leaves the files as they were
/// and starts the stable one.
fn accept_build(
    svc: &Service,
    live: Option<Live>,
    path: &Path,
    companions: &[Companion],
    forced: bool,
    reply: Sender<Answer>,
) -> Option<Live> {
    if let Some(launcher) = &svc.launched_by {
        let answer = match accept_launched(path, &svc.stable, &ByName(&svc.file)) {
            Ok(()) => Answer {
                status: 200,
                reason: "OK",
                body: format!("accepted; {launcher} starts it\n"),
            },
            Err(e) => Answer {
                status: 409,
                reason: "Conflict",
                body: format!("not accepted: {e}\n"),
            },
        };
        eprintln!("keep: {} {}", svc.name, answer.body.trim());
        let _ = reply.send(answer);
        return ensure(svc);
    }
    hold::before_stop(&svc.name, svc.agent.as_deref(), forced);
    if let Some(mut live) = live {
        stop(svc, &mut live);
    }
    // One found by name is the service too, whoever started it: its image
    // holds the stable file open.
    if let Some(found) = find(&svc.file) {
        stop(svc, &mut Live::Adopted(found.pid));
    }
    let swap = Swap::new(path, &svc.stable, companions, &svc.record);
    let installed = swap.put_in().and_then(|()| {
        swap.accept()
            .map_err(|e| format!("the replaced files were not kept: {e}"))
    });
    let started = ensure(svc);
    let answer = match (&installed, &started) {
        (Ok(()), Some(_)) => Answer {
            status: 200,
            reason: "OK",
            body: "accepted\n".to_string(),
        },
        (Ok(()), None) => Answer {
            status: 500,
            reason: "Internal Server Error",
            body: "accepted, and the new stable file did not start\n".to_string(),
        },
        (Err(e), _) => Answer {
            status: 409,
            reason: "Conflict",
            body: format!("not accepted: {e}\n"),
        },
    };
    eprintln!("keep: {} {}", svc.name, answer.body.trim());
    let _ = reply.send(answer);
    started
}

fn apply(
    svc: &Service,
    live: Option<Live>,
    path: &Path,
    companions: &[Companion],
    forced: bool,
    reply: Sender<Answer>,
) -> Option<Live> {
    if let Some(launcher) = &svc.launched_by {
        let ended = switch_launched(
            path,
            &svc.stable,
            &svc.trial_log,
            launcher,
            &ByName(&svc.file),
            TRIAL,
            LAUNCH_WAIT,
            &|| BOARD.cancelled(&svc.name),
        );
        let answer = match ended {
            Ended::Proven => Answer {
                status: 200,
                reason: "OK",
                body: "proven\n".to_string(),
            },
            Ended::RolledBack(why) => Answer {
                status: 409,
                reason: "Conflict",
                body: format!("rolled back\n{why}\n"),
            },
        };
        eprintln!("keep: {} {}", svc.name, answer.body.trim());
        let _ = reply.send(answer);
        return ensure(svc);
    }
    // A cluster install's handoff is forced: the installing process held its
    // builds before it took its leases, and lets go by exiting.
    hold::before_stop(&svc.name, svc.agent.as_deref(), forced);
    if let Some(mut live) = live {
        stop(svc, &mut live);
    }
    // **The trial runs alone.** One found by name is the service too, whoever
    // started it — a start by hand, a keep that restarted — and a trial spawned
    // beside it loads into a card and a commit the old process still holds. On
    // WhiteWorld (24 GB, 2026-10-20) every trial of a rolled-out build ran out
    // partway through its load, rolled back, and the member was told to upgrade
    // again: a loop that served nothing for a whole run.
    if let Some(found) = find(&svc.file) {
        stop(svc, &mut Live::Adopted(found.pid));
    }
    let result = switch_to(
        &Swap::new(path, &svc.stable, companions, &svc.record),
        &svc.trial_log,
        &svc.args,
        &svc.cwd,
        TRIAL,
        &|| BOARD.cancelled(&svc.name),
    );
    let answer = match &result {
        Ok(Running {
            ended: Ended::Proven,
            ..
        }) => Answer {
            status: 200,
            reason: "OK",
            body: "proven\n".to_string(),
        },
        Ok(Running {
            ended: Ended::RolledBack(why),
            ..
        }) => Answer {
            status: 409,
            reason: "Conflict",
            body: format!("rolled back\n{why}\n"),
        },
        Err(e) => Answer {
            status: 409,
            reason: "Conflict",
            body: format!("rolled back\n{e}\n"),
        },
    };
    eprintln!("keep: {} {}", svc.name, answer.body.trim());
    let _ = reply.send(answer);
    match result {
        Ok(running) => Some(Live::Child(running.child)),
        Err(_) => {
            // What still ran from the stable path, as a daemon that started
            // itself again, held the file, and putting the previous one back
            // failed. Left so, the next keep to start would do it, hours later
            // and to a service nobody meant to touch.
            roll_back_interrupted_trial(svc);
            ensure(svc)
        }
    }
}

fn restart_if_gone(svc: &Service, live: Option<Live>) -> Option<Live> {
    // Its launcher starts it again: keep only looks for it.
    if svc.launched_by.is_some() {
        return match live {
            Some(Live::Adopted(pid)) if alive(pid) => Some(Live::Adopted(pid)),
            _ => ensure(svc),
        };
    }
    match live {
        Some(Live::Adopted(pid)) if alive(pid) => Some(Live::Adopted(pid)),
        Some(Live::Child(mut child)) => match child.try_wait() {
            Ok(None) | Err(_) => Some(Live::Child(child)),
            Ok(Some(_)) => {
                let _ = child.wait();
                eprintln!(
                    "keep: {} is down: starting {}",
                    svc.name,
                    svc.stable.display()
                );
                ensure(svc)
            }
        },
        gone => {
            if gone.is_some() {
                eprintln!(
                    "keep: {} is down: starting {}",
                    svc.name,
                    svc.stable.display()
                );
            }
            ensure(svc)
        }
    }
}

fn ensure(svc: &Service) -> Option<Live> {
    // Found, never started: its launcher starts it, and is looked for again
    // each second while it does not.
    if svc.launched_by.is_some() {
        return find(&svc.file).map(|found| Live::Adopted(found.pid));
    }
    if let Some(found) = find(&svc.file) {
        eprintln!("keep: {} is already running as pid {}", svc.name, found.pid);
        return Some(Live::Adopted(found.pid));
    }
    match spawn_detached(&svc.stable, &svc.args, &svc.cwd) {
        Ok(child) => {
            eprintln!("keep: {} started {}", svc.name, svc.stable.display());
            Some(Live::Child(child))
        }
        Err(e) => {
            eprintln!("keep: {} did not start: {e}", svc.name);
            None
        }
    }
}

/// Stop `svc`'s process: asked to stop cleanly first, when it is a host that
/// names its address (`graceful`), and killed only if it has not exited
/// within [`graceful::STOP_WAIT`].
fn stop(svc: &Service, live: &mut Live) {
    let status = svc.stop_at.as_deref();
    match live {
        Live::Child(child) => {
            let exited = graceful::stop_cleanly(&svc.name, status, || {
                matches!(child.try_wait(), Ok(Some(_)))
            });
            if !exited {
                let _ = child.kill();
            }
            let _ = child.wait();
        }
        Live::Adopted(pid) => {
            let pid = *pid;
            if !graceful::stop_cleanly(&svc.name, status, || !alive(pid)) {
                kill_pid(pid);
                let start = std::time::Instant::now();
                while alive(pid) && start.elapsed() < Duration::from_secs(30) {
                    thread::sleep(Duration::from_millis(50));
                }
            }
        }
    }
    // The listener is released with the process. A moment, so the trial can bind.
    thread::sleep(Duration::from_secs(1));
}

fn handle(mut stream: TcpStream, slots: &[Slot]) {
    let answer = match read_request(&mut stream) {
        Ok(request) => match refused(&request.head, SWITCH_PORT) {
            Some(refused) => refused,
            None => carry_out(request, &mut stream, slots),
        },
        Err(e) => Answer {
            status: 400,
            reason: "Bad Request",
            body: format!("bad request: {e}\n"),
        },
    };
    let _ = write_answer(&mut stream, &answer);
}

/// The answer to `request`, which [`refused`] let through, once what it asks
/// is done. An exit answers on `stream` itself and does not return.
fn carry_out(request: Request, stream: &mut TcpStream, slots: &[Slot]) -> Answer {
    let Request {
        target,
        body,
        forced,
        ..
    } = request;
    match route(&target) {
        Route::Switch => dispatch(body.trim(), slots, Hand::Trial, forced),
        Route::Accept => dispatch(body.trim(), slots, Hand::Accept, forced),
        Route::Service(action, name) => service_request(action, name, slots, forced),
        Route::Trial => {
            let (status, body) = remote::trial_job(body.as_bytes(), slots, &RunProbe);
            json_answer(status, body.to_string())
        }
        Route::Park => match park::park(&body) {
            Ok(node) => {
                eprintln!("keep: the queue of agent {node} is parked here");
                json_answer(200, "{}".into())
            }
            Err(e) => json_answer(400, e),
        },
        Route::Unpark => match park::unpark(&body) {
            Ok(park) => json_answer(200, park),
            Err(e) => json_answer(400, e),
        },
        Route::Exit if !forced && !park::held().is_empty() => Answer {
            status: 409,
            reason: "Conflict",
            body: format!(
                "refused: keep holds the parked queues of agents {} until their processes \
                 take them back; send `{}: 1` to exit anyway\n",
                park::held().join(", "),
                guard::FORCE_HEADER
            ),
        },
        Route::Exit => {
            let _ = write_answer(
                stream,
                &Answer {
                    status: 200,
                    reason: "OK",
                    body: "exiting; the supervisor starts keep again\n".into(),
                },
            );
            // The services are detached and keep running; the keep the
            // supervisor starts next finds them by name and adopts them.
            eprintln!("keep: exiting on request");
            std::process::exit(0);
        }
        Route::Unknown => Answer {
            status: 404,
            reason: "Not Found",
            body: "POST / or /accept with an executable's path, \
                   POST /restart|stop|start/<service>, POST /trial, /park or /unpark \
                   with JSON, or POST /exit\n"
                .into(),
        },
    }
}

/// What a request's target asks for.
#[derive(Debug, PartialEq, Eq)]
enum Route<'a> {
    /// `/`: switch to the executable the body names.
    Switch,
    /// `/accept`: take the executable the body names, with no trial.
    Accept,
    /// `/<action>/<service>`.
    Service(Action, &'a str),
    /// `/exit`: keep itself exits, for its supervisor to start it again.
    Exit,
    /// `/trial`: a trial as a job, `{service, artifact, deploy}` — what a
    /// deploy's build agent on this machine asks (`docs/build_agent.md` §7).
    Trial,
    /// `/park`: keep an agent's queue while its process restarts.
    Park,
    /// `/unpark`: answer an agent's parked queue, and let it go.
    Unpark,
    Unknown,
}

/// What a request asks of one service.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Restart,
    Stop,
    Start,
}

fn route(target: &str) -> Route<'_> {
    if target == "/" {
        return Route::Switch;
    }
    if target == "/accept" {
        return Route::Accept;
    }
    if target == "/exit" {
        return Route::Exit;
    }
    match target {
        "/trial" => return Route::Trial,
        "/park" => return Route::Park,
        "/unpark" => return Route::Unpark,
        _ => {}
    }
    for (prefix, action) in [
        ("/restart/", Action::Restart),
        ("/stop/", Action::Stop),
        ("/start/", Action::Start),
    ] {
        if let Some(name) = target.strip_prefix(prefix) {
            if !name.is_empty() && !name.contains('/') {
                return Route::Service(action, name);
            }
        }
    }
    Route::Unknown
}

/// Why a request by hand that would stop `slot` is refused, if it is.
fn guarded(slot: &Slot, forced: bool) -> Option<Answer> {
    if forced {
        return None;
    }
    let why = slot
        .declined()
        .or_else(|| guard::refusal(slot.status.as_deref()?))?;
    Some(Answer {
        status: 409,
        reason: "Conflict",
        body: why,
    })
}

fn service_request(action: Action, name: &str, slots: &[Slot], forced: bool) -> Answer {
    let Some(slot) = slots.iter().find(|s| s.name.eq_ignore_ascii_case(name)) else {
        return Answer {
            status: 404,
            reason: "Not Found",
            body: "no such service\n".into(),
        };
    };
    // A start takes nothing down, so nothing refuses one.
    if action != Action::Start {
        if let Some(refused) = guarded(slot, forced) {
            return refused;
        }
    }
    let (tx, rx) = mpsc::channel();
    let req = match action {
        Action::Restart => Req::Restart { forced, reply: tx },
        Action::Stop => Req::Stop { forced, reply: tx },
        Action::Start => Req::Start { reply: tx },
    };
    if slot.tx.send(req).is_err() {
        return Answer {
            status: 409,
            reason: "Conflict",
            body: "the service's supervisor is gone\n".into(),
        };
    }
    rx.recv().unwrap_or(Answer {
        status: 409,
        reason: "Conflict",
        body: "no answer\n".into(),
    })
}

/// How a new executable is taken: proven by a trial, or accepted as it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Hand {
    Trial,
    Accept,
}

fn dispatch(body: &str, slots: &[Slot], hand: Hand, forced: bool) -> Answer {
    let (path, slot) = match target(body, slots) {
        Ok(t) => t,
        Err(refused) => return refused,
    };
    if let Some(refused) = guarded(slot, forced) {
        return refused;
    }
    let companions = match companions_for(&path, slot, &RunProbe) {
        Ok(companions) => companions,
        Err(why) => {
            return Answer {
                status: 409,
                reason: "Conflict",
                body: format!("refused: {why}\n"),
            }
        }
    };
    if hand == Hand::Trial {
        if let Err(refused) = begin(slot, body, None) {
            return refused;
        }
    }
    switch(path, companions, slot, hand, forced)
}

/// The files that go in with the executable at `path` for `slot`, which is asked
/// for its commit only when the service has companions.
fn companions_for(path: &Path, slot: &Slot, probe: &dyn Probe) -> Result<Vec<Companion>, String> {
    if slot.companions.is_none() {
        return Ok(Vec::new());
    }
    let info = probe.build_info(path).ok_or_else(|| {
        format!(
            "{} does not say what commit it was built from, so no companion fits it",
            path.display()
        )
    })?;
    slot.companions_of(&info.hash)
}

/// The executable `body` names and the service it is for, or why it is
/// refused before anything is asked of the service.
fn target<'a>(body: &str, slots: &'a [Slot]) -> Result<(PathBuf, &'a Slot), Answer> {
    if body.is_empty() {
        return Err(Answer {
            status: 400,
            reason: "Bad Request",
            body: "the body is the path of the new executable\n".into(),
        });
    }
    // Refused on its text, before the file is looked at: a share is not opened.
    let path = posted_path(body)?;
    if !path.is_file() {
        return Err(Answer {
            status: 400,
            reason: "Bad Request",
            body: format!("not a file: {}\n", path.display()),
        });
    }
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Err(Answer {
            status: 400,
            reason: "Bad Request",
            body: "the path has no file name\n".into(),
        });
    };
    let Some(slot) = slots.iter().find(|s| s.file.eq_ignore_ascii_case(name)) else {
        return Err(Answer {
            status: 404,
            reason: "Not Found",
            body: "no such service\n".into(),
        });
    };
    if same_file(&path, &slot.stable) {
        return Err(Answer {
            status: 400,
            reason: "Bad Request",
            body: "the stable file is not a trial\n".into(),
        });
    }
    Ok((path, slot))
}

/// Put a trial of `artifact`, for `deploy` when a deploy asked for it, on
/// `slot`'s board: on it while it runs, however it was asked for, so the
/// cluster reads it and a second one is refused.
fn begin(slot: &Slot, artifact: &str, deploy: Option<&str>) -> Result<(), Answer> {
    BOARD
        .begin(&slot.name, artifact, deploy)
        .map_err(trial_running)
}

/// The answer to a trial asked for while one runs: 423, which is not the 409 of
/// a trial rolled back. Nothing was started, and a member handing off must not
/// read this as an install that ran (`cluster::upgrade::handoff`).
fn trial_running(why: String) -> Answer {
    Answer {
        status: 423,
        reason: "Locked",
        body: format!("{why}\n"),
    }
}

/// What is done before `slot`'s service is stopped for a switch, while it still
/// serves: the copy its config names, and leaving out of `companions` what is
/// installed already. An error is why nothing is switched.
fn before_switch(
    companions: Vec<Companion>,
    slot: &Slot,
    forced: bool,
) -> Result<Vec<Companion>, String> {
    if let Some(cfg) = &slot.copy_first {
        let started = Instant::now();
        let cancelled = || BOARD.cancelled(&slot.name);
        let copied = take(cfg, &slot.name, now_ms(), &cancelled)
            .map_err(|e| format!("the copy before the switch was not made: {e}"))?;
        eprintln!(
            "keep: {}: {} files copied to {} in {:.1} s",
            slot.name,
            copied.files,
            copied.to.display(),
            started.elapsed().as_secs_f64()
        );
        // A copy can take minutes, and the machine may be reserved since.
        if let Some(why) = slot.declined().filter(|_| !forced) {
            return Err(why.trim().to_string());
        }
    }
    changed(companions).map_err(|e| format!("the companions could not be read: {e}"))
}

/// Hand `path` and its `companions` to `slot`'s supervisor and wait for its
/// answer; a trial's end goes on the board.
fn switch(
    path: PathBuf,
    companions: Vec<Companion>,
    slot: &Slot,
    hand: Hand,
    forced: bool,
) -> Answer {
    // Whatever goes in now is asked for later than the deploy that waits.
    waiting::clear(&slot.waiting);
    let answer = match before_switch(companions, slot, forced) {
        Ok(companions) => hand_over(path, companions, slot, hand, forced),
        Err(why) => Answer {
            status: 409,
            reason: "Conflict",
            body: format!("not switched: the service runs as it did\n{why}\n"),
        },
    };
    if hand == Hand::Trial {
        BOARD.end(&slot.name, answer.status == 200, &answer.body);
    }
    answer
}

/// Ask `slot`'s supervisor to switch, and wait for its answer.
fn hand_over(
    path: PathBuf,
    companions: Vec<Companion>,
    slot: &Slot,
    hand: Hand,
    forced: bool,
) -> Answer {
    let (tx, rx) = mpsc::channel();
    let req = match hand {
        Hand::Trial => Req::Switch {
            path,
            companions,
            forced,
            reply: tx,
        },
        Hand::Accept => Req::Accept {
            path,
            companions,
            forced,
            reply: tx,
        },
    };
    if slot.tx.send(req).is_err() {
        Answer {
            status: 409,
            reason: "Conflict",
            body: "rolled back\nthe service is not running\n".into(),
        }
    } else {
        rx.recv().unwrap_or(Answer {
            status: 409,
            reason: "Conflict",
            body: "rolled back\nno answer\n".into(),
        })
    }
}

/// A request's start line and headers, its target and body, and whether it
/// carries [`guard::FORCE_HEADER`].
struct Request {
    head: String,
    target: String,
    body: String,
    forced: bool,
}

/// The [`Request`] on `stream`. A POST with no `Content-Length` has an empty
/// body — a restart carries none.
fn read_request(stream: &mut TcpStream) -> io::Result<Request> {
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    let header_end = loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the request ended before its headers",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i;
        }
        if buf.len() > 64 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the headers are too long",
            ));
        }
    };
    let header = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut request = header.lines();
    let start = request.next().unwrap_or("");
    let Some(target) = start
        .strip_prefix("POST ")
        .and_then(|rest| rest.split_whitespace().next())
    else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the request is a POST",
        ));
    };
    let target = target.to_string();
    let named = |wanted: &str| {
        header.lines().skip(1).find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case(wanted)
                .then(|| value.trim().to_string())
        })
    };
    let forced = named(guard::FORCE_HEADER).is_some();
    let len = named("content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    // A path is short; a parked queue carries its runs' requests.
    if len > BODY_MAX {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the body is too long",
        ));
    }
    let mut body = buf[header_end + 4..].to_vec();
    while body.len() < len {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(len);
    let body = String::from_utf8(body)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "the body is not utf-8"))?;
    Ok(Request {
        head: header,
        target,
        body,
        forced,
    })
}

/// An answer of `status` whose body is JSON, as keep's local JSON routes give.
fn json_answer(status: u16, body: String) -> Answer {
    let reason = StatusCode::from_u16(status)
        .ok()
        .and_then(|s| s.canonical_reason())
        .unwrap_or("Unknown");
    Answer {
        status,
        reason,
        body,
    }
}

fn write_answer(stream: &mut TcpStream, answer: &Answer) -> io::Result<()> {
    let bytes = answer.body.as_bytes();
    let head = format!(
        "HTTP/1.0 {} {}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        answer.status,
        answer.reason,
        bytes.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use cluster::upgrade::switch::STABLE_DIR;
    use cluster::version::info::{BuildInfo, Opens};
    use cluster_dial::Target;

    use crate::scratch::scratch;

    #[test]
    fn the_shipped_config_joins_the_cluster_as_keep() {
        let cfg: Config = serde_yaml::from_str(include_str!("../keep.yaml")).unwrap();
        let cluster = cfg.cluster.expect("keep.yaml names its gateway");
        assert_eq!(
            cluster.url,
            "https://gateway.tokera.local https://gateway.tokera.com"
        );
        Target::parse(&cluster.url, Some(&cluster.name)).expect("the URLs dial");
        assert_eq!(cluster.name, "tokera.com");
        assert_eq!(cluster.host, "blackworld");
        assert_eq!(cfg.services.len(), 5);
        for (at, exe) in [
            "web.exe",
            "motherd.exe",
            "mcp.exe",
            "battle-cities-server.exe",
            "zenj.exe",
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(cfg.services[at].stable, PathBuf::from(STABLE_DIR).join(exe));
        }
        assert_eq!(cfg.services[3].name, "battlecities");
        // zenj is started by its launcher in the console session, never by keep.
        assert_eq!(cfg.services[4].name, "zenj");
        assert_eq!(cfg.services[4].launched_by.as_deref(), Some("zenj-watch"));
        assert!(cfg.services[..4].iter().all(|s| s.launched_by.is_none()));
        assert!(cfg.services[3].args.windows(2).any(|w| w
            == [
                "--cluster-url",
                "https://gateway.tokera.local https://gateway.tokera.com"
            ]));
        assert_eq!(cfg.guards, ["127.0.0.1:8097"]);
        assert_eq!(cfg.services[0].args, ["--config", "web/web.yaml"]);
        assert_eq!(cfg.services[1].args, ["--config", "motherd/motherd.yaml"]);
        assert_eq!(cfg.services[2].args, ["--config", "mcp/mcp.yaml"]);
        // motherd runs the build agent, whose builds keep holds before it
        // stops it; nothing else does.
        let agents: Vec<Option<&str>> = cfg.services.iter().map(|s| s.agent.as_deref()).collect();
        assert_eq!(agents, [None, Some("192.168.1.2:8081"), None, None]);
    }

    const GAME: &str = r#"
state: keep/state
services:
  - name: game
    stable: keep/stable/server.exe
    cwd: D:/game
    companions:
      sets: keep/stage/game
      files:
        - {from: client.exe, to: keep/stable/client.exe, required: true}
        - {from: packed, to: D:/game/packed}
    copy_first:
      from: D:/game/data
      only: [accounts, chats]
      into: D:/backups
      keep: 5
"#;

    /// **A service's companions and its copy are its config's**, and a name the
    /// config does not know is an error, not a setting quietly left out.
    #[test]
    fn a_service_names_its_companions_and_its_copy() {
        let cfg: Config = serde_yaml::from_str(GAME).unwrap();
        let game = &cfg.services[0];
        let companions = game.companions.as_ref().unwrap();
        let required: Vec<bool> = companions.files.iter().map(|f| f.required).collect();
        assert_eq!(required, [true, false]);
        let copy = game.copy_first.as_ref().unwrap();
        assert_eq!((copy.only.len(), copy.keep), (2, Some(5)));
        assert!(serde_yaml::from_str::<Config>(&GAME.replace("keep: 5", "kept: 5")).is_err());
    }

    /// The game's slot with its folders under `dir`, and what its supervisor
    /// is asked.
    fn game_slot(dir: &Path) -> (Slot, Receiver<Req>) {
        let cfg: Config = serde_yaml::from_str(GAME).unwrap();
        let svc = cfg.services.into_iter().next().unwrap();
        let (tx, rx) = mpsc::channel();
        let slot = Slot {
            name: format!("game-{}", dir.display()),
            file: "server.exe".into(),
            stable: dir.join("stable/server.exe"),
            tx,
            status: None,
            reservation: Arc::new(Reservation::default()),
            trial_log: dir.join("trial.log"),
            companions: svc.companions.map(|c| CompanionsCfg {
                sets: dir.join("sets"),
                ..c
            }),
            copy_first: svc.copy_first.map(|c| CopyCfg {
                from: dir.join("data"),
                into: dir.join("backups"),
                ..c
            }),
            waiting: dir.join("waiting.json"),
        };
        (slot, rx)
    }

    /// **No copy, no switch**: the supervisor is asked nothing, and the trial's
    /// end says that the service runs as it did.
    #[test]
    fn a_service_whose_copy_fails_is_not_switched() {
        let dir = scratch("main");
        let (mut slot, rx) = game_slot(&dir);
        slot.name = "copy-fails".into();
        assert!(begin(&slot, "server.exe", None).is_ok());
        let answer = switch("server.exe".into(), Vec::new(), &slot, Hand::Trial, false);
        assert_eq!(answer.status, 409);
        assert!(
            answer.body.contains("the copy before the switch was not made"),
            "{}",
            answer.body
        );
        assert!(rx.try_recv().is_err(), "the supervisor was asked nothing");
        let last = BOARD.trials(&slot.name).last.unwrap();
        assert!(!last.proven && last.detail.starts_with("not switched"));
        let _ = fs::remove_dir_all(&dir);
    }

    /// Answers as a binary of one commit.
    struct Of(&'static str);

    impl Probe for Of {
        fn build_info(&self, _: &Path) -> Option<BuildInfo> {
            Some(BuildInfo {
                kind: "game".into(),
                count: 1,
                hash: self.0.into(),
                local: String::new(),
                platform: String::new(),
                opens: Opens::default(),
            })
        }
    }

    /// **The client that goes in is the one of the server's commit**; a server
    /// of a commit no client is staged for is refused.
    #[test]
    fn a_server_takes_the_client_of_its_own_commit() {
        let dir = scratch("main");
        let (slot, _rx) = game_slot(&dir);
        let set = dir.join("sets/22e9ecf8d");
        fs::create_dir_all(&set).unwrap();
        fs::write(set.join("client.exe"), b"client").unwrap();
        let server = Path::new("server.exe");
        let fits = companions_for(server, &slot, &Of("22e9ecf8d")).unwrap();
        assert_eq!(fits.len(), 1);
        assert_eq!(fits[0].staged, set.join("client.exe"));
        assert!(companions_for(server, &slot, &Of("4be2fbd5e")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    /// A service its launcher starts takes no companions.
    #[test]
    fn a_launched_service_takes_no_companions() {
        let launched = GAME.replace("    cwd:", "    launched_by: watch\n    cwd:");
        let mut cfg: Config = serde_yaml::from_str(&launched).unwrap();
        let refused = prepare(Path::new("state"), cfg.services.remove(0));
        assert!(refused.is_err());
    }

    /// **The local JSON routes are their own**, apart from a switch's path.
    #[test]
    fn the_local_json_routes_are_named() {
        assert_eq!(route("/trial"), Route::Trial);
        assert_eq!(route("/park"), Route::Park);
        assert_eq!(route("/unpark"), Route::Unpark);
        assert_eq!(route("/park/x"), Route::Unknown);
    }

    #[test]
    fn a_json_answer_carries_its_reason() {
        let a = json_answer(202, "{}".into());
        assert_eq!(
            (a.status, a.reason, a.body.as_str()),
            (202, "Accepted", "{}")
        );
    }

    /// A trial asked for during another is 423, never the 409 of a rollback:
    /// `cluster::upgrade::handoff` reads a 409 as a trial that ran.
    #[test]
    fn a_trial_during_a_trial_is_not_a_rollback() {
        let answer = trial_running("a trial of x is already running".to_string());
        assert_eq!(answer.status, 423);
    }

    /// `/` is a switch, `/<action>/<name>` that action on that service,
    /// `/exit` keep's own exit, and anything else is refused rather than read
    /// as one of them.
    #[test]
    fn a_target_routes_to_its_request() {
        assert_eq!(route("/"), Route::Switch);
        assert_eq!(route("/accept"), Route::Accept);
        assert_eq!(route("/accept/motherd"), Route::Unknown);
        assert_eq!(
            route("/restart/motherd"),
            Route::Service(Action::Restart, "motherd")
        );
        assert_eq!(
            route("/stop/motherd"),
            Route::Service(Action::Stop, "motherd")
        );
        assert_eq!(route("/start/web"), Route::Service(Action::Start, "web"));
        assert_eq!(route("/exit"), Route::Exit);
        assert_eq!(route("/restart/"), Route::Unknown);
        assert_eq!(route("/stop/a/b"), Route::Unknown);
        assert_eq!(route("/exit/now"), Route::Unknown);
        assert_eq!(route("/switch"), Route::Unknown);
        assert_eq!(route(""), Route::Unknown);
    }

    #[test]
    fn the_switch_address_is_loopback() {
        let addr: std::net::SocketAddr = SWITCH_ADDR.parse().unwrap();
        assert!(addr.ip().is_loopback());
        assert_eq!(addr.to_string(), "127.0.0.1:8092");
        let listener = TcpListener::bind(std::net::SocketAddr::from((
            std::net::Ipv4Addr::LOCALHOST,
            0,
        )))
        .unwrap();
        let bound = listener.local_addr().unwrap();
        assert_eq!(bound.ip().to_string(), "127.0.0.1");
    }
}
