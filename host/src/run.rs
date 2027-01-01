//! The one startup path: `host::run([tenant, …])` (`docs/shared_model_host.md`
//! §2, decision 2).
//!
//! `zend`, `npcd` and `motherd` are the same call with different tenants. The
//! host owns, once for the process: the panic hook, the tracing subscriber, the
//! self-heal watchdog, the runtime, the telemetry sampler, the engine slot every
//! tenant takes its engine from, the HTTP server, and the exit.

use std::collections::HashMap;
use std::mem::forget;
use std::mem::replace;
use std::path::{Component, Path, PathBuf};
use std::process::exit;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use candle_conversation::engine_slot::CoreRequests;
use candle_conversation::models::Model;
use candle_conversation::profile::set_gpu_span_period;
use candle_conversation::TenantRank;
use cluster::launch::{LaunchSpec, OneShot};
use cluster::reserve::machine as reservation;
use cluster::reserve::watch::{read_once, watch as watch_guards};
use cluster::upgrade::artifacts::RunProbe;
use cluster::upgrade::handoff::hand_off;
use cluster::upgrade::runtime::{Setup, Upgrader};
use cluster::upgrade::switch::PROOF;
use include_dir::Dir;
use sysinfo::System;
use tokio::runtime::{Builder as RuntimeBuilder, Handle};
use tokio::sync::oneshot;
use web::Roots;

use crate::access::{roles, LocalSignin};
use crate::agent_hold::with_hold;
use crate::blocking_canary::start as start_blocking_canary;
use crate::boot::{router as boot_router, Boot, BootLine};
use crate::cli::HostArgs;
use crate::cluster::in_flight::IN_FLIGHT_WAIT;
use crate::cluster::leave::{drain_and_send, hand_over};
use crate::cluster::readiness::watch_readiness;
use crate::cluster::reserve::step_aside;
use crate::cluster::upgrade::{setup as upgrade_setup, HostInstaller};
use crate::cluster::{standalone_agent, Cluster, Join};
use crate::ctrl_c::accept_ctrl_c;
use crate::endpoints::{declared, routes, Shared};
use crate::guard::{dispatch_table, Routes};
use crate::keep_stop::with_stop;
use crate::logs::LogBus;
use crate::machines::state_expert_pin;
#[cfg(feature = "memory-census")]
use crate::memory_census;
use crate::model::ModelView;
use crate::open_routes::check as check_open_routes;
use crate::process::{abort_on_ctrl_c, init_logging, install_panic_hook, stop_signal};
use crate::ram_census::spawn as spawn_ram_census;
use crate::self_heal::spawn_watchdog;
use crate::server::serve;
use crate::slots::{Seated, Slots, Standing};
use crate::starting::StartLine;
use crate::stopping::{Ending, Stopping};
use crate::syncing::{next_syncing_line, Received};
use crate::telemetry::Telemetry;
use crate::tenant::{Leave, Reports, Stop, Tenant, TenantContext, TenantUi};
use crate::ui::{build_id, COMMON};
use agent::config::AgentConfig;
use agent::jobs::Jobs;
#[cfg(feature = "memory-census")]
use heap_census::{set_thread, Scope};

/// One forward in this many records its GPU spans in a profiling build (see
/// `set_gpu_span_period`). At a decode step of ~35 ms that is a sampled forward
/// every ~0.3 s — dozens per `/v1/profile` window — while the rest run as the
/// release build does.
const GPU_SPAN_PERIOD: u32 = 8;

/// How the process runs, whatever its tenants.
#[derive(Debug, Clone)]
pub struct HostConfig {
    /// The binary's name — its log file is `<binary>.log`, in the process's
    /// state directory ([`HostConfig::state_dir`]).
    pub binary: &'static str,
    /// The binary's version, part of the UI build id.
    pub version: &'static str,
    /// Where it listens, whom it believes, how much it logs.
    pub args: HostArgs,
    /// The tenants' flags that act once and that a self-heal relaunch drops
    /// ([`LaunchSpec::capture`]).
    pub one_shot: &'static [OneShot],
    /// Where the process keeps its own state — its log, the offline marker,
    /// its upgrade record — when that must not move with the tenants chosen;
    /// by default beside the highest-ranked tenant's substrate.
    pub state_dir: Option<PathBuf>,
}

/// Refuse two tenants naming the same substrate directory, before either
/// opens it.
pub fn check_substrates(dirs: &[(&str, PathBuf)]) -> anyhow::Result<()> {
    let mut seen: HashMap<PathBuf, &str> = HashMap::new();
    for (name, dir) in dirs {
        if let Some(other) = seen.insert(resolved(dir), name) {
            anyhow::bail!(
                "{other} and {name} both name the substrate at {} — one substrate takes one \
                 writer; give each tenant its own",
                dir.display()
            );
        }
    }
    Ok(())
}

/// `dir` as one spelling: `.` and `..` folded, then its deepest existing
/// ancestor resolved — so a directory not yet created still compares equal
/// however it is written.
fn resolved(dir: &Path) -> PathBuf {
    let mut folded = PathBuf::new();
    for part in dir.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                folded.pop();
            }
            other => folded.push(other),
        }
    }
    let mut missing = Vec::new();
    let mut at = folded.as_path();
    loop {
        if let Ok(real) = at.canonicalize() {
            return missing.iter().rev().fold(real, |p, name| p.join(name));
        }
        match (at.file_name(), at.parent()) {
            (Some(name), Some(parent)) => {
                missing.push(name.to_owned());
                at = parent;
            }
            _ => return folded,
        }
    }
}

/// One place among a binary's daemons, in rank order.
pub enum Seat {
    /// A daemon this process runs.
    Runs(Box<dyn Tenant>),
    /// A daemon this process leaves out, whose asks of its model's engine
    /// still count — merged at its rank — when a tenant here runs that model,
    /// so the engine the others on it get is the one built beside it
    /// ([`crate::slots`]). Boxed: its model and asks are far larger than a
    /// running tenant's box.
    Stands(Box<Stand>),
}

/// A daemon a process leaves out: its name, its model, and its asks.
pub struct Stand {
    pub name: &'static str,
    pub model: Model,
    pub asks: CoreRequests,
}

impl Seat {
    /// A seat for a daemon this process leaves out.
    pub fn stands(name: &'static str, model: Model, asks: CoreRequests) -> Self {
        Seat::Stands(Box::new(Stand { name, model, asks }))
    }

    /// The app this seat is, and the model it names.
    fn app(&self) -> (&'static str, Model) {
        match self {
            Seat::Runs(tenant) => (tenant.name(), tenant.model()),
            Seat::Stands(s) => (s.name, s.model.clone()),
        }
    }
}

/// Run `tenants` — ranked in the order given — until the process is told to
/// stop, then drain them in reverse and exit. Never returns: the host exits
/// once, after every tenant has stopped, or with status 1 on a failed start.
pub fn run(cfg: HostConfig, tenants: Vec<Box<dyn Tenant>>) -> ! {
    run_seated(cfg, tenants.into_iter().map(Seat::Runs).collect())
}

/// Each of `seats` at the rank its place gives it — a seat left standing keeps
/// its rank, so the ones after it rank as they would beside it — or why not.
fn ranked<T>(seats: Vec<T>) -> Result<Vec<(TenantRank, T)>, String> {
    seats
        .into_iter()
        .enumerate()
        .map(|(i, seat)| {
            TenantRank::nth(i)
                .map(|rank| (rank, seat))
                .ok_or_else(|| format!("at most {} tenants share one engine", TenantRank::MAX))
        })
        .collect()
}

/// [`run`] the daemons `seats` runs, each at its seat's rank, on the engine
/// every seat's asks make.
pub fn run_seated(cfg: HostConfig, seats: Vec<Seat>) -> ! {
    install_panic_hook();
    // As early as possible, before anything could change argv or the working
    // directory: a launch spec captured late might not be this one.
    let launch = match LaunchSpec::capture(cfg.one_shot) {
        Ok(l) => l,
        Err(e) => fail_early(&format!("could not capture the launch: {e}")),
    };
    if let Some(pid) = cfg.args.after_pid {
        cluster::upgrade::os::wait_until_gone(pid);
    }
    // Every app the binary seats, run or left out: what its build says it
    // opens (`build_info`), so the upgrade check holds each app to its model.
    let apps: Vec<(&'static str, Model)> = seats.iter().map(Seat::app).collect();
    let mut tenants: Vec<(TenantRank, Box<dyn Tenant>)> = Vec::new();
    let mut standing: Vec<Standing> = Vec::new();
    for (rank, seat) in ranked(seats).unwrap_or_else(|e| fail_early(&e)) {
        match seat {
            Seat::Runs(tenant) => tenants.push((rank, tenant)),
            Seat::Stands(s) => {
                let Stand { name, model, asks } = *s;
                standing.push(Standing {
                    rank,
                    name,
                    model,
                    asks,
                })
            }
        }
    }
    let Some((_, first)) = tenants.first() else {
        fail_early("no tenants to run");
    };
    // The log, the self-heal restart marker and its attempt count live beside
    // the highest-ranked tenant's substrate, unless the binary names their
    // place — the process's state, in the one directory every run shares.
    let state_dir = cfg
        .state_dir
        .clone()
        .unwrap_or_else(|| first.substrate_dir());
    if let Err(e) = std::fs::create_dir_all(&state_dir) {
        fail_early(&format!("could not make {}: {e}", state_dir.display()));
    }
    let names: Vec<&'static str> = tenants.iter().map(|(_, t)| t.name()).collect();
    let bus = LogBus::new(&names);
    let log_name = format!("{}.log", cfg.binary);
    let resumed = match init_logging(&bus, &names, cfg.args.verbose, &state_dir, &log_name) {
        Ok(r) => r,
        Err(e) => fail_early(&format!("could not start logging: {e:#}")),
    };
    if resumed {
        tracing::error!(
            "=== resumed after a self-heal restart — see the GPU-poisoned error above this \
             line in the preserved log for why =========================================="
        );
    }
    // Before anything dials: a process told the network is down stays down
    // across its restarts (`cluster::offline`).
    let offline = ::cluster::offline::init(&state_dir);
    candle_conversation::set_hub_offline(offline);
    if offline {
        tracing::warn!(
            marker = %state_dir.join(::cluster::offline::MARKER_NAME).display(),
            "starting OFFLINE: no gateway is dialled, nothing is fetched from the internet and \
             only loopback callers are served — the `online` command lifts it"
        );
    }
    // A restart advertises what this card last learned, not nothing
    // (`phase_ring::keep_learned_rates_at`): until it decodes, a member that
    // says nothing is placed by power alone.
    candle_conversation::phase_ring::keep_learned_rates_at(state_dir.join("learned_rates"));
    // A sticky CUDA fault or an unbroken out-of-memory streak kills the
    // context for good; nothing supervises this process, so it relaunches
    // itself (`self_heal.rs`).
    spawn_watchdog(launch.clone(), state_dir.clone(), resumed);
    spawn_ram_census();
    // A no-op without the `profile` feature.
    set_gpu_span_period(GPU_SPAN_PERIOD);

    // What this member upgrades from, and how it installs a build (§3.9).
    let stopping = Arc::new(Stopping::new());
    let installer = HostInstaller::new(Arc::clone(&stopping));
    let upgrade = upgrade_setup(cfg.binary, &apps, &names, &launch, &state_dir, &cfg.args);

    let mut builder = RuntimeBuilder::new_multi_thread();
    builder.enable_all();
    // Every runtime thread — worker and blocking pool alike — makes its blocks
    // in the async scope unless a guard narrows it.
    #[cfg(feature = "memory-census")]
    builder.on_thread_start(|| set_thread(Scope::Async));
    let runtime = match builder.build() {
        Ok(r) => r,
        Err(e) => fail(&format!("could not start the runtime: {e}")),
    };
    let served = runtime.block_on(serve_tenants(
        cfg,
        tenants,
        standing,
        bus,
        stopping,
        Arc::clone(&installer),
        upgrade.clone(),
    ));
    match served {
        Ok(ending) => {
            tracing::info!("stopped");
            let relaunch = |why: &str| match launch.relaunch() {
                Ok(pid) => tracing::warn!(pid, "{why}: started again — exiting"),
                Err(e) => tracing::error!("{why}: the new process did not start: {e}"),
            };
            match ending {
                Ending::Relaunch => relaunch("restart"),
                Ending::Install => match installer.take() {
                    Some(job) => {
                        let log = state_dir.join(&log_name);
                        match hand_off(&launch, &upgrade, &job, Some(log)) {
                            Ok(()) => tracing::warn!("keep is starting the staged build — exiting"),
                            Err(e) => {
                                tracing::error!("the install failed: {e}");
                                relaunch("the install failed")
                            }
                        }
                    }
                    None => relaunch("an install with nothing to install"),
                },
                Ending::Exit => {}
            }
            // Exit rather than fall out of `main`: every tenant drained and
            // flushed its substrate above, and the detached engine threads
            // (scheduler, GPU worker, CUDA context) are not all cleanly
            // joinable, so tearing the runtime down could otherwise hang the
            // process. Nothing durable is lost by exiting now.
            exit(0)
        }
        Err(e) => fail(&format!("{e:#}")),
    }
}

/// Print [`PROOF`] once, after every tenant reports itself proven
/// (`TenantStatus::proven`): the steps that test this build are behind it,
/// whatever reading remains. `start` returns while a model is still loading,
/// and the boot server is already gone, so this is the moment the process has
/// shown it works.
///
/// **Proven, not ready.** The proof is what a supervisor (`keep`) waits on
/// before keeping a build, with a limit. Ready includes reading the workspace,
/// whose length is the data's: after the ingest keys change, priming reads
/// every repository's anchors again, an hour of forwards that says nothing more
/// about the build than the first did — and a build that had loaded, prefilled
/// and calibrated was rolled back for running out of time on it.
///
/// **Until then, each catch-up that receives more prints a syncing line**
/// (`syncing`), which restarts `keep`'s limit: a member that is behind is
/// waited out while its sync keeps arriving, and rolled back once it stalls.
///
/// **The build agent's queue opens with the proof**: keep keeps the build on
/// that line, so a build never starts in a process it could still roll back
/// (`docs/build_agent.md` §8).
fn announce_when_ready(reports: Vec<Arc<dyn Reports>>, agent: Option<Arc<Jobs>>) {
    tokio::spawn(async move {
        let mut synced = vec![Received::default(); reports.len()];
        loop {
            let mut ready = !reports.is_empty();
            for (tenant, report) in reports.iter().enumerate() {
                let status = report.status().await;
                if let Some(line) =
                    next_syncing_line(tenant, status.loading.as_ref(), &mut synced[tenant])
                {
                    eprintln!("{line}");
                }
                ready &= status.proven;
            }
            if ready {
                eprintln!("{PROOF}");
                if let Some(agent) = &agent {
                    agent.open().await;
                }
                // Loaded: the census judges growth from here, not across the
                // load.
                #[cfg(feature = "memory-census")]
                memory_census::loaded();
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
    });
}

async fn serve_tenants(
    cfg: HostConfig,
    tenants: Vec<(TenantRank, Box<dyn Tenant>)>,
    standing: Vec<Standing>,
    bus: Arc<LogBus>,
    stopping: Arc<Stopping>,
    installer: Arc<HostInstaller>,
    upgrade: Setup,
) -> anyhow::Result<Ending> {
    let substrates: Vec<(&str, PathBuf)> = tenants
        .iter()
        .map(|(_, t)| (t.name(), t.substrate_dir()))
        .collect();
    check_substrates(&substrates)?;
    // Before any tenant starts the engine: the expert cache reads it at load
    // to decide whether to start the CPU pool.
    cfg.args.expert_split.apply();
    let listen = cfg.args.listen()?;
    let uis: Vec<(&'static str, TenantUi)> =
        tenants.iter().map(|(_, t)| (t.name(), t.ui())).collect();
    let common = Roots::embedded(&[&COMMON]);
    let local_signin = LocalSignin::new(cfg.args.local_signin.as_deref())?;
    if let Some(email) = &cfg.args.local_signin {
        tracing::warn!(
            email = %email,
            "--local-signin: a loopback caller with no forwarded identity is recognized as \
             this email — ANY other process or account on this machine, and anything that \
             relays remote traffic onto loopback (a tunnel, a proxy on this box), is \
             recognized the same way while this flag is set",
        );
    }

    let seated: Vec<Seated> = tenants
        .iter()
        .map(|(rank, t)| Seated {
            rank: *rank,
            name: t.name(),
            model: t.model(),
        })
        .collect();
    // What the process reports as its model: the highest-ranked tenant's.
    let model = ModelView::of_model(&seated[0].model);
    for t in &seated {
        tracing::info!(
            tenant = t.name,
            model = %t.model.clone().spec().model_filename,
            "starting",
        );
    }
    let telemetry = Telemetry::new(model.clone());
    telemetry.spawn_sampler();
    #[cfg(feature = "memory-census")]
    memory_census::spawn();
    let roles = roles();
    let names: Vec<&'static str> = uis.iter().map(|(n, _)| *n).collect();
    let machine = System::host_name().unwrap_or_else(|| listen.bind.to_string());
    state_expert_pin(&machine);
    // The machine's reservation (`docs/house_modes.md` §4), read before the
    // agent or a tenant starts, so neither starts work under one already
    // standing.
    read_once(&cfg.args.guards, &reservation());
    if let Err(e) = watch_guards(cfg.args.guards.clone(), reservation(), |why| match why {
        Some(why) => tracing::warn!(why, "this machine is reserved: its heavy work steps aside"),
        None => tracing::warn!("this machine's reservation is released"),
    }) {
        tracing::error!("the guards are not watched: {e}");
    }
    let cluster = match cfg.args.cluster(machine.clone())? {
        Some(settings) => {
            tracing::info!(
                clusters = %settings.targets.iter().map(|t| t.url.as_str()).collect::<Vec<_>>().join(", "),
                "joining the cluster as a member",
            );
            // A member upgrades with its group (§3.8–§3.11).
            let upgrader = Upgrader::new(upgrade, installer, Arc::new(RunProbe));
            upgrader.start();
            let cluster = Cluster::new(
                settings,
                &names,
                Arc::clone(&telemetry),
                Handle::current(),
                upgrader,
            )?;
            step_aside(&cluster);
            Some(cluster)
        }
        None => None,
    };
    // The agent: the cluster's in-process one, or — with no cluster — the
    // agent file's checkouts in this process alone. Every tenant reads and
    // writes its repositories through it (`docs/substrate_git.md` §9).
    let agent = match &cluster {
        Some(c) => c.agent().cloned(),
        None => match &cfg.args.agent {
            Some(file) => Some(standalone_agent(&AgentConfig::load(file)?)?),
            None => None,
        },
    };

    let started_at_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let mut content: Vec<&'static Dir<'static>> = uis.iter().map(|(_, ui)| ui.content).collect();
    content.push(&COMMON);
    let build = build_id(&content, cfg.version);

    // Served while the tenants start: a start can be long, and a page reaching
    // a process that answers nothing shows nothing (`crate::boot`).
    let start_lines: Vec<Arc<StartLine>> = names.iter().map(|_| StartLine::new()).collect();
    let boot = Boot::new(
        started_at_ms,
        build.clone(),
        model.clone(),
        cluster.clone(),
        roles.clone(),
        names
            .iter()
            .zip(&start_lines)
            .map(|(n, s)| (*n, BootLine::Starting(Arc::clone(s))))
            .collect(),
    );
    let (end_boot, boot_ended) = oneshot::channel::<()>();
    let boot_server = {
        let (listen, uis, signin) = (listen.clone(), uis.clone(), local_signin.clone());
        let app = boot_router(Arc::clone(&boot), common.clone());
        tokio::spawn(async move {
            serve(&listen, &uis, app, signin, None, async {
                let _ = boot_ended.await;
            })
            .await
        })
    };

    // Every tenant takes its engine from its model's slot: the highest-ranked
    // tenant on that model builds it with every seat's requests merged — a
    // daemon left out still asks, of its own model's engine — and the rest
    // attach their substrates. The plan says, of each daemon left out, whether
    // its asks count.
    let slot = Slots::plan(&seated, standing);
    let mut reports = Vec::new();
    let mut tenant_routes = Vec::new();
    let mut stops: Vec<(&'static str, Stop)> = Vec::new();
    let mut leaves: Vec<(&'static str, Leave)> = Vec::new();
    for ((rank, tenant), starting) in tenants.into_iter().zip(start_lines) {
        let name = tenant.name();
        let ctx = TenantContext {
            engine: slot.source(rank, name, tenant.requires()),
            log: Arc::clone(&bus),
            roles: roles.clone(),
            telemetry: Arc::clone(&telemetry),
            cluster: cluster
                .as_ref()
                .and_then(|c| Join::new(Arc::clone(c), name)),
            stopping: Arc::clone(&stopping),
            agent: agent.clone(),
            starting,
        };
        match tenant.start(ctx).await {
            Ok(started) => {
                boot.started(name, Arc::clone(&started.reports));
                reports.push((name, started.reports));
                tenant_routes.push((name, started.routes));
                leaves.push((name, started.leave));
                stops.push((name, started.stop));
            }
            // The tenants already started are stopped, not left mid-load
            // when the process exits. One still loading waits at the slot
            // for this tenant, and its stop waits for its load, so this one
            // is withdrawn first — without it the stop never returns and the
            // error is never said.
            Err(e) => {
                tracing::error!("{name}: start failed: {e:#}");
                slot.withdraw(name);
                stop_all(stops).await;
                return Err(e.context(format!("{name}: start")));
            }
        }
    }
    // The boot server hands the ports over: it finishes what it is answering
    // and lets go of them before the real server binds.
    let _ = end_boot.send(());
    boot_server
        .await
        .map_err(|e| anyhow::anyhow!("the boot server panicked: {e}"))??;

    if let Some(c) = &cluster {
        // Each app's dispatch table: the host's routes and its tenant's (§5.2).
        let host_routes = declared(roles.clone());
        let mut watched = Vec::new();
        for ((name, r), (_, reports)) in tenant_routes.iter().zip(&reports) {
            let Some(link) = c.link(name) else { continue };
            let mut all = host_routes.clone();
            all.extend(r.declared.iter().cloned());
            match dispatch_table(&all) {
                Ok(table) => link.set_routes(table),
                Err(e) => {
                    stop_all(stops).await;
                    return Err(e.context(format!("{name}: the dispatch table")));
                }
            }
            watched.push((Arc::clone(link), Arc::clone(reports)));
        }
        watch_readiness(watched);
    }

    let proving: Vec<Arc<dyn Reports>> = reports.iter().map(|(_, r)| Arc::clone(r)).collect();
    let shared = Arc::new(Shared {
        started_at_ms,
        build,
        model,
        tenants: reports,
        log: bus,
        telemetry,
        roles,
        cluster: cluster.clone(),
        stopping: Arc::clone(&stopping),
        host: machine,
    });
    let all = match merge_routes(routes(shared, common), tenant_routes) {
        Ok(all) => all,
        Err(e) => {
            stop_all(stops).await;
            return Err(e);
        }
    };
    tracing::info!("routes: {}", all.declared.len());
    for g in &all.declared {
        tracing::debug!("route {g}");
    }

    accept_ctrl_c();
    // A wedged blocking pool runs nothing queued on it while the async routes
    // answer: its canary is what `/v1/status` and the log say it with.
    start_blocking_canary();
    // The boot server has released the ports. The real server is about to
    // accept, and a tenant's `start` returns while its model is still loading.
    // The line `keep` waits for is printed once every tenant reports ready.
    announce_when_ready(proving, agent.clone());
    // keep asks this process to hold its builds before it stops it
    // (`docs/build_agent.md` §5).
    let router = match &agent {
        Some(jobs) => with_hold(all.router, Arc::clone(jobs), listen.bind),
        None => all.router,
    };
    // keep asks it to stop the way `shutdown` does — drain, send what it
    // wrote, exit — before it would kill it (`keep_stop`).
    let router = with_stop(router, Arc::clone(&stopping), listen.bind);
    let served = serve(
        &listen,
        &uis,
        router,
        local_signin,
        cluster.clone(),
        leave(
            Arc::clone(&stopping),
            cluster.clone(),
            agent.clone(),
            leaves,
        ),
    )
    .await;
    if let Some(c) = &cluster {
        // Drained: the gateways route nothing new here, and the turns already
        // running finish over the sockets before those close under them.
        let left = c
            .settle_requests(IN_FLIGHT_WAIT, |n| {
                stopping.set_step("Stopping", format!("finishing {n} requests in flight"));
            })
            .await;
        if left > 0 {
            tracing::warn!(
                left,
                "requests still running after {} s are cut as the sockets close",
                IN_FLIGHT_WAIT.as_secs()
            );
        }
        c.close_all("the member is shutting down");
    }
    stop_all(stops).await;
    served.map(|()| stopping.ending().unwrap_or(Ending::Exit))
}

/// Resolves once the process should stop serving: a Ctrl-C, or a `shutdown`
/// or `restart` command (§12.4). A member first drains and sends what it
/// wrote; the server then finishes the requests in flight.
///
/// **A stop the process was asked for holds its builds first**: a `shutdown`
/// or `restart` command, npcd's relaunch, or an install, before anything stops
/// serving (`docs/build_agent.md` §4). An install already holds them from
/// `install_tick`, and this hold joins it. A Ctrl-C is a person at the console
/// and waits for nothing.
///
/// **A member hands its tenants' live work on before it drains**
/// (`docs/turn_handover.md` §4): a turn still running once the claims go would
/// be cut where it stands, with nothing saying another member may take it.
async fn leave(
    stopping: Arc<Stopping>,
    cluster: Option<Arc<Cluster>>,
    agent: Option<Arc<Jobs>>,
    leaves: Vec<(&'static str, Leave)>,
) {
    let asked = tokio::select! {
        _ = stop_signal() => {
            stopping.ask(Ending::Exit);
            false
        }
        _ = stopping.asked() => true,
    };
    if let (true, Some(jobs)) = (asked, &agent) {
        let held = jobs.hold();
        while !held.drained() {
            stopping.set_step("Waiting for builds", held.waiting_for());
            let _ = tokio::time::timeout(Duration::from_secs(1), held.until_drained()).await;
        }
        // Held until the process exits: the queue waits on keep for the next.
        forget(held);
    }
    abort_on_ctrl_c();
    if let Some(c) = &cluster {
        hand_over(leaves, &stopping).await;
        drain_and_send(c, &stopping).await;
    }
    stopping.set_step("Stopping", "finishing the requests in flight");
}

/// Stop every started tenant in reverse rank: the lowest-ranked first, so the
/// engine's last attachment — the highest-ranked — is the one that stops the
/// scheduler.
async fn stop_all(stops: Vec<(&'static str, Stop)>) {
    for (name, stop) in stops.into_iter().rev() {
        tracing::info!("{name}: stopping");
        stop().await;
        tracing::info!("{name}: stopped");
    }
}

/// The host's shared endpoints and every tenant's own routes, as one router —
/// refused, naming the path and both owners, when two register the same path,
/// and when one is open to everyone that `open_routes` does not list.
pub fn merge_routes(host: Routes, tenants: Vec<(&str, Routes)>) -> anyhow::Result<Routes> {
    let mut all = host;
    let mut owner = String::from("host");
    for (name, r) in tenants {
        let so_far = replace(&mut all, Routes::empty());
        all = so_far.merge(&owner, r, name)?;
        owner = format!("{owner}/{name}");
    }
    check_open_routes(&all.declared)?;
    Ok(all)
}

/// A failed start, once logging is up: say why, and exit.
fn fail(why: &str) -> ! {
    tracing::error!("{why}");
    eprintln!("error: {why}");
    exit(1)
}

/// A failed start before logging exists.
fn fail_early(why: &str) -> ! {
    eprintln!("error: {why}");
    exit(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    use tempfile::TempDir;

    /// **A seat ranks by its place, standing or running**, so npcd beside a
    /// standing zend ranks where it does beside a running one; past
    /// [`TenantRank::MAX`] the start is refused.
    #[test]
    fn seats_rank_by_their_place() {
        let ranks: Vec<usize> = ranked(vec!["zend", "npcd"])
            .unwrap()
            .into_iter()
            .map(|(rank, _)| rank.index())
            .collect();
        assert_eq!(ranks, [0, 1]);
        let err = ranked(vec![(); TenantRank::MAX + 1]).unwrap_err();
        assert!(err.contains("at most"), "{err}");
    }

    /// Two tenants naming one substrate refuse the start, naming both; two
    /// directories are fine — however the same one is spelled.
    #[test]
    fn two_tenants_cannot_share_a_substrate() {
        let tmp = TempDir::new().unwrap();
        let a = tmp.path().join("a");
        let b = tmp.path().join("b");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        assert!(check_substrates(&[("zend", a.clone()), ("npcd", b)]).is_ok());

        let spelled = tmp.path().join("b").join("..").join("a");
        let err = check_substrates(&[("zend", a), ("npcd", spelled)])
            .unwrap_err()
            .to_string();
        assert!(
            err.starts_with("zend and npcd both name the substrate"),
            "{err}"
        );

        // A directory neither has created yet, spelled two ways.
        let fresh = tmp.path().join("fresh").join("substrate");
        let respelled = tmp
            .path()
            .join("nowhere")
            .join("..")
            .join("fresh")
            .join(".")
            .join("substrate");
        assert!(check_substrates(&[("zend", fresh), ("npcd", respelled)]).is_err());
    }
}
