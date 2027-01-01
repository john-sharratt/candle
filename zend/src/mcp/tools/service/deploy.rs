//! `service_deploy {service, host?, release?}`: build a service from
//! origin/main on one machine's agent and try it there through keep (`docs/jobs.md` §6). It
//! answers once the build job is accepted, with the deploy's handle,
//! `deploy:<node>:<id>`. The build says it is a deploy of the service, and the
//! agent that runs it asks its own machine's keep for the trial once it has
//! staged the binary, under the deploy's id (`docs/build_agent.md` §7): no
//! task in this member has to live for the trial to be asked for.

use agent::client::Agents;
use agent::overlay::Overlay;
use agent::wire::{ListJob, RunJob};
use axum::http::Method;
use cluster::machines::MachineTable;
use host::machines::machines;
use serde_json::{json, Value};

use super::pending::{self, Ask};
use super::profile::Profile;
use super::{
    guard, keep, keep_build, manifest_of, package_of, repo_of, service_of, KEEP_STATE, SERVICES,
};
use crate::mcp::ops;
use crate::mcp::ops_tools::OpsCall;
use crate::mcp::tools::job::JobHandle;
use crate::mcp::tools::repo_job::{on_host, phase, Handle, NO_AGENTS};
use crate::mcp::tools::{string, Answer, Ctx};

pub const NAME: &str = "service_deploy";

/// The one branch keep tries; each service's repository is [`repo_of`].
const BRANCH: &str = "main";

/// How long a build may run: a first one on a machine compiles the workspace.
const BUILD_TIMEOUT_S: u64 = 3_600;

/// The daemon, and the connector released with it.
const DAEMON: &str = "motherd";
const CONNECTOR: &str = "mcp";

/// Origin's ref a deploy builds.
const MAIN_REF: &str = "refs/heads/main";

/// How many of an agent's newest jobs are read for a deploy under way.
const JOBS_READ: usize = 64;

pub fn definition() -> Value {
    json!({
        "name": NAME,
        "description": "Deploy a service to one machine: build it as origin/main holds it on that machine's \
            build agent, stage the binary, and try it through keep, \
            the supervisor that runs the machine's services. keep starts the new build in place of the \
            installed one and keeps it once it prints that it is serving — within ten minutes, the window \
            restarting while it catches up on replication — and otherwise puts the previous binary back, \
            so a bad build cannot keep a machine down. It is a dev build (`cargo build --profile dev -p \
            <service>`), which is how a change goes live by day; `release: true` builds with `--release`, \
            which the night does. Answers at once with the deploy's handle \
            (`deploy:<node>:<id>`), the machine and the build's phase. Then wait on it with `job_status` — \
            one call that holds until it is proven, rolled back or failed — whose pages are its build's \
            log then its trial's, read with `job_read` and searched with `job_grep`; stop it with \
            `job_cancel`, which rolls a trial back. Read `service_status` first to see what each machine \
            runs. Only \
            origin/main is built: merge and push first. `motherd` is the daemon — models, Zen, npcd; \
            trying it stops every app on that machine for the trial. `web` is the gateway; `mcp` is the \
            connector; `yenbot` is Yen Bots and `battlecities` the Battle Cities game server, each \
            built from its own repository; `zenj` is ZenJ, built from its own workspace in candle's \
            (`zenj/Cargo.toml`) and started in the console session by its launcher, which keep's \
            trial stops it for — refused while rekordbox is open. One machine per call; \
            leave out `host` and it goes to the machine the cluster builds on first (BlackWorld), \
            which is where a motherd deploy belongs: the new motherd joins the cluster as a \
            candidate and the other members take it once it is certified, so they never build it \
            themselves — a build beside a model member pages its memory out. `web` and `mcp` are \
            deployed machine by machine. A motherd trial restarts the build agent, which runs \
            inside motherd, so its build's log is gone once the trial starts; the deploy is still \
            followed through keep. Say on each step where it runs — the machine and the handle — \
            so whoever watches knows. Admins only.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string", "minLength": 1, "maxLength": 32, "description": "The machine to deploy to, by name, as `cluster_status` and `service_status` name it: `BlackWorld`, `WhiteWorld`. Left out: the machine the cluster builds on first (`host/machines.yaml`'s `builds`)."},
                "service": {"type": "string", "enum": SERVICES, "description": "`motherd` (the daemon), `web` (the gateway), `mcp` (the connector), `yenbot` (Yen Bots), `battlecities` (the Battle Cities game server) or `zenj` (ZenJ, on the machine its decks are cabled to)."},
                "release": {"type": "boolean", "description": "true: a release build. Left out or false: a dev build. `zenj` is a release build always. A release asked for while a dev build of the service is under way replaces it."}
            },
            "required": ["service"],
            "additionalProperties": false
        }
    })
}

/// The job that builds `service` from origin/main in `profile` and stages it.
/// The daemon is built with the connector, which is released with it: one build, so the
/// connector [`connector_job`] stages is the daemon's build.
pub fn build_job(service: &'static str, profile: Profile) -> RunJob {
    let package = package_of(service);
    let mut args = vec!["build".to_string()];
    args.extend(profile.args().iter().map(|a| a.to_string()));
    // A service in a workspace of its own is built and staged from it.
    let target = match manifest_of(service) {
        Some(manifest) => {
            args.extend(["--manifest-path".to_string(), manifest.to_string()]);
            manifest
                .rsplit_once('/')
                .map_or_else(|| "target".to_string(), |(dir, _)| format!("{dir}/target"))
        }
        None => "target".to_string(),
    };
    args.extend(["-p".to_string(), package.to_string()]);
    if service == DAEMON {
        args.extend(["-p", CONNECTOR].map(str::to_string));
    }
    RunJob {
        repo: repo_of(service).to_string(),
        branch: BRANCH.to_string(),
        overlay: Overlay::default(),
        program: "cargo".to_string(),
        args,
        timeout_secs: BUILD_TIMEOUT_S,
        stage: Some(format!("{target}/{}/{package}.exe", profile.folder())),
        deploy: Some(service.to_string()),
    }
}

/// The job queued ahead of a daemon's deploy on the same agent: the same build
/// — the daemon and the connector — staging the connector, so the daemon the
/// trial starts finds its release's connector in keep's stage and follows it
/// (`cluster::upgrade::runtime::connector`), and offers it to the members that
/// install the release after it. Its packages are named `--package`, so it is
/// a build, never read as a deploy of its own.
pub fn connector_job(profile: Profile) -> RunJob {
    RunJob {
        args: ["build"]
            .iter()
            .chain(profile.args())
            .chain(&["--package", DAEMON, "--package", CONNECTOR])
            .map(|a| a.to_string())
            .collect(),
        stage: Some(format!("target/{}/{CONNECTOR}.exe", profile.folder())),
        // Staged for the daemon's trial to follow; no trial of its own.
        deploy: None,
        ..build_job(CONNECTOR, profile)
    }
}

/// What a caller does next with deploy `job`.
pub fn next_steps(job: &JobHandle) -> String {
    format!(
        "Next: `job_status {{jobs: [\"{job}\"], wait_s: 240}}` waits for it and says where it is; \
         `job_read {{job: \"{job}\", page: 1}}` reads its output — the build's log, then the \
         trial's; `job_cancel {{job: \"{job}\"}}` stops it."
    )
}

/// The commit origin's `main` holds for `repo`, read through an agent that
/// holds the repository; `None` when origin could not be listed, and the
/// deploy then starts as one always did.
pub async fn origin_tip(agents: &Agents, repo: &str) -> Option<String> {
    let listing = ListJob {
        repo: repo.to_string(),
    };
    match agents.list(listing).await {
        Ok(refs) => refs
            .refs
            .iter()
            .find(|(name, _)| name.as_str() == MAIN_REF)
            .map(|(_, commit)| commit.to_string()),
        Err(e) => {
            tracing::warn!(repo, "deploy: origin could not be listed: {e}");
            None
        }
    }
}

/// What a caller is told of deploy `job` of `service` to `host`, started and at
/// `phase`: the command its build runs, as [`build_job`] makes it.
pub fn started(
    job: &JobHandle,
    service: &'static str,
    profile: Profile,
    host: &str,
    phase: &str,
) -> String {
    let build = build_job(service, profile);
    format!(
        "Started {job}: {service} to {host}, building origin/main with `{} {}` — {phase}. When it \
         has built, keep on {host} tries it: proven once it serves, or rolled back.\n{}",
        build.program,
        build.args.join(" "),
        next_steps(job)
    )
}

/// What a caller asking for a deploy already under way, a build of `profile`,
/// is told.
pub fn already(
    job: &JobHandle,
    service: &str,
    profile: Profile,
    host: &str,
    tip: &str,
) -> String {
    let short = tip.get(..9).unwrap_or(tip);
    format!(
        "{job} is already deploying a {} build of {service} to {host} at origin/main's commit \
         {short}: nothing new was started.\n{}",
        profile.name(),
        next_steps(job)
    )
}

/// What a caller whose deploy took the place of `older`, a build of `profile`
/// under way, is told.
pub fn replacing(older: &JobHandle, profile: Profile) -> String {
    format!(
        "\nIt replaces {older}, a {} build of the service that was under way: that build is \
         cancelled and nothing of it is tried.",
        profile.name()
    )
}

/// The machine a deploy that names none goes to: of the machines with an
/// agent, the one the machine table most prefers to build on
/// (`host/machines.yaml`'s `builds`). A daemon deployed there reaches the
/// others through certification, so they never build it beside the model
/// whose memory a build would page out.
pub fn default_host<'a>(
    table: &MachineTable,
    hosts: impl IntoIterator<Item = &'a str>,
) -> Result<String, String> {
    table
        .first_builder(hosts)
        .map(str::to_string)
        .ok_or_else(|| {
            "no machine with an agent has a build preference in the machine table \
         (`host/machines.yaml`'s `builds`): name the `host` to deploy to"
                .to_string()
        })
}

pub async fn run(call: &OpsCall, args: &Value) -> Answer {
    let service = match string(args, "service").and_then(service_of) {
        Ok(s) => s,
        Err(e) => return Answer::error(e),
    };
    let profile = match Profile::asked(service, args) {
        Ok(p) => p,
        Err(e) => return Answer::error(e),
    };
    let Some(agents) = call.session.agents() else {
        return Answer::error(NO_AGENTS);
    };
    let listed = match agents.listing().await {
        Ok(l) => l,
        Err(e) => return Answer::error(format!("the agents could not be listed: {e}")),
    };
    let host = match args.get("host") {
        None | Some(Value::Null) => {
            match default_host(&machines(), listed.iter().map(|a| a.host.as_str())) {
                Ok(h) => h,
                Err(e) => return Answer::error(e),
            }
        }
        Some(_) => match string(args, "host") {
            Ok(h) => h.to_string(),
            Err(e) => return Answer::error(e),
        },
    };
    if call.worker {
        if let Err(why) = guard::check(call, &host, service).await {
            return Answer::error(why);
        }
    }
    let node = match on_host(&listed, &host) {
        Ok(n) => n,
        Err(e) => {
            return Answer::error(format!("{e}: a deploy builds on the machine it deploys to"))
        }
    };
    let host = listed
        .iter()
        .find(|a| u64::from_str_radix(&a.node, 16) == Ok(node))
        .map_or(host, |a| a.host.clone());
    // The trial is keep's, found again by the deploy it records: a keep that
    // cannot record it is updated before anything is built for it.
    let state = match keep(call, Method::GET, KEEP_STATE, &host, None).await {
        Ok(state) => {
            if let Err(why) = keep_build(&host, &state) {
                return Answer::error(why);
            }
            state
        }
        Err(e) => return Answer::error(format!("{e}: nothing is built for a keep not reached")),
    };
    // One deploy of a commit: asked again for what is already under way here,
    // the answer is that deploy; a build of an older commit gives way, and a
    // dev build to a release.
    let mut replaced = String::new();
    if let Some(tip) = origin_tip(&agents, repo_of(service)).await {
        let at = agents.at(node);
        let jobs = match agents.jobs_of(at, JOBS_READ).await {
            Ok(listed) => listed.jobs,
            Err(e) => {
                tracing::warn!(
                    host,
                    service,
                    "deploy: the agent's jobs could not be read: {e}"
                );
                Vec::new()
            }
        };
        let trying = pending::trying(&state, service);
        match pending::decide(&jobs, service, profile, trying.as_deref(), &tip) {
            Ask::Watch(id, under_way) => {
                let job = JobHandle::Deploy(Handle::new(node, &id));
                return Answer::ok(already(&job, service, under_way, &host, &tip));
            }
            Ask::Replace(id, under_way) => {
                let older = Handle::new(node, &id);
                match agents.cancel(at, &id).await {
                    Ok(_) => {
                        tracing::info!(deploy = %older, host, service, tip, profile = profile.name(), "deploy: replaced");
                        replaced = replacing(&JobHandle::Deploy(older), under_way);
                    }
                    Err(e) => {
                        tracing::warn!(deploy = %older, host, service, "deploy: the older build could not be cancelled: {e}")
                    }
                }
            }
            Ask::Start => {}
        }
    }
    if service == DAEMON {
        if let Err(e) = agents
            .submit(&call.lineage, connector_job(profile), Some(node))
            .await
        {
            return Answer::error(format!(
                "the connector's build could not start on {host}, so the daemon is not deployed \
                 without it: {e}"
            ));
        }
    }
    let (at, view) = match agents
        .submit(&call.lineage, build_job(service, profile), Some(node))
        .await
    {
        Ok(started) => started,
        Err(e) => return Answer::error(format!("the build could not start on {host}: {e}")),
    };
    let node = agents.node_of(at).unwrap_or(node);
    let h = Handle::new(node, &view.id);
    tracing::info!(deploy = %h, host, service, profile = profile.name(), "deploy: building");
    let job = JobHandle::Deploy(h.clone());
    let phase = phase(&view.phase, node);
    Answer::ok(started(&job, service, profile, &host, &phase) + &replaced)
}

pub async fn call(ctx: &Ctx, args: &Value) -> Answer {
    if let Err(e) = ops::admin_only(&ctx.caller, NAME) {
        return Answer::error(e);
    }
    run(&OpsCall::of(ctx), args).await
}

#[cfg(test)]
mod tests {
    use super::super::built_service;
    use super::Profile::{Dev, Release};
    use super::*;

    /// **A dev build is staged from `target/debug`**, and read back as the
    /// deploy it is; the daemon's connector is built with it in its profile.
    #[test]
    fn a_dev_build_is_staged_from_the_dev_folder() {
        let job = build_job("battlecities", Dev);
        assert_eq!(
            job.args,
            ["build", "--profile", "dev", "-p", "battle-cities-server"]
        );
        assert_eq!(
            job.stage.as_deref(),
            Some("target/debug/battle-cities-server.exe")
        );
        let mut command = vec![job.program.clone()];
        command.extend(job.args);
        assert_eq!(built_service(&command), Some("battlecities"));
        let connector = connector_job(Dev);
        assert_eq!(
            connector.args,
            ["build", "--profile", "dev", "--package", "motherd", "--package", "mcp"]
        );
        assert_eq!(connector.stage.as_deref(), Some("target/debug/mcp.exe"));
    }

    /// Whoever asks for a release over a dev build is told what it replaced.
    #[test]
    fn a_replaced_build_is_named() {
        let older = JobHandle::Deploy(Handle::new(0xab, "Dv"));
        assert_eq!(
            replacing(&older, Dev),
            "\nIt replaces deploy:00000000000000ab:Dv, a dev build of the service that was under \
             way: that build is cancelled and nothing of it is tried."
        );
    }

    /// **The build is of main, with nothing laid over it**: anything else
    /// keep would refuse as a local build.
    #[test]
    fn the_job_builds_main_and_stages_the_service() {
        let job = build_job("web", Release);
        assert_eq!((job.repo.as_str(), job.branch.as_str()), ("candle", "main"));
        assert_eq!(job.program, "cargo");
        assert_eq!(job.args, ["build", "--release", "-p", "web"]);
        assert_eq!(job.stage.as_deref(), Some("target/release/web.exe"));
        assert_eq!(job.overlay, Overlay::default());
        // The agent asks keep for the trial itself once the binary is staged.
        assert_eq!(job.deploy.as_deref(), Some("web"));
        let mut command = vec![job.program.clone()];
        command.extend(job.args);
        assert_eq!(built_service(&command), Some("web"));
    }

    /// **Yen Bots is built from its own repository**, on main.
    #[test]
    fn yenbot_is_built_from_its_own_repository() {
        let job = build_job("yenbot", Release);
        assert_eq!((job.repo.as_str(), job.branch.as_str()), ("yenbot", "main"));
        assert_eq!(job.args, ["build", "--release", "-p", "yenbot"]);
        assert_eq!(job.stage.as_deref(), Some("target/release/yenbot.exe"));
    }

    /// **The game server is built from its own repository**, as the package
    /// its workspace names, and staged under that name: the file keep's
    /// `battlecities` service is installed from.
    #[test]
    fn the_game_server_is_built_from_its_own_repository() {
        let job = build_job("battlecities", Release);
        assert_eq!(
            (job.repo.as_str(), job.branch.as_str()),
            ("battle-cities", "main")
        );
        assert_eq!(
            job.args,
            ["build", "--release", "-p", "battle-cities-server"]
        );
        assert_eq!(
            job.stage.as_deref(),
            Some("target/release/battle-cities-server.exe")
        );
        let mut command = vec![job.program.clone()];
        command.extend(job.args);
        assert_eq!(built_service(&command), Some("battlecities"));
    }

    /// **ZenJ is built from its own workspace in candle's repository**, and
    /// staged from that workspace's target: the file keep's `zenj` service is
    /// installed from.
    #[test]
    fn zenj_is_built_from_its_own_workspace() {
        let job = build_job("zenj", Release);
        assert_eq!((job.repo.as_str(), job.branch.as_str()), ("candle", "main"));
        assert_eq!(
            job.args,
            [
                "build",
                "--release",
                "--manifest-path",
                "zenj/Cargo.toml",
                "-p",
                "zenj"
            ]
        );
        assert_eq!(job.stage.as_deref(), Some("zenj/target/release/zenj.exe"));
        assert_eq!(job.deploy.as_deref(), Some("zenj"));
        // The answer names the command the build runs, its workspace included.
        let said = started(
            &JobHandle::Deploy(Handle::new(0xab, "Xe")),
            "zenj",
            Release,
            "BlackWorld",
            "fetching origin",
        );
        assert!(
            said.starts_with(
                "Started deploy:00000000000000ab:Xe: zenj to BlackWorld, building origin/main \
                 with `cargo build --release --manifest-path zenj/Cargo.toml -p zenj` — fetching \
                 origin."
            ),
            "{said}"
        );
        let mut command = vec![job.program.clone()];
        command.extend(job.args);
        assert_eq!(built_service(&command), Some("zenj"));
    }

    /// **The daemon is built with its connector**, and the job ahead of it
    /// stages the connector from that same build without reading as a deploy.
    #[test]
    fn the_daemon_is_built_with_the_connector_it_releases() {
        let daemon = build_job("motherd", Release);
        assert_eq!(
            daemon.args,
            ["build", "--release", "-p", "motherd", "-p", "mcp"]
        );
        assert_eq!(daemon.stage.as_deref(), Some("target/release/motherd.exe"));
        let connector = connector_job(Release);
        assert_eq!(
            connector.args,
            [
                "build",
                "--release",
                "--package",
                "motherd",
                "--package",
                "mcp"
            ]
        );
        assert_eq!(connector.stage.as_deref(), Some("target/release/mcp.exe"));
        assert_eq!(daemon.deploy.as_deref(), Some("motherd"));
        assert_eq!(
            connector.deploy, None,
            "the connector has no trial of its own"
        );
        assert_eq!(
            (connector.repo.as_str(), connector.branch.as_str()),
            ("candle", "main")
        );
        let words = |j: &RunJob| {
            let mut w = vec![j.program.clone()];
            w.extend(j.args.iter().cloned());
            w
        };
        assert_eq!(built_service(&words(&daemon)), Some("motherd"));
        assert_eq!(
            built_service(&words(&connector)),
            None,
            "a build, not a deploy"
        );
    }

    /// **Asked again for a deploy under way, the answer names it** and how to
    /// watch it, and says nothing was started.
    #[test]
    fn a_deploy_already_under_way_is_named_to_whoever_asks_again() {
        let job = JobHandle::Deploy(Handle::new(0xab, "Xe"));
        let said = already(
            &job,
            "battlecities",
            Dev,
            "BlackWorld",
            "a744abc8d1f0c4b7e9a3552f6c1d8e0b9a7f6e5d",
        );
        assert!(said.starts_with(
            "deploy:00000000000000ab:Xe is already deploying a dev build of battlecities to \
             BlackWorld at origin/main's commit a744abc8d: nothing new was started.\n"
        ));
        assert!(
            said.contains(r#"`job_status {jobs: ["deploy:00000000000000ab:Xe"], wait_s: 240}`"#)
        );
    }

    #[test]
    fn the_next_steps_name_the_deploy_and_its_machine() {
        let next = next_steps(&JobHandle::Deploy(Handle::new(0xab, "Xe")));
        assert!(
            next.contains(r#"`job_status {jobs: ["deploy:00000000000000ab:Xe"], wait_s: 240}`"#)
        );
        assert!(next.contains(r#"`job_cancel {job: "deploy:00000000000000ab:Xe"}`"#));
    }

    /// The schema names the services keep runs, so the grammar offers only
    /// them, and the machine before the service.
    #[test]
    fn the_schema_offers_only_the_services_keep_runs() {
        let d = definition();
        assert_eq!(
            d["inputSchema"]["properties"]["service"]["enum"],
            json!(["motherd", "web", "mcp", "yenbot", "battlecities", "zenj"])
        );
        assert_eq!(d["inputSchema"]["required"], json!(["service"]));
        assert!(d["inputSchema"]["properties"]["host"].is_object());
        assert_eq!(d["inputSchema"]["properties"]["release"]["type"], "boolean");
    }

    /// **A deploy that names no machine goes to the first builder** of those
    /// with an agent — the shipped table's BlackWorld — and one with no
    /// builder among them is refused, asking for the machine.
    #[test]
    fn a_deploy_naming_no_machine_goes_to_the_first_builder() {
        assert_eq!(
            default_host(&machines(), ["WhiteWorld", "BlackWorld"]),
            Ok("BlackWorld".to_string())
        );
        assert_eq!(
            default_host(&machines(), ["AlienWorld"]),
            Err(
                "no machine with an agent has a build preference in the machine table \
                 (`host/machines.yaml`'s `builds`): name the `host` to deploy to"
                    .to_string()
            )
        );
    }
}
