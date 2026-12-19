//! `web` binary — the standalone front door.
//!
//! Two ways to run it, and the flag between them is the whole difference:
//!
//! ```text
//! web                    # gateway: content from disk, APIs forwarded to the daemons
//! web --authoritative    # no daemons at all: APIs answered from the built-in mocks
//! ```
//!
//! The second is what makes the console iterable on a laptop with nothing else
//! running, over real sockets rather than a stubbed `fetch`.

use std::path::{Path, PathBuf};

use clap::Parser;
use cluster::handshake::GroupKey;
use cluster::version::info::{answer_if_asked, Opens, WEB};
use tracing::{Level, Subscriber};
use tracing_subscriber::filter::{filter_fn, FilterExt};
use tracing_subscriber::layer::{Filter, SubscriberExt};
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};
use web::cluster::bearer_key::BearerKey;
use web::daily_log::{DailyLog, DAY_BYTES, KEEP_DAYS};
use web::log_file::RotatingFileLog;
use web::tls::origin_pull;
use web::{Builder, Config};

/// The gateway's log file, written beside its config.
const LOG_NAME: &str = "web.log";

/// The target every request's access line is written at (`guard`).
const ACCESS_TARGET: &str = "web::access";
/// The target the deception's visits are written at, a JSON line each
/// (`guard::deception::session`).
const SESSION_TARGET: &str = "web::session";

/// What the diagnostic outputs — stdout and `web.log` — keep: `level`, or the
/// environment's filter, less the request lines, which go to the access log
/// alone; at a line a request they would rotate `web.log`'s history away
/// within hours.
fn diagnostic<S: Subscriber>(level: &str) -> impl Filter<S> {
    EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| level.into())
        .and(filter_fn(|m| {
            m.target() != ACCESS_TARGET && m.target() != SESSION_TARGET
        }))
}

#[derive(Parser, Debug)]
#[command(name = "web", about = "Static host + API gateway, by domain")]
struct Cli {
    /// Site table (YAML).
    #[arg(short, long, default_value = "web.yaml")]
    config: PathBuf,

    /// Override the bind address from the config.
    #[arg(long)]
    bind: Option<std::net::SocketAddr>,

    /// Answer every API route from the built-in mocks instead of forwarding to
    /// a daemon. Nothing outside this process is contacted.
    #[arg(long)]
    authoritative: bool,

    /// Resolve and print the site table, then exit. The fast way to check a
    /// config edit without restarting anything that is serving.
    #[arg(long)]
    check: bool,

    /// Write a fresh cluster group key to this file, which must not exist,
    /// then exit (`docs/replicated_substrate.md` §13.1). The key is shown
    /// nowhere: copy the file to every gateway and member.
    #[arg(long, value_name = "PATH")]
    new_group_key: Option<PathBuf>,

    /// Write a fresh status key to this file, which must not exist, then exit
    /// (`docs/replicated_substrate.md` §12). Name it in the `cluster:` block's
    /// `status_key_file`, and present its contents as `Authorization: Bearer
    /// <key>` to read `/gateway/status.json` without a session.
    #[arg(long, value_name = "PATH")]
    new_status_key: Option<PathBuf>,

    /// Write a fresh ops key to this file, which must not exist, then exit
    /// (`docs/replicated_substrate.md` §12). Name it in the `cluster:` block's
    /// `ops_key` with the admin it acts as, and present its contents as
    /// `Authorization: Bearer <key>` to run the gateway's commands — an
    /// emergency rollback among them — without a session.
    #[arg(long, value_name = "PATH")]
    new_ops_key: Option<PathBuf>,

    /// Write a fresh origin-pull CA and the client certificate it signed into
    /// this directory, then exit (`tls::origin_pull`). Upload the client
    /// certificate and its key to each zone as its origin-pull certificate,
    /// and name the CA as the TLS file's `origin_pull`.
    #[arg(long, value_name = "DIR")]
    new_origin_pull: Option<PathBuf>,

    #[arg(short, long, action = clap::ArgAction::Count)]
    verbose: u8,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // keep asks a staged build what it is before it trials it.
    answer_if_asked(WEB, Opens::default);
    let cli = Cli::parse();
    // The `cluster` crate runs the gateway's hub, sessions and relays: its
    // warnings — a member's writer stalled, a socket ended and why — are the
    // gateway's own, and a filter naming `web` alone dropped every one of them.
    let level = match cli.verbose {
        0 => "web=info,cluster=info",
        1 => "web=debug,cluster=debug",
        _ => "web=trace,cluster=trace",
    };
    let stdout = tracing_subscriber::fmt::layer()
        .with_target(false)
        .with_filter(diagnostic(level));
    // `web.log` beside the config, for a process that serves: `keep` runs the
    // gateway with its stdout detached, and a gateway that logs only there
    // keeps no record of a failed request at all. A `--check` or a key write
    // opens no file — opening truncates it, and the gateway serving beside
    // the check would lose its log. An unopenable file degrades to stdout.
    let serving = !cli.check
        && cli.new_group_key.is_none()
        && cli.new_status_key.is_none()
        && cli.new_ops_key.is_none()
        && cli.new_origin_pull.is_none();
    let log_dir = cli
        .config
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let to_file = serving
        .then(|| RotatingFileLog::new(log_dir, LOG_NAME))
        .flatten()
        .map(|w| {
            tracing_subscriber::fmt::layer()
                .with_ansi(false)
                .with_target(false)
                .with_writer(w)
                .with_filter(diagnostic(level))
        });
    // The access and security logs, one file a day under `logs/` beside the
    // config, kept thirty days (`daily_log`): every request's line, and every
    // sign-in, consent, token, refused identity and ban. Read by date, so kept
    // by date rather than by size — each day's file at most `DAY_BYTES`, so a
    // flood cannot fill the disk.
    let logs = log_dir.join("logs");
    let daily = |prefix| {
        let log = serving
            .then(|| DailyLog::new(&logs, prefix, KEEP_DAYS, DAY_BYTES))
            .flatten();
        if serving && log.is_none() {
            eprintln!("web: {} is not writable — no {prefix} log", logs.display());
        }
        log
    };
    let access = daily("access").map(|w| {
        tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_target(false)
            .with_writer(w)
            .with_filter(filter_fn(|m| m.target() == ACCESS_TARGET))
    });
    let security = daily("security").map(|w| {
        tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_target(true)
            .with_writer(w)
            .with_filter(filter_fn(|m| {
                *m.level() <= Level::INFO
                    && (m.target().starts_with("web::auth") || m.target() == "web::guard")
            }))
    });
    // The deception's visits: each line the JSON alone, timestamp inside it,
    // so a day's file is read as JSON lines.
    let sessions = daily("sessions").map(|w| {
        tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_target(false)
            .with_level(false)
            .without_time()
            .with_writer(w)
            .with_filter(filter_fn(|m| m.target() == SESSION_TARGET))
    });
    tracing_subscriber::registry()
        .with(stdout)
        .with(to_file)
        .with(access)
        .with(security)
        .with(sessions)
        .init();

    if let Some(path) = &cli.new_group_key {
        GroupKey::create(path)?;
        println!(
            "wrote a new group key to {}: copy it to every gateway and member",
            path.display()
        );
        return Ok(());
    }
    if let Some(path) = &cli.new_status_key {
        BearerKey::create(path)?;
        println!(
            "wrote a new status key to {}: name it as the `cluster:` block's status_key_file, \
             and send its contents as `Authorization: Bearer <key>`",
            path.display()
        );
        return Ok(());
    }
    if let Some(path) = &cli.new_ops_key {
        BearerKey::create(path)?;
        println!(
            "wrote a new ops key to {}: name it as the `cluster:` block's \
             `ops_key: {{file, admin}}`, and send its contents as `Authorization: Bearer <key>`",
            path.display()
        );
        return Ok(());
    }
    if let Some(dir) = &cli.new_origin_pull {
        origin_pull::create(dir)?;
        println!(
            "wrote an origin-pull CA and client certificate to {}: upload {} and {} to each \
             zone as its origin-pull certificate, then name {} as the TLS file's `origin_pull`",
            dir.display(),
            origin_pull::CLIENT_FILE,
            origin_pull::CLIENT_KEY_FILE,
            origin_pull::CA_FILE
        );
        return Ok(());
    }

    let mut cfg = Config::load(&cli.config)?;
    if let Some(bind) = cli.bind {
        cfg.server.bind = bind;
    }

    if cli.check {
        // Resolve sign-in too, and report rather than return: a check that
        // prints "config OK" while the server would refuse to start on an
        // unreadable key file is worse than no check at all. Everything else
        // in the table is still worth printing, so this reports the failure
        // and exits non-zero at the end.
        let auth = cfg
            .auth
            .clone()
            .map(|a| web::auth::Auth::new(a, cfg.roles.clone()).map(|_| ()));
        print_table(&cfg, cli.authoritative, auth.as_ref().map(|r| r.is_ok()));
        // The same for the TLS entrance: what it would ask the CA for, and
        // whether the store it would serve from loads.
        let tls = cfg.server.tls.as_ref().map(|t| {
            let store = web::acme::store::Store::new(&t.acme.store);
            store.load_certs().map(|certs| (t, certs))
        });
        match &tls {
            Some(Ok((t, certs))) => {
                println!(
                    "tls: HTTP/3 + HTTP/2 + HTTP/1.1 on {}, Let's Encrypt, store {}",
                    t.bind,
                    t.acme.store.display()
                );
                for g in web::acme::names::groups(&cfg) {
                    let held = certs.iter().find(|c| c.site == g.site);
                    println!(
                        "  {:<14} {:<60} {}",
                        g.site,
                        g.names.join(", "),
                        match held {
                            Some(c) => format!("held, expires {}", c.not_after),
                            None => "not yet issued".to_string(),
                        }
                    );
                }
            }
            Some(Err(_)) => println!("tls: STORE UNUSABLE, see below"),
            None => match &cfg.server.tls_file {
                Some(p) => println!("tls: not configured — no {}", p.display()),
                None => println!("tls: not configured — no `tls_file:` in this table"),
            },
        }
        if let Some(Err(e)) = auth {
            anyhow::bail!("sign-in is configured but unusable: {e}");
        }
        if let Some(Err(e)) = tls {
            anyhow::bail!("the TLS entrance's store is unusable: {e:#}");
        }
        return Ok(());
    }

    // The guard's ban list, beside the gateway's other secrets: gitignored,
    // and present on every gateway machine (`guard::bans`).
    let ban_file = cfg.base.join("secrets").join("bans.json");
    // Its IP-to-ASN table, beside the config's data, gitignored and fetched by
    // the gateway itself (`guard::asn`).
    let asn_file = cfg.base.join("data").join("ip2asn-combined.tsv.gz");
    // Its day files of the deception's visits, where the `sessions` layer
    // above writes them.
    let session_logs = cfg.base.join("logs");
    // The deception's campaigns — a harvest's every replaying address, and
    // the fingerprints they share — and each actor's token counts, beside the
    // table, gitignored (`guard::deception::campaigns`, `budget`).
    let deception_data = cfg.base.join("data");
    let mut b = Builder::new(cfg)
        .with_auth()?
        .with_cluster()?
        .ban_file(ban_file)
        .asn_file(asn_file)
        .session_logs(session_logs)
        .deception_data(deception_data);
    if cli.authoritative {
        tracing::info!("authoritative: APIs answered from the built-in mocks, nothing forwarded");
        let sites: Vec<String> = b.sites().map(str::to_owned).collect();
        b = b.authoritative();
        for name in sites {
            if let Some(router) = web::mock::for_site(&name) {
                b = b.local_api(&name, router);
            }
        }
    }
    b.serve().await
}

/// `secrets_ok` is `None` when no `auth:` block is configured, else whether
/// its key files actually loaded.
fn print_table(cfg: &Config, authoritative: bool, secrets_ok: Option<bool>) {
    println!(
        "config OK — {} site(s), bind {}{}\nsign-in: {}",
        cfg.sites.len(),
        cfg.server.bind,
        if authoritative { ", authoritative" } else { "" },
        match (&cfg.auth, secrets_ok) {
            (Some(a), ok) => format!(
                "google, cookie on {} ({}, session {}h){}",
                a.cookie_domain,
                if a.google.redirect_uri.starts_with("https://") {
                    "secure cookies"
                } else {
                    "INSECURE cookies — redirect_uri is not https"
                },
                a.session_ttl_hours,
                match ok {
                    Some(true) => " — secrets load",
                    Some(false) => " — SECRETS UNUSABLE, see below",
                    None => "",
                }
            ),
            // Naming the file it looked for and did not find, because "not
            // configured" on its own leaves you guessing whether the path is
            // wrong, the file is missing, or the key is not read from a file
            // at all — three different things to go and check.
            (None, _) => match &cfg.auth_file {
                Some(p) => format!("not configured — no {}", p.display()),
                None => "not configured — no `auth_file:` in this table".to_string(),
            },
        }
    );
    for s in &cfg.sites {
        println!(
            "  {:<10} {:<44} {}{}",
            s.name,
            if s.hosts.is_empty() {
                "*".into()
            } else {
                s.hosts.join(", ")
            },
            s.roots_abs
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(" + "),
            if s.default { "  [default]" } else { "" }
        );
        if let Some(dir) = web::site::papers_dir(s) {
            println!("       {:<10}   papers from {}", "", dir.display());
        }
        // A site this crate is the backend for is already local; a mock only
        // stands in for a daemon.
        let built_in = web::site::built_in(&s.name);
        let mocked = web::mock::for_site(&s.name).is_some();
        for r in &s.api {
            let exact = if r.exact { " (exact)" } else { "" };
            let target = match (&r.upstream, authoritative) {
                _ if built_in => "this process".to_string(),
                (_, true) if mocked => "mock API (in process)".to_string(),
                // Named plainly rather than glossed: --authoritative does not
                // conjure a mock for a site that has none, and a summary that
                // implied otherwise would be the reason someone files a bug.
                (_, true) => format!("NOTHING — no mock for site `{}`", s.name),
                (web::Upstream::Local, _) => "local API".to_string(),
                (web::Upstream::Url(u), _) => u.clone(),
            };
            println!("       {:<10} → {target}{exact}", r.prefix);
        }
    }
}
