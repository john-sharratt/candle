//! `throughput_tuner` — tune a running member's resident-mode tunables for the
//! best balance of decode, prefill, latency and calibrations, against the work
//! it is doing.
//!
//! The pace the engine runs at is set by many values that act on each other,
//! so they are not swept one at a time to the end of each range. The tuner
//! rotates through the levers ([`lever::levers`]), and at each one tries a
//! small step up and a small step down from where it stands, each read between
//! two baselines at the held values, keeping a step only when it beats their
//! mean by `--margin` — the work under a sweep drifts on its own, and a trial
//! judged against one earlier baseline is judged against the drift. A lever
//! whose steps both fail has its step halved; the tuner stops when every step
//! is at `--min-step`, or after `--rounds`. Each trial lets the card settle for
//! `--settle-s` after the set and then reads the next `--window-s`: the
//! scheduler's phases, the card's VRAM bands and the calibrations committed,
//! scored as their balance ([`score`]).
//!
//! Every reading — baselines, trials and what each kept — is one JSON line in
//! `--log`. The tuner sets resident-mode values only (`mode: resident`), so a
//! card that streams its experts keeps its defaults, and leaves every lever at
//! the best values it found when it ends.
//!
//! ```sh
//! cargo run -p zend --release --example throughput_tuner -- \
//!   --zend http://192.168.1.2:8081 --node 5a001edcba750e15 \
//!   --user <admin sub> --provider google --email <admin email> \
//!   --log docs/results/tuning/calibration.jsonl
//! ```

mod client;
mod grid;
mod lever;
mod score;
mod sweep;

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Context;
use clap::Parser;
use serde_json::{json, Value};

use client::{Identity, Zend};
use lever::{levers, propose, Lever};
use score::{beats_bracketed, calibrations_per_min, owed, reading, Reading};

#[derive(Parser)]
#[command(about = "Tune a running member's resident-mode tunables for throughput")]
struct Cli {
    /// The member's HTTP base, e.g. `http://192.168.1.2:8081`, reached from
    /// the member's own machine.
    #[arg(long)]
    zend: String,
    /// The member's node, 16 hex digits.
    #[arg(long)]
    node: String,
    /// The admin identity the tuning API is called as.
    #[arg(long)]
    user: String,
    #[arg(long)]
    provider: String,
    #[arg(long)]
    email: Option<String>,
    /// Where every reading is written, one JSON line each.
    #[arg(long)]
    log: PathBuf,
    /// Seconds after a set before its window starts.
    #[arg(long, default_value_t = 30)]
    settle_s: u64,
    /// Seconds a reading spans. Calibration's resident and decode counts swing
    /// against each other on a 60–90 s period, so a reading spans several
    /// swings or its phase decides the score.
    #[arg(long, default_value_t = 300)]
    window_s: u64,
    /// The fraction a trial must beat its baseline by to be kept: above the
    /// ±6% two readings of one setting were measured to differ by.
    #[arg(long, default_value_t = 0.04)]
    margin: f64,
    /// The first step, as a fraction of a lever's value.
    #[arg(long, default_value_t = 0.25)]
    step: f64,
    /// The step a lever stops at.
    #[arg(long, default_value_t = 0.03)]
    min_step: f64,
    /// The most rotations through the levers.
    #[arg(long, default_value_t = 12)]
    rounds: usize,
    /// Sweep one tunable instead of tuning the levers: `name=v1,v2,…`, each
    /// value read up the list and back down ([`sweep`]).
    #[arg(long)]
    sweep: Option<String>,
    /// Read every cell of a grid instead of tuning the levers: one
    /// `a+b=v1,v2,…` per axis, each cell read along a serpentine and back
    /// ([`grid`]).
    #[arg(long)]
    grid: Vec<String>,
}

/// A lever's value now, its range and its step.
struct Held {
    lever: Lever,
    value: f64,
    min: f64,
    max: f64,
    step: f64,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// The card's reading over the next window, after it settles.
async fn measure(z: &Zend, cli: &Cli) -> anyhow::Result<Reading> {
    tokio::time::sleep(Duration::from_secs(cli.settle_s)).await;
    let since = now_ms();
    let owed_before = owed(&z.status().await?);
    tokio::time::sleep(Duration::from_secs(cli.window_s)).await;
    let owed_after = owed(&z.status().await?);
    let secs = (now_ms() - since) as f64 / 1000.0;
    let span = cli.window_s + 10;
    let (phases, telemetry) = (z.phases(span).await?, z.telemetry(span).await?);
    Ok(reading(
        &phases,
        &telemetry,
        since,
        calibrations_per_min(owed_before, owed_after, secs),
    ))
}

struct Log {
    file: File,
}

impl Log {
    fn line(&mut self, mut v: Value) -> anyhow::Result<()> {
        v["t_ms"] = json!(now_ms());
        writeln!(self.file, "{v}")?;
        self.file.flush()?;
        println!("{v}");
        Ok(())
    }
}

fn reading_json(r: &Reading) -> Value {
    json!({
        "score": r.score, "slots": r.slots,
        "decode_tok_s": r.decode_tok_s, "prefill_tok_s": r.prefill_tok_s,
        "decode_velocity": r.decode_velocity, "decode_share": r.decode_share,
        "prefill_share": r.prefill_share, "token_gap_ms": r.token_gap_ms,
        "calib_per_min": r.calib_per_min,
        "dec": r.dec, "pre": r.pre, "sessions": r.sessions, "vram": r.vram,
        "projection_share": r.projection_share,
        "batches": r.batching.batches, "reprojections": r.batching.reprojections,
        "largest_batch": r.batching.largest,
        "launches_asked": r.batching.launches_asked, "launches_run": r.batching.launches_run,
    })
}

/// How long a call that found the member down waits before it asks again, and
/// how many times — a restart takes a minute or two, and the run waits it out
/// rather than ending.
const RETRY_WAIT: Duration = Duration::from_secs(30);
const RETRIES: usize = 20;

/// `call`, asked again while it fails, up to [`RETRIES`] times.
async fn retrying<T, F, Fut>(mut call: F) -> anyhow::Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = anyhow::Result<T>>,
{
    let mut tries = 0;
    loop {
        match call().await {
            Ok(v) => return Ok(v),
            Err(e) if tries < RETRIES => {
                tries += 1;
                eprintln!("member not answering ({e:#}); asking again in {RETRY_WAIT:?}");
                tokio::time::sleep(RETRY_WAIT).await;
            }
            Err(e) => return Err(e),
        }
    }
}

/// Set every lever to the value the run holds for it.
async fn apply_all(z: &Zend, levers: &[Held]) -> anyhow::Result<()> {
    for h in levers {
        retrying(|| z.set_resident(h.lever.name, h.value)).await?;
    }
    Ok(())
}

/// The levers as the member holds them now.
async fn held(z: &Zend, cli: &Cli) -> anyhow::Result<Vec<Held>> {
    let listed = z.tunables().await?;
    let by_name: HashMap<&str, &Value> = listed["tunables"]
        .as_array()
        .context("GET /v1/tuning: no tunables")?
        .iter()
        .filter_map(|t| Some((t["name"].as_str()?, t)))
        .collect();
    levers()
        .into_iter()
        .map(|lever| {
            let t = by_name
                .get(lever.name)
                .with_context(|| format!("the member has no tunable {}", lever.name))?;
            Ok(Held {
                value: t["resident"].as_f64().context("no resident value")?,
                min: t["min"].as_f64().context("no min")?,
                max: t["max"].as_f64().context("no max")?,
                step: cli.step,
                lever,
            })
        })
        .collect()
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let z = Zend::new(
        &cli.zend,
        &cli.node,
        Identity {
            user: cli.user.clone(),
            provider: cli.provider.clone(),
            email: cli.email.clone(),
        },
    );
    if let Some(dir) = cli.log.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut log = Log {
        file: OpenOptions::new()
            .create(true)
            .append(true)
            .open(&cli.log)?,
    };
    if let Some(spec) = cli.sweep.as_deref() {
        return sweep::run(&z, &cli, &mut log, spec).await;
    }
    if !cli.grid.is_empty() {
        return grid::run(&z, &cli, &mut log, &cli.grid).await;
    }
    let mut levers = held(&z, &cli).await?;
    log.line(
        json!({"start": levers.iter().map(|h| (h.lever.name, h.value)).collect::<HashMap<_, _>>()}),
    )?;

    // The last baseline read at the values held now, carried into the next
    // trial as its `before`; dropped when a trial is kept, since the held
    // values then changed under it.
    let mut base: Option<Reading> = None;
    for round in 0..cli.rounds {
        let mut moved = false;
        for i in 0..levers.len() {
            if levers[i].step < cli.min_step {
                continue;
            }
            let mut kept = None;
            for up in [true, false] {
                let h = &levers[i];
                let Some(next) = propose(h.value, up, h.step, h.lever.grain, h.min, h.max) else {
                    continue;
                };
                let before = match base.take() {
                    Some(b) => b,
                    None => {
                        // Every value held, set again: a restart of the member
                        // puts each tunable back to its default, and a baseline
                        // read then would measure the defaults under the held
                        // values' names.
                        apply_all(&z, &levers).await?;
                        let b = retrying(|| measure(&z, &cli)).await?;
                        log.line(json!({"round": round, "lever": h.lever.name,
                                        "baseline": h.value, "reading": reading_json(&b)}))?;
                        b
                    }
                };
                retrying(|| z.set_resident(h.lever.name, next)).await?;
                let trial = retrying(|| measure(&z, &cli)).await?;
                // Back to the held values, and read them again: the trial is
                // judged between the two baselines.
                apply_all(&z, &levers).await?;
                let after = retrying(|| measure(&z, &cli)).await?;
                let won = beats_bracketed(trial.score, before.score, after.score, cli.margin);
                log.line(json!({"round": round, "lever": h.lever.name, "trial": next,
                                "step": h.step, "reading": reading_json(&trial),
                                "before": before.score, "after": after.score, "kept": won}))?;
                log.line(
                    json!({"round": round, "lever": h.lever.name, "baseline": h.value,
                                "reading": reading_json(&after)}),
                )?;
                if won {
                    retrying(|| z.set_resident(h.lever.name, next)).await?;
                    kept = Some(next);
                    break;
                }
                base = Some(after);
            }
            let h = &mut levers[i];
            match kept {
                Some(v) => {
                    h.value = v;
                    moved = true;
                }
                None => h.step /= 2.0,
            }
        }
        log.line(json!({"round_done": round,
                        "values": levers.iter().map(|h| (h.lever.name, h.value)).collect::<HashMap<_, _>>(),
                        "steps": levers.iter().map(|h| (h.lever.name, h.step)).collect::<HashMap<_, _>>()}))?;
        if !moved && levers.iter().all(|h| h.step < cli.min_step) {
            break;
        }
    }
    log.line(
        json!({"best": levers.iter().map(|h| (h.lever.name, h.value)).collect::<HashMap<_, _>>()}),
    )?;
    Ok(())
}
