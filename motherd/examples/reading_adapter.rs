//! `reading_adapter` — fit the reading adapter of `docs/kv_reading_adapter.md`
//! from a tenant's substrate, READ-ONLY, and test it on held-out draws.
//!
//! Each draw is a projection the tenant makes as its own turns make them, with
//! a reader text read over it. It is prefilled twice — sealed, its sections
//! placed as production places them, and fresh, every token prefilled — and the
//! V of every placed section's tokens is read from both slots at every KV
//! layer. The first `--pairs` draws are fitted on and the next `--held-out`
//! are summed apart; each KV head's fit is solved in closed form, and each
//! rank's share of the held-out displacement it explains is printed.
//!
//! - `zend`: a calibration question, its own file placed as the needle, the
//!   seed's files ahead of it, other files after it up to a random token count,
//!   the needle first or last, under a random tools mode.
//! - `npcd`: a character's conversation, resumed under the mind's projection as
//!   its talk turn resumes it, and one of the lines its turns read.
//!
//! Writes `adapter.safetensors` — `layers.{l}.heads.{h}.lora_A` (`r × d`) and
//! `lora_B` (`d × r`), F32, `v' = v + B·(A·v)` — and `report.json` to `--out`.
//! Nothing is written to the substrate: it is opened read-only and every turn
//! lives in RAM; the repositories are read from the substrate, as the daemon
//! reads them. The model takes the whole card, so stop the daemon first. On
//! WhiteWorld, whose zend works in `D:\prog` and whose npcd keeps its data in
//! `D:\prog\npcd-data`:
//! ```sh
//! cargo run -p motherd --example reading_adapter -- --pairs 200 --held-out 40 \
//!   --out D:\reading_adapter\run1 zend --workspace D:\prog
//! cargo run -p motherd --example reading_adapter -- --pairs 200 --held-out 40 \
//!   --out D:\reading_adapter\run1 npcd --data D:\prog\npcd-data --mind C:\prog\mind
//! ```

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context};
use candle::Device;
use candle_conversation::persistence::SUBSTRATE_DIR;
use candle_conversation::reading_adapter::{Draw, Fitting, ReadingPair, SealedSide};
use clap::{Parser, Subcommand};
use npcd::engine::mind::{reading_projection, talks, Minds};
use npcd::engine::schema::corrupt_turn_policies;
use npcd::mind::files::MindFiles;
use serde_json::json;
use tracing_subscriber::EnvFilter;
use zend::config::DaemonConfig;
use zend::session::sealed_fresh::{Layout, Recurrent, Reseal, SealedFreshReq, Source};
use zend::session::ZendSession;
use zend::substrate_git::open_workspace;
use zend::types::ToolMode;

#[derive(Parser)]
#[command(
    about = "Fit the reading adapter from a tenant's substrate, read-only, and test it held out"
)]
struct Args {
    /// Draws to fit on.
    #[arg(long)]
    pairs: usize,
    /// Draws, apart from those, to test on.
    #[arg(long)]
    held_out: usize,
    /// The adapter's rank.
    #[arg(long, default_value_t = 16)]
    rank: usize,
    /// The ridge, relative to the mean diagonal of each head's `Σ x·xᵀ`.
    #[arg(long, default_value_t = 1e-3)]
    ridge: f64,
    /// The draw's seed.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Where `adapter.safetensors` and `report.json` are written.
    #[arg(long)]
    out: PathBuf,
    #[command(subcommand)]
    tenant: Tenant,
}

#[derive(Subcommand)]
enum Tenant {
    /// zend's knowledge base, under its calibration questions.
    Zend {
        /// zend's working directory, as its daemon's `working_dir`: the folder
        /// holding `workspace.yaml` and `substrate/`, its repositories read
        /// from the substrate.
        #[arg(long)]
        workspace: PathBuf,
        /// The most tokens of other files placed beside a question's own file.
        #[arg(long, default_value_t = 6000)]
        max_after_tokens: usize,
        /// Layers out of service, as the daemon's `--disable-layer`.
        #[arg(long = "disable-layer", default_value = "code_reading")]
        disable_layer: Vec<String>,
    },
    /// npcd's characters, under the lines their conversations read.
    Npcd {
        /// npcd's data folder, holding `substrate/`.
        #[arg(long)]
        data: PathBuf,
        /// The mind's folder, holding `projection.yaml`.
        #[arg(long)]
        mind: PathBuf,
    },
}

/// The `(index, held out)` of each of `wanted` draws from a pool of `pool`,
/// the first `pairs` fitted on.
fn split(draw: &mut Draw, pool: usize, pairs: usize, wanted: usize) -> Vec<(usize, bool)> {
    draw.sample(pool, wanted)
        .into_iter()
        .enumerate()
        .map(|(i, at)| (at, i >= pairs))
        .collect()
}

/// Add one draw's pair to `fitting`, saying how it went; `false` when it
/// failed.
fn added(
    fitting: &mut Fitting,
    i: usize,
    held_out: bool,
    what: &str,
    pair: impl FnOnce(&mut Fitting) -> anyhow::Result<(usize, usize)>,
) -> bool {
    let start = Instant::now();
    let set = if held_out { "held" } else { "fit" };
    match pair(fitting) {
        Ok((sections, rows)) => {
            println!(
                "{set} {i:>4} · {what} · {sections} sections, {rows} rows · {:.1} s",
                start.elapsed().as_secs_f64()
            );
            true
        }
        Err(e) => {
            println!("{set} {i:>4} · {what} · failed: {e:#}");
            false
        }
    }
}

/// `pair` into `fitting`: its placed sections and rows.
fn fit_pair(
    fitting: &mut Fitting,
    pair: &ReadingPair<'_>,
    held_out: bool,
) -> anyhow::Result<(usize, usize)> {
    fitting.add(pair, held_out)?;
    Ok((pair.matched.sealed.len(), pair.matched.rows))
}

/// zend's draws, into `fitting`.
fn zend(
    args: &Args,
    workspace: &Path,
    max_after_tokens: usize,
    disable_layer: &[String],
    fitting: &mut Fitting,
) -> anyhow::Result<serde_json::Value> {
    if !workspace.join(SUBSTRATE_DIR).is_dir() {
        bail!("{} holds no substrate directory", workspace.display());
    }
    let rt = tokio::runtime::Runtime::new()?;
    let _entered = rt.enter();
    // Every repository read from the substrate, as the daemon reads them
    // (`docs/substrate_git.md` §7): a member keeps no checkout beside it.
    let config = DaemonConfig {
        disabled_layers: disable_layer.iter().cloned().collect(),
        read_only_substrate: true,
        ..DaemonConfig::new(open_workspace(workspace)?)
    };
    let session = Arc::new(ZendSession::new(config));
    session.start_loading();
    rt.block_on(session.wait_ready());

    // Every calibration question, with the file it calibrates.
    let review = session
        .calibration_review()
        .context("the model is not loaded")?;
    let pool: Vec<(String, String)> = review
        .calibrations
        .iter()
        .filter(|c| !c.subject.is_empty())
        .flat_map(|c| c.questions.iter().map(|q| (c.subject.clone(), q.clone())))
        .collect();
    let wanted = args.pairs + args.held_out;
    if pool.len() < wanted {
        bail!(
            "the substrate holds {} calibration questions; {wanted} were asked for",
            pool.len()
        );
    }
    let mut draw = Draw::new(args.seed);
    let draws = split(&mut draw, pool.len(), args.pairs, wanted);
    let mut failed = 0;
    for (i, (at, held_out)) in draws.into_iter().enumerate() {
        let (file, question) = &pool[at];
        let tools = ToolMode::ALL[draw.below(ToolMode::ALL.len())];
        let after_tokens = draw.below(max_after_tokens + 1);
        let needle_last = draw.coin();
        let req = SealedFreshReq {
            question: question.clone(),
            file: Some(file.clone()),
            n: 1,
            recurrent: Recurrent::Sealed,
            fresh_recurrent: Recurrent::Fresh,
            fresh_quantize: None,
            fresh_layout: Layout::Spans,
            reseal: Reseal::None,
            reseal_boundary: false,
            fresh_kv: Source::Fresh,
            fresh_index: Source::Fresh,
            tools: Some(tools),
            live_tail: 0,
            anchor_head: 0,
            anchor_tail: 0,
            after_tokens,
            needle_last,
        };
        let what = format!(
            "{file} · tools {} · after {after_tokens} · needle {}",
            tools.id(),
            if needle_last { "last" } else { "first" }
        );
        let ok = added(fitting, i, held_out, &what, |fitting| {
            let half = session.sealed_half(&req)?;
            let pair = half.reading_pair()?;
            fit_pair(fitting, &pair, held_out)
        });
        failed += usize::from(!ok);
    }
    Ok(json!({
        "tenant": "zend",
        "workspace": workspace.display().to_string(),
        "questions": pool.len(),
        "max_after_tokens": max_after_tokens,
        "failed": failed,
    }))
}

/// npcd's draws, into `fitting`.
fn npcd(
    args: &Args,
    data: &Path,
    mind: &Path,
    fitting: &mut Fitting,
) -> anyhow::Result<serde_json::Value> {
    if !data.join(SUBSTRATE_DIR).is_dir() {
        bail!("{} holds no substrate directory", data.display());
    }
    let projected = reading_projection(&MindFiles::folder(mind))?;
    let device = Device::new_cuda(0)?;
    // The model pack, through the host's download, as the daemon loads it.
    let pack = {
        let download = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let (status, _said) = tokio::sync::watch::channel(String::new());
        host::download::ensure_model_pack(&npcd::model::MODEL, &device, &download, &status)?
    };
    let mut builder = npcd::model::MODEL
        .builder()
        .model_path(pack)
        .workspace_path(data)
        .read_only_substrate(true)
        .corrupt_turn_policies(corrupt_turn_policies(&projected.builder));
    let conversation = builder.conversation_config();
    let engine = Arc::new(builder.engine(&device)?);
    let minds = Minds::new(Arc::clone(&engine), conversation);
    minds.set_projection(projected);

    // Every line a character's conversation read.
    let held = talks(&engine);
    let pool: Vec<(usize, usize)> = held
        .iter()
        .enumerate()
        .flat_map(|(t, talk)| (0..talk.lines.len()).map(move |l| (t, l)))
        .collect();
    let wanted = args.pairs + args.held_out;
    if pool.len() < wanted {
        bail!(
            "the substrate holds {} lines over {} conversations; {wanted} were asked for",
            pool.len(),
            held.len()
        );
    }
    let mut draw = Draw::new(args.seed);
    let mut failed = 0;
    for (i, (at, held_out)) in split(&mut draw, pool.len(), args.pairs, wanted)
        .into_iter()
        .enumerate()
    {
        let (t, l) = pool[at];
        let talk = &held[t];
        let what = format!(
            "npc {} · conversation {} · line {l}",
            talk.npc_id, talk.timeline
        );
        let ok = added(fitting, i, held_out, &what, |fitting| {
            let (mut sequence, selection) = minds.reading_talk(talk.timeline, talk.npc_id)?;
            let side = SealedSide::run(&engine, &mut sequence, selection, &talk.lines[l])?;
            let pair = side.pair()?;
            fit_pair(fitting, &pair, held_out)
        });
        failed += usize::from(!ok);
    }
    Ok(json!({
        "tenant": "npcd",
        "data": data.display().to_string(),
        "mind": mind.display().to_string(),
        "conversations": held.len(),
        "lines": pool.len(),
        "failed": failed,
    }))
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
    let args = Args::parse();
    anyhow::ensure!(
        args.pairs > 0 && args.rank > 0,
        "--pairs and --rank must be above zero"
    );
    let mut fitting = Fitting::new();
    let drawn = match &args.tenant {
        Tenant::Zend {
            workspace,
            max_after_tokens,
            disable_layer,
        } => zend(
            &args,
            workspace,
            *max_after_tokens,
            disable_layer,
            &mut fitting,
        )?,
        Tenant::Npcd { data, mind } => npcd(&args, data, mind, &mut fitting)?,
    };
    let report = fitting.report(args.rank, args.ridge)?;
    println!("\n{}", report.table());
    let run = json!({
        "pairs": args.pairs,
        "held_out": args.held_out,
        "rank": args.rank,
        "ridge": args.ridge,
        "seed": args.seed,
        "drawn": drawn,
    });
    report.save(&args.out, &run)?;
    println!("wrote {}", args.out.display());
    Ok(())
}
