//! `reading_adapter` — measure how placed sections read from a tenant's
//! substrate, READ-ONLY: the linear map of `docs/kv_reading_adapter.md` fitted
//! and tested on held-out draws, and the measures and decodes of
//! `docs/kv_placed_unmask.md`.
//!
//! Each draw is a projection the tenant makes as its own turns make them, with
//! a reader text read over it. It is prefilled twice — sealed, its sections
//! placed as production places them, and fresh, every token prefilled — and the
//! K or V (`--side`) of every placed section's tokens is read from both slots
//! at every KV layer. The first `--pairs` draws are fitted on and the next
//! `--held-out` are summed apart, into the linear map's diagnostic report,
//! `report.json`, by rank and by where a placed token sits.
//!
//! - `--patch N` (zend): the patching run of §4 — N draws decoded sealed,
//!   then fresh with its own K/V, the sealed K/V, the sealed V alone and the
//!   sealed K alone, as `patch.json`; with `--pairs 0 --held-out 0` alone.
//! - `--attention N` (zend): N draws measured in attention space
//!   (`reading_adapter::attention`) — the reader's last `--attention-queries`
//!   queries scored against each corrected section's sealed K/V and its fresh
//!   one: score moves by band and place, attention mass, output error — as
//!   `attention.json`; with `--pairs 0 --held-out 0` alone.
//! - `--bias-verify N --offset-fit M` (zend): the class bias end to end — the
//!   class offsets fitted on M draws, installed in the model, and N other
//!   draws decoded on production's sealed path without and with them, through
//!   the attention kernels' class bias, as `bias.json`.
//! - `--runoff N --runoff-fit M` (zend): the run-off of
//!   `docs/kv_placed_unmask.md` §11 — the learned matmul fitted on M draws,
//!   then N others' first-KV-layer K given the stored rows, the full pass's,
//!   the fresh slot's, each `--runoff-window`'s limited prefill and the
//!   matmul's, scored against the full pass row by row and decoded, as
//!   `runoff.json`.
//! - `--offset N` (zend): N of the patching run's draws decoded fresh over
//!   the sealed K/V with each corrected section's shared displacement taken
//!   out of K, V sealed or fresh (`reading_adapter::offset`), as
//!   `offset.json`.
//!
//! - `zend`: any file the knowledge base places as the needle, read under a
//!   question a user asks of a file, the seed's files ahead of it, other files
//!   in a drawn order beside it up to a random token count, the needle first
//!   or last, under a random tools mode (`session::reading_pairs`).
//! - `npcd`: a character's conversation, resumed under the mind's projection as
//!   its talk turn resumes it, and one of the lines its turns read.
//!
//! Nothing is written to the substrate: it is opened read-only and every turn
//! lives in RAM. The model takes the whole card, so stop the daemon first. On
//! WhiteWorld, whose zend works in `D:\prog`:
//! ```sh
//! cargo run --release -p motherd --example reading_adapter -- --pairs 0 --held-out 0 \
//!   --bias-verify 16 --offset-fit 12 --out D:\reading_adapter\bias1 zend \
//!   --workspace D:\prog --agent D:\reading_adapter\agent-readonly.yaml
//! ```

use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context};
use candle::Device;
use candle_conversation::persistence::SUBSTRATE_DIR;
use candle_conversation::reading_adapter::attention::rank::{FIT_ROWS, RANKS};
use candle_conversation::reading_adapter::attention::rope::Rotary;
use candle_conversation::reading_adapter::attention::{measure_pair, ClassOffsets, Offsets, Tally};
use candle_conversation::reading_adapter::class_correct::class_capture;
use candle_conversation::reading_adapter::offset::{offset_capture, Fix, Layers};
use candle_conversation::reading_adapter::rows::gather_rows;
use candle_conversation::reading_adapter::runoff::cache::{
    decode as decode_rows, encode as encode_rows,
};
use candle_conversation::reading_adapter::runoff::cascade_store::decode_map;
use candle_conversation::reading_adapter::runoff::{
    arm_capture, arm_writes, choose_cascade_lambda, choose_lambda, reference_contexts,
    relative_gap, sealed_rows, splice, window_arm, CascadeBasis, CascadeConfig, CascadeFit,
    DrawRows, Fidelity, Form, LearnedFit, SealedRows, Window, CASCADE_RANK,
};
use candle_conversation::reading_adapter::{Draw, Fitting, ReadingPair, SealedSide};
use candle_conversation::KvSide;
use clap::{Parser, Subcommand, ValueEnum};
use host::cluster::standalone_agent_at;
use npcd::engine::mind::{reading_projection, talks, Minds};
use npcd::engine::schema::corrupt_turn_policies;
use npcd::mind::files::MindFiles;
use serde_json::{json, Value};
use tokio::runtime::Runtime;
use tracing_subscriber::EnvFilter;
use zend::config::DaemonConfig;
use zend::session::reading_pairs::{draw_request, needles, RecordedFile, MAX_AFTER_TOKENS};
use zend::session::sealed_fresh::{Recurrent, SealedFreshReq, Side as FreshSide, Source};
use zend::session::sealed_fresh_sweep::common_prefix_chars;
use zend::session::ZendSession;
use zend::substrate_git::open_workspace;

/// The side a run fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Side {
    K,
    V,
}

impl Side {
    fn kv(self) -> KvSide {
        match self {
            Side::K => KvSide::K,
            Side::V => KvSide::V,
        }
    }
}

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
    /// The side fitted.
    #[arg(long, value_enum, default_value_t = Side::V)]
    side: Side,
    /// The linear map's rank, for its report.
    #[arg(long, default_value_t = 16)]
    rank: usize,
    /// The linear map's ridge, relative to the mean diagonal of each head's
    /// `Σ x·xᵀ`.
    #[arg(long, default_value_t = 1e-3)]
    ridge: f64,
    /// The draw's seed.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Tokens each side of a decoded draw decodes.
    #[arg(long, default_value_t = 64)]
    verify_tokens: usize,
    /// Draws the patching run decodes (zend): sealed once, then fresh with
    /// its own K/V, the sealed K/V, the sealed V alone and the sealed K alone.
    /// With `--pairs 0 --held-out 0` nothing is fitted.
    #[arg(long, default_value_t = 0)]
    patch: usize,
    /// A reading cascade to install before any draw (zend), as a calibration
    /// stores it (`runoff::cascade_store`): production's sealed turn then
    /// corrects every reading slot's placed sections by it
    /// (`docs/kv_placed_unmask.md` §12). None installed when absent: the
    /// first KV layer reads as stored.
    #[arg(long)]
    reading_cascade: Option<PathBuf>,
    /// Draws the recurrence run decodes (zend): production's sealed turn, then
    /// fresh over the sealed K/V and over its own, each with the recurrent
    /// state of a fresh prefill of the whole prompt and with production's,
    /// which never ran over the placed files. With `--pairs 0 --held-out 0`
    /// nothing is fitted.
    #[arg(long, default_value_t = 0)]
    recurrence: usize,
    /// Only these of the recurrence run's arms, by name; all of them when
    /// absent.
    #[arg(long, value_delimiter = ',')]
    recurrence_arms: Vec<String>,
    /// The QSA selection budget, in positions, in place of the checkpoint's
    /// own: at or past a prompt's length the selection reads every cell — the
    /// dense control a read lost to the selection is told apart by.
    #[arg(long)]
    qsa_budget: Option<usize>,
    /// Draws measured in attention space (zend): the reader's queries scored
    /// against the corrected sections' sealed K/V and their fresh ones. With
    /// `--pairs 0 --held-out 0` nothing is fitted.
    #[arg(long, default_value_t = 0)]
    attention: usize,
    /// Draws the offset decode decodes (zend): sealed once, then fresh over
    /// the sealed K/V with each corrected section's shared displacement taken
    /// out of K, of K and V, and with the fresh V (`reading_adapter::offset`).
    /// With `--pairs 0 --held-out 0` nothing is fitted.
    #[arg(long, default_value_t = 0)]
    offset: usize,
    /// Only these of the offset decode's draws, by index: the draws the
    /// patching run read sealed and missed.
    #[arg(long, value_delimiter = ',')]
    offset_draws: Vec<usize>,
    /// Draws past the decoded ones the class offsets are fitted on; with it
    /// the offset decode decodes each draw with its sections read less their
    /// classes' fitted means (`reading_adapter::class_correct`), and no other arm.
    #[arg(long, default_value_t = 0)]
    offset_fit: usize,
    /// Draws the class bias is verified on end to end (zend): the class
    /// offsets fitted on `--offset-fit` other draws, installed in the model,
    /// and each draw decoded on production's sealed path without them and
    /// with them, as `bias.json`.
    #[arg(long, default_value_t = 0)]
    bias_verify: usize,
    /// Draws the run-off decodes (zend): each corrected section's
    /// first-KV-layer K given its stored rows, the full pass's, the fresh
    /// slot's, each `--runoff-window`'s limited prefill and the learned
    /// matmul's, scored against the full pass's rows and decoded over
    /// production's recurrence, as `runoff.json`.
    #[arg(long, default_value_t = 0)]
    runoff: usize,
    /// Draws past the decoded ones the learned matmul is fitted on, the last
    /// quarter of them choosing its ridge.
    #[arg(long, default_value_t = 0)]
    runoff_fit: usize,
    /// The limited prefill's windows, each `lookback:rows`.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "64:64,256:256,1024:1024,4096:4096"
    )]
    runoff_window: Vec<Window>,
    /// Only these of the run-off's arms decoded, by name; every arm is scored
    /// row by row either way. All of them when absent.
    #[arg(long, value_delimiter = ',')]
    runoff_decode: Vec<String>,
    /// Where the run-off keeps each draw's rows: a draw whose rows are there
    /// is fitted on without the model.
    #[arg(long)]
    runoff_rows: Option<PathBuf>,
    /// Score the run-off's held-out draws without decoding them, each read
    /// from its kept rows when `--runoff-rows` holds them — no model pass at
    /// all for a draw read before (the windows, which need one, are left out).
    #[arg(long)]
    runoff_fidelity_only: bool,
    /// The reader's last tokens whose queries the attention measure scores.
    #[arg(long, default_value_t = 32)]
    attention_queries: usize,
    /// Draws, ahead of the measured ones, the class offsets are fitted on
    /// (`reading_adapter::attention::class_offset`); the measured draws score
    /// them as the `class_k` and `class_kv` arms, held out.
    #[arg(long, default_value_t = 0)]
    attention_fit: usize,
    /// Where the run's files are written.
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
        /// The agent file naming a checkout of each repository, as the
        /// daemon's `agent:`: zend reaches its repositories through it.
        #[arg(long)]
        agent: PathBuf,
        /// The most tokens of other files placed beside a question's own file.
        #[arg(long, default_value_t = MAX_AFTER_TOKENS)]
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

/// What a run sums its pairs into: the linear map's statistics of one side.
struct Sink {
    side: KvSide,
    fitting: Fitting,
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

/// Add one draw's pair to `sink`, saying how it went; `false` when it failed.
fn added(
    sink: &mut Sink,
    i: usize,
    held_out: bool,
    what: &str,
    pair: impl FnOnce(&mut Sink) -> anyhow::Result<(usize, usize)>,
) -> bool {
    let start = Instant::now();
    let set = if held_out { "held" } else { "fit" };
    match pair(sink) {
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

/// `pair` into `sink` a KV layer at a time: its corrected sections and rows.
fn fit_pair(
    sink: &mut Sink,
    pair: &ReadingPair<'_>,
    held_out: bool,
) -> anyhow::Result<(usize, usize)> {
    let matched = &pair.matched;
    for layer in 0..matched.layers {
        let rows = pair.layer(layer, sink.side)?;
        sink.fitting.add_layer(matched, layer, &rows, held_out)?;
    }
    Ok((matched.sealed.len(), matched.rows))
}

/// zend's session, held past its draws for the verifying ones.
struct ZendRun {
    /// Every engine thread's runtime, kept for as long as the session is.
    rt: Runtime,
    session: Arc<ZendSession>,
    files: Vec<RecordedFile>,
    pool: Vec<usize>,
    /// Pool indices the fit drew from.
    used: HashSet<usize>,
    max_after_tokens: usize,
}

/// What a tenant drew, and what it drew with.
struct Drawn {
    run: Value,
    trunk: [u8; 32],
    zend: Option<ZendRun>,
}

/// zend's draws, into `sink`.
fn zend(
    args: &Args,
    workspace: &Path,
    agent: &Path,
    max_after_tokens: usize,
    disable_layer: &[String],
    sink: &mut Sink,
) -> anyhow::Result<Drawn> {
    if !workspace.join(SUBSTRATE_DIR).is_dir() {
        bail!("{} holds no substrate directory", workspace.display());
    }
    let rt = Runtime::new()?;
    let entered = rt.enter();
    // Every repository read from the substrate, as the daemon reads them
    // (`docs/substrate_git.md` §7): a member keeps no checkout beside it.
    let config = DaemonConfig {
        disabled_layers: disable_layer.iter().cloned().collect(),
        read_only_substrate: true,
        agent: Some(standalone_agent_at(agent)?),
        qsa_selection_budget: args.qsa_budget,
        ..DaemonConfig::new(open_workspace(workspace)?)
    };
    let session = Arc::new(ZendSession::new(config));
    session.start_loading();
    rt.block_on(session.wait_ready());
    if let Some(path) = &args.reading_cascade {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        session.install_reading_cascade(Some(decode_map(&bytes)?))?;
        println!("the reading cascade of {} is installed", path.display());
    }

    // This process runs no ingest pass, so it places only what it restores
    // from the records, as the pass does first: the seed's files once, and
    // each draw's own files before it is read. The whole knowledge base at
    // once holds more than the host has.
    let seed = session.seed_files().context("the model is not loaded")?;
    let seed_restored = session.restore_recorded_files(&seed)?;
    println!(
        "{seed_restored} of the seed's {} files restored",
        seed.len()
    );
    // Every recorded file: a needle is any of them that is a file's text, and
    // its neighbours any of them at all.
    let files = session
        .recorded_files()
        .context("the model is not loaded")?;
    let pool = needles(&files);
    let wanted = args.pairs + args.held_out;
    if pool.len() < wanted {
        bail!(
            "the substrate places {} files; {wanted} were asked for",
            pool.len()
        );
    }
    let mut draw = Draw::new(args.seed);
    let draws = split(&mut draw, pool.len(), args.pairs, wanted);
    let used = draws.iter().map(|&(at, _)| at).collect();
    let mut failed = 0;
    for (i, (at, held_out)) in draws.into_iter().enumerate() {
        let (req, what) = draw_request(&mut draw, &files, pool[at], max_after_tokens);
        let ok = added(sink, i, held_out, &what, |sink| {
            session.draw_pair(&req, |pair| fit_pair(sink, pair, held_out))
        });
        failed += usize::from(!ok);
    }
    let trunk = session.trunk().context("the model is not loaded")?;
    drop(entered);
    Ok(Drawn {
        run: json!({
            "tenant": "zend",
            "workspace": workspace.display().to_string(),
            "files": files.len(),
            "needles": pool.len(),
            "seed_restored": seed_restored,
            "max_after_tokens": max_after_tokens,
            "failed": failed,
        }),
        trunk,
        zend: Some(ZendRun {
            rt,
            session,
            files,
            pool,
            used,
            max_after_tokens,
        }),
    })
}

/// npcd's draws, into `sink`.
fn npcd(args: &Args, data: &Path, mind: &Path, sink: &mut Sink) -> anyhow::Result<Drawn> {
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
        let ok = added(sink, i, held_out, &what, |sink| {
            let (mut sequence, selection) = minds.reading_talk(talk.timeline, talk.npc_id)?;
            let side = SealedSide::run(&engine, &mut sequence, selection, &talk.lines[l])?;
            let pair = side.pair()?;
            fit_pair(sink, &pair, held_out)
        });
        failed += usize::from(!ok);
    }
    Ok(Drawn {
        run: json!({
            "tenant": "npcd",
            "data": data.display().to_string(),
            "mind": mind.display().to_string(),
            "conversations": held.len(),
            "lines": pool.len(),
            "failed": failed,
        }),
        trunk: engine.model_key().trunk,
        zend: None,
    })
}

/// `n` draws the fit did not use, each decoding `tokens`.
fn held_draws(z: &ZendRun, n: usize, tokens: usize, seed: u64) -> Vec<(SealedFreshReq, String)> {
    let mut draw = Draw::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x7e51f);
    let picks: Vec<usize> = draw
        .sample(z.pool.len(), z.pool.len())
        .into_iter()
        .filter(|at| !z.used.contains(at))
        .take(n)
        .collect();
    picks
        .into_iter()
        .map(|at| {
            let (mut req, what) = draw_request(&mut draw, &z.files, z.pool[at], z.max_after_tokens);
            req.n = tokens;
            (req, what)
        })
        .collect()
}

/// Restore the files `req` places.
fn restore(z: &ZendRun, req: &SealedFreshReq) -> anyhow::Result<()> {
    let mut placed = req.after.clone();
    placed.extend(req.file.iter().cloned());
    z.session.restore_recorded_files(&placed)?;
    Ok(())
}

/// The patching run (`docs/kv_reading_adapter.md` §4): `n` draws, each
/// decoded sealed once and then fresh four ways over it — its own K/V, the
/// sealed K/V transplanted, the sealed V under its own K and the sealed K
/// under its own V. A side whose transplant alone reads as the sealed side
/// does carries the damage.
fn patch(z: &ZendRun, n: usize, tokens: usize, seed: u64) -> anyhow::Result<Value> {
    let _entered = z.rt.enter();
    let arms: [(&str, Source, Option<FreshSide>); 4] = [
        ("fresh", Source::Fresh, None),
        ("sealed_kv", Source::Sealed, None),
        ("sealed_v", Source::Sealed, Some(FreshSide::K)),
        ("sealed_k", Source::Sealed, Some(FreshSide::V)),
    ];
    let mut each = Vec::new();
    for (i, (req, what)) in held_draws(z, n, tokens, seed).into_iter().enumerate() {
        let start = Instant::now();
        let got = (|| -> anyhow::Result<Value> {
            restore(z, &req)?;
            let half = z.session.sealed_half(&req)?;
            // The prompt's last pieces prefilled live after the transplant,
            // the fewest that end it on a sealed chunk's end: the sealed slot
            // can hold the last one with the turn's start. Every arm alike.
            let live_tail = half.live_tail()?;
            let mut texts = serde_json::Map::new();
            texts.insert("sealed".into(), json!(half.sealed_text()));
            for (name, kv, keep) in arms {
                let run = half.fresh(&SealedFreshReq {
                    fresh_kv: kv,
                    keep_fresh: keep,
                    live_tail,
                    ..req.clone()
                })?;
                texts.insert(name.into(), json!(run.fresh_text));
            }
            Ok(json!({"draw": i, "what": what, "question": req.question,
                      "live_tail": live_tail, "texts": texts}))
        })();
        match got {
            Ok(v) => {
                let t = &v["texts"];
                let fresh = t["fresh"].as_str().unwrap_or_default();
                let with =
                    |arm: &str| common_prefix_chars(t[arm].as_str().unwrap_or_default(), fresh);
                println!(
                    "patch {i:>3} · {what} · chars agreeing with fresh: sealed {}, sealed K/V {}, \
                     sealed V {}, sealed K {} · {:.1} s",
                    with("sealed"),
                    with("sealed_kv"),
                    with("sealed_v"),
                    with("sealed_k"),
                    start.elapsed().as_secs_f64()
                );
                each.push(v);
            }
            Err(e) => println!("patch {i:>3} · {what} · failed: {e:#}"),
        }
    }
    Ok(json!({"draws": each.len(), "tokens": tokens, "each": each}))
}

/// The recurrence run's arms over production's sealed turn: where the fresh
/// side's K/V comes from, and the recurrent state its turn starts from.
const RECURRENCE_ARMS: [(&str, Source, Recurrent); 4] = [
    ("fresh", Source::Fresh, Recurrent::Fresh),
    ("fresh_kv_prod_rec", Source::Fresh, Recurrent::Sealed),
    ("sealed_kv_fresh_rec", Source::Sealed, Recurrent::Fresh),
    ("sealed_kv_prod_rec", Source::Sealed, Recurrent::Sealed),
];

/// The recurrence run: `n` draws, each decoded on production's sealed path
/// and then fresh over the same prompt in each of [`RECURRENCE_ARMS`] (those
/// named in `only`, or all) — the K/V its own or the sealed slot's
/// transplanted, under the recurrent state of a fresh prefill of the whole
/// prompt or production's (the prompt run without the placed files' members).
/// The transplanted arm under production's recurrence decodes what
/// production's K/V and recurrence read; each arm that takes one of them fresh
/// shows what that one costs. Under `--qsa-budget` past the prompt, every arm
/// reads densely.
fn recurrence(
    z: &ZendRun,
    n: usize,
    only: &[String],
    tokens: usize,
    seed: u64,
) -> anyhow::Result<Value> {
    let _entered = z.rt.enter();
    let mut each = Vec::new();
    for (i, (req, what)) in held_draws(z, n, tokens, seed).into_iter().enumerate() {
        let start = Instant::now();
        let got = (|| -> anyhow::Result<Value> {
            restore(z, &req)?;
            let half = z.session.sealed_half(&req)?;
            let live_tail = half.live_tail()?;
            let mut texts = serde_json::Map::new();
            texts.insert("sealed".into(), json!(half.sealed_text()));
            let arms = RECURRENCE_ARMS
                .iter()
                .filter(|(name, ..)| only.is_empty() || only.iter().any(|o| o == name));
            for &(name, kv, rec) in arms {
                let run = half.fresh(&SealedFreshReq {
                    fresh_kv: kv,
                    fresh_recurrent: rec,
                    live_tail: if kv == Source::Sealed { live_tail } else { 0 },
                    ..req.clone()
                })?;
                texts.insert(name.into(), json!(run.fresh_text));
            }
            Ok(json!({"draw": i, "what": what, "question": req.question,
                      "live_tail": live_tail, "texts": texts}))
        })();
        match got {
            Ok(v) => {
                println!(
                    "recurrence {i:>3} · {what} · {:.1} s",
                    start.elapsed().as_secs_f64()
                );
                if let Some(texts) = v["texts"].as_object() {
                    for (arm, text) in texts {
                        let text: String = text
                            .as_str()
                            .unwrap_or_default()
                            .chars()
                            .take(OFFSET_SHOWN)
                            .collect();
                        println!("recurrence {i:>3} {arm:<20} {}", text.replace('\n', " ⏎ "));
                    }
                }
                each.push(v);
            }
            Err(e) => println!("recurrence {i:>3} · {what} · failed: {e:#}"),
        }
    }
    Ok(json!({"draws": each.len(), "tokens": tokens, "each": each}))
}

/// Which of a pair's corrected sections hold `file`: those whose text opens
/// naming it.
fn needle_marks(heads: &[String], file: &str) -> Vec<bool> {
    heads.iter().map(|h| h.contains(file)).collect()
}

/// The measures the attention run prints a draw by, averaged over its KV
/// layers.
const ATTENTION_LINE: [&str; 11] = [
    "logmass.placed.delta",
    "logmass.needle.delta",
    "ds.vs_fresh.slope",
    "ds.vs_fresh.within_slope",
    "ds.section.needle.mu",
    "ds.section.needle.sigma",
    "ds.section.other.mu",
    "ds.section.other.sigma",
    "out.rel.k",
    "out.rel.v",
    "out.rel.kv",
];

/// The share of `tag`'s displacement energy the offset and the top
/// directions hold (`reading_adapter::attention::rank`), each section's own
/// and — `rest` — its later rows' under its first rows' directions.
fn rank_line(t: &Tally, tag: &str, rest: bool) -> String {
    let at = if rest { ".rest" } else { "" };
    let Some(total) = t.mean(&format!("rank.{tag}{at}.total")) else {
        return "-".to_string();
    };
    std::iter::once(0)
        .chain(RANKS)
        .filter_map(|r| {
            t.mean(&format!("rank.{tag}{at}.r{r}"))
                .map(|x| format!("{r}: {:.0}%", 100.0 * x / total))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The arms of placed K the attention run summarises
/// (`reading_adapter::attention::arms`).
const ATTENTION_ARMS: [&str; 10] = [
    "sealed",
    "oracle_common",
    "oracle_flat_common",
    "oracle_flat",
    "oracle_head",
    "recentre",
    "recentre_half",
    "recentre_flat",
    "class_k",
    "class_kv",
];

/// The attention measure (`docs/kv_reading_adapter.md` §5.4): `n` draws the
/// fit did not use, each prefilled sealed and fresh as a fit's pair is, and
/// its reader's last `queries` queries scored against the corrected sections'
/// sealed K/V and their fresh ones, every KV layer.
fn attention(
    z: &ZendRun,
    n: usize,
    fit: usize,
    queries: usize,
    seed: u64,
) -> anyhow::Result<Value> {
    let _entered = z.rt.enter();
    let mut all = Tally::default();
    let mut by_layer: Vec<Tally> = Vec::new();
    let mut rows_by_layer: Vec<Tally> = Vec::new();
    let mut each = Vec::new();
    let mut fitted = ClassOffsets::default();
    for (i, (mut req, what)) in held_draws(z, fit + n, 1, seed).into_iter().enumerate() {
        req.n = 1;
        let start = Instant::now();
        let file = req.file.clone().unwrap_or_default();
        if i < fit {
            // A fitting draw: its rows' displacements into the class offsets.
            let got = z.session.draw_pair(&req, |pair| {
                let marks = needle_marks(&pair.matched.heads, &file);
                measure_pair(pair, &marks, 0, &mut Offsets::Fit(&mut fitted))?;
                Ok(pair.matched.rows)
            });
            match got {
                Ok(rows) => println!(
                    "attention fit {i:>3} · {what} · {rows} rows · {:.1} s",
                    start.elapsed().as_secs_f64()
                ),
                Err(e) => println!("attention fit {i:>3} · {what} · failed: {e:#}"),
            }
            continue;
        }
        let mut offsets = if fit > 0 {
            Offsets::Apply(&fitted)
        } else {
            Offsets::None
        };
        let got = z.session.draw_pair(&req, |pair| {
            let marks = needle_marks(&pair.matched.heads, &file);
            let m = measure_pair(pair, &marks, queries, &mut offsets)?;
            Ok((m, marks, pair.matched.rows))
        });
        match got {
            Ok((m, marks, rows)) => {
                let mut draw = Tally::default();
                for (l, (q, r)) in m.queries.iter().zip(&m.rows).enumerate() {
                    draw.merge(q);
                    if by_layer.len() <= l {
                        by_layer.push(Tally::default());
                        rows_by_layer.push(Tally::default());
                    }
                    by_layer[l].merge(q);
                    rows_by_layer[l].merge(r);
                }
                all.merge(&draw);
                let line: Vec<String> = ATTENTION_LINE
                    .iter()
                    .map(|k| match draw.mean(k) {
                        Some(x) => format!("{k} {x:+.3}"),
                        None => format!("{k} -"),
                    })
                    .collect();
                println!(
                    "attention {i:>3} · {what} · {} needle sections of {}, {rows} rows, {} queries \
                     · {} · {:.1} s",
                    marks.iter().filter(|&&b| b).count(),
                    marks.len(),
                    m.reader,
                    line.join(", "),
                    start.elapsed().as_secs_f64()
                );
                let arms: Vec<String> = ATTENTION_ARMS
                    .iter()
                    .filter_map(|a| {
                        draw.mean(&format!("arm.{a}.logmass.needle"))
                            .map(|x| format!("{a} {x:+.3}"))
                    })
                    .collect();
                println!("arms {i:>3} · needle log mass · {}", arms.join(", "));
                let mut rows_draw = Tally::default();
                for r in &m.rows {
                    rows_draw.merge(r);
                }
                for tag in ["k_flat", "v"] {
                    println!(
                        "rank {i:>3} {tag:<6} own rows · {} · later rows from the first {FIT_ROWS} · {}",
                        rank_line(&rows_draw, tag, false),
                        rank_line(&rows_draw, tag, true)
                    );
                }
                each.push(json!({"draw": i, "what": what, "question": req.question,
                                 "needle_sections": marks, "rows": rows,
                                 "measure": draw.to_json()}));
            }
            Err(e) => println!("attention {i:>3} · {what} · failed: {e:#}"),
        }
    }
    println!("\nattention over {} draws, by KV layer:", each.len());
    for (l, t) in by_layer.iter().enumerate() {
        let line: Vec<String> = ATTENTION_LINE
            .iter()
            .filter_map(|k| t.mean(k).map(|x| format!("{k} {x:+.3}")))
            .collect();
        println!("layer {l:>2} · {}", line.join(", "));
    }
    let mut rows_all = Tally::default();
    for r in &rows_by_layer {
        rows_all.merge(r);
    }
    println!("\ndirections of each section's displacement, over every draw and layer:");
    for tag in ["k_flat", "v"] {
        println!(
            "{tag:<6} own rows · {} · later rows from the first {FIT_ROWS} · {}",
            rank_line(&rows_all, tag, false),
            rank_line(&rows_all, tag, true)
        );
    }
    println!("\neach arm of placed K, over every draw and layer:");
    for arm in ATTENTION_ARMS {
        let at = |what: &str| {
            all.mean(&format!("arm.{arm}.{what}"))
                .map_or("-".to_string(), |x| format!("{x:+.3}"))
        };
        println!(
            "{arm:<20} needle log mass {}, others {} · output error K {}, K+V {}",
            at("logmass.needle"),
            at("logmass.other"),
            at("out.rel.k"),
            at("out.rel.kv")
        );
    }
    Ok(json!({
        "draws": each.len(),
        "queries": queries,
        "all": all.to_json(),
        "layers": by_layer.iter().map(Tally::to_json).collect::<Vec<_>>(),
        "rows": rows_by_layer.iter().map(Tally::to_json).collect::<Vec<_>>(),
        "each": each,
    }))
}

/// The class offsets fitted on `draws` from the `from`-th on, each prefilled
/// sealed and fresh as a fit's pair is (`attention::class_offset`); and the
/// model's rotary pairs and base, read on the way.
fn fit_offsets(
    z: &ZendRun,
    draws: &[(SealedFreshReq, String)],
    from: usize,
) -> anyhow::Result<(ClassOffsets, Option<(usize, f32)>)> {
    let mut fitted = ClassOffsets::default();
    let mut rotary = None;
    for (i, (req, what)) in draws.iter().enumerate().skip(from) {
        let req = SealedFreshReq {
            n: 1,
            ..req.clone()
        };
        let start = Instant::now();
        let file = req.file.clone().unwrap_or_default();
        let got = z.session.draw_pair(&req, |pair| {
            rotary = pair.engine().rotary();
            let marks = needle_marks(&pair.matched.heads, &file);
            measure_pair(pair, &marks, 0, &mut Offsets::Fit(&mut fitted))?;
            Ok(pair.matched.rows)
        });
        match got {
            Ok(rows) => println!(
                "offset fit {i:>3} · {what} · {rows} rows · {:.1} s",
                start.elapsed().as_secs_f64()
            ),
            Err(e) => println!("offset fit {i:>3} · {what} · failed: {e:#}"),
        }
    }
    Ok((fitted, rotary))
}

/// The class bias end to end (`docs/kv_placed_unmask_theory.md` §4): the
/// class offsets fitted on `fit` draws, installed in the model, and `n` other
/// draws decoded on production's sealed path twice — the offsets removed, then
/// installed — so every placed section is read through the attention kernels'
/// class bias. Held out: no decoded draw is fitted on.
fn bias_verify(
    z: &ZendRun,
    n: usize,
    fit: usize,
    tokens: usize,
    seed: u64,
) -> anyhow::Result<Value> {
    let _entered = z.rt.enter();
    anyhow::ensure!(fit > 0, "the class bias needs offsets fitted: --offset-fit");
    let draws = held_draws(z, n + fit, tokens, seed);
    let (fitted, rotary) = fit_offsets(z, &draws, n)?;
    let (pairs, theta) = rotary.context("no fitting draw read the model's rotary base")?;
    let (layers, heads, d) = fitted.shape().context("no fitting draw added a row")?;
    let host = fitted.host(&Rotary::new(pairs, theta, d)?, layers, heads);
    let mut each = Vec::new();
    for (i, (req, what)) in draws.into_iter().enumerate().take(n) {
        let start = Instant::now();
        let got = (|| -> anyhow::Result<Value> {
            restore(z, &req)?;
            z.session.install_reading_offsets(None)?;
            let base = z.session.sealed_half(&req)?.sealed_text();
            z.session.install_reading_offsets(Some(host.clone()))?;
            let biased = z.session.sealed_half(&req);
            z.session.install_reading_offsets(None)?;
            let biased = biased?.sealed_text();
            Ok(json!({"draw": i, "what": what, "question": req.question,
                      "texts": {"sealed": base, "class_bias": biased}}))
        })();
        match got {
            Ok(v) => {
                println!(
                    "bias {i:>3} · {what} · {:.1} s",
                    start.elapsed().as_secs_f64()
                );
                for arm in ["sealed", "class_bias"] {
                    let text: String = v["texts"][arm]
                        .as_str()
                        .unwrap_or_default()
                        .chars()
                        .take(OFFSET_SHOWN)
                        .collect();
                    println!("bias {i:>3} {arm:<11} {}", text.replace('\n', " ⏎ "));
                }
                each.push(v);
            }
            Err(e) => println!("bias {i:>3} · {what} · failed: {e:#}"),
        }
    }
    Ok(json!({"draws": each.len(), "tokens": tokens, "fit": fit, "each": each}))
}

/// The offset decode's arms over the sealed K/V: what each corrected
/// section's K and V are given (`reading_adapter::offset`).
const OFFSET_ARMS: [(&str, Fix, Fix, Layers); 6] = [
    ("k_flat_v_sealed", Fix::FreshFlat, Fix::Sealed, Layers::All),
    ("k_r32_v_fresh", Fix::FlatRank(32), Fix::Fresh, Layers::All),
    (
        "k_r32_v_sealed",
        Fix::FlatRank(32),
        Fix::Sealed,
        Layers::All,
    ),
    (
        "k_flat_layer0",
        Fix::FreshFlat,
        Fix::Sealed,
        Layers::Only(0),
    ),
    ("kv_layer0", Fix::Fresh, Fix::Fresh, Layers::Only(0)),
    ("kv_layers1up", Fix::Fresh, Fix::Fresh, Layers::From(1)),
];

/// Characters of each arm's text the offset decode prints a draw by.
const OFFSET_SHOWN: usize = 160;

/// The offset decode (`docs/kv_reading_adapter.md` §5.4): `n` draws the fit
/// did not use, each decoded fresh over the sealed K/V with its corrected
/// sections given each of [`OFFSET_ARMS`] — the shared displacement taken
/// out of K, read from the same prompt prefilled fresh, with V sealed or its
/// fresh rows. The draws are the patching run's (`--patch`, the same seed),
/// whose fresh and sealed texts they are read against.
fn offset_decode(
    z: &ZendRun,
    n: usize,
    only: &[usize],
    fit: usize,
    tokens: usize,
    seed: u64,
) -> anyhow::Result<Value> {
    let _entered = z.rt.enter();
    let mut each = Vec::new();
    let reach = only.iter().max().map_or(n, |&m| n.max(m + 1));
    let draws = held_draws(z, reach + fit, tokens, seed);
    // The class offsets, fitted on the draws past the decoded ones: with them
    // the decode reads its sections less their classes' means, and nothing else.
    let (fitted, _) = fit_offsets(z, &draws, reach)?;
    for (i, (req, what)) in draws
        .into_iter()
        .enumerate()
        .take(reach)
        .filter(|(i, _)| only.is_empty() || only.contains(i))
    {
        let start = Instant::now();
        let got = (|| -> anyhow::Result<Value> {
            restore(z, &req)?;
            // The sealed side decodes one token, so its slot is described
            // laid out piece by piece; every arm decodes `tokens` over it.
            let half = z.session.sealed_half(&SealedFreshReq {
                n: 1,
                ..req.clone()
            })?;
            let engine = half.engine();
            let live_tail = half.live_tail()?;
            let pair = half.reading_pair()?;
            let (sealed_cap, fresh_cap) = pair.captures();
            let transplanted = SealedFreshReq {
                fresh_kv: Source::Sealed,
                live_tail,
                ..req.clone()
            };
            let mut texts = serde_json::Map::new();
            let mut refused = 0;
            if fit > 0 {
                // The sealed K/V as it is, then read less the class means of
                // K alone (what the decode kernel's class bias applies) and of
                // K and V.
                texts.insert(
                    "sealed".into(),
                    json!(half.fresh(&transplanted)?.fresh_text),
                );
                for (name, sides) in [
                    ("class_k", &[KvSide::K][..]),
                    ("class_kv", &[KvSide::K, KvSide::V][..]),
                ] {
                    let (fork, r) =
                        class_capture(engine, sealed_cap, &pair.matched, &fitted, sides)?;
                    refused += r;
                    let run = half.fresh_from(&transplanted, fork);
                    engine.release_capture(fork);
                    texts.insert(name.into(), json!(run?.fresh_text));
                }
            } else {
                for (name, k, v, layers) in OFFSET_ARMS {
                    let (fork, r) =
                        offset_capture(engine, sealed_cap, fresh_cap, &pair.matched, k, v, layers)?;
                    refused += r;
                    let run = half.fresh_from(&transplanted, fork);
                    engine.release_capture(fork);
                    texts.insert(name.into(), json!(run?.fresh_text));
                }
            }
            Ok(
                json!({"draw": i, "what": what, "question": req.question, "live_tail": live_tail,
                      "corrected_rows": pair.matched.rows, "refused_writes": refused,
                      "texts": texts}),
            )
        })();
        match got {
            Ok(v) => {
                println!(
                    "offset {i:>3} · {what} · {} writes refused · {:.1} s",
                    v["refused_writes"],
                    start.elapsed().as_secs_f64()
                );
                if let Some(texts) = v["texts"].as_object() {
                    for (arm, text) in texts {
                        let text: String = text
                            .as_str()
                            .unwrap_or_default()
                            .chars()
                            .take(OFFSET_SHOWN)
                            .collect();
                        println!("offset {i:>3} {arm:<17} {}", text.replace('\n', " ⏎ "));
                    }
                }
                each.push(v);
            }
            Err(e) => println!("offset {i:>3} · {what} · failed: {e:#}"),
        }
    }
    Ok(json!({"draws": each.len(), "tokens": tokens, "each": each}))
}

/// The ridges the learned matmul's validation draws choose among.
const RUNOFF_RIDGES: [f64; 5] = [1e-4, 1e-3, 1e-2, 1e-1, 1.0];

/// One draw's rows per arm: per corrected section, per head `[row·d]`.
type ArmRows = Vec<Vec<Vec<f32>>>;

/// Where draw `i` of `seed`'s run-off keeps its rows in `dir`: named by the
/// draw, its file and its question, so another draw never reads them.
fn rows_path(dir: &Path, seed: u64, i: usize, req: &SealedFreshReq, what: &str) -> PathBuf {
    let mut h = DefaultHasher::new();
    what.hash(&mut h);
    req.question.hash(&mut h);
    dir.join(format!("{seed}-{i:03}-{:016x}.rows", h.finish()))
}

/// A draw's kept rows, when `path` names a file that holds them.
fn load_rows(path: &Option<PathBuf>) -> anyhow::Result<Option<SealedRows>> {
    match path {
        Some(p) if p.is_file() => {
            let bytes = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
            Ok(Some(
                decode_rows(&bytes).with_context(|| format!("decoding {}", p.display()))?,
            ))
        }
        _ => Ok(None),
    }
}

/// Keep a draw's rows at `path`, when there is one.
fn keep_rows(path: &Option<PathBuf>, rows: &SealedRows) -> anyhow::Result<()> {
    if let Some(p) = path {
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(p, encode_rows(rows)).with_context(|| format!("writing {}", p.display()))?;
    }
    Ok(())
}

/// What a run-off runs: its draws, its arms and where it keeps its rows.
struct RunoffPlan<'a> {
    /// Draws decoded and scored.
    n: usize,
    /// Draws past those the learned matmuls are fitted on.
    fit: usize,
    windows: &'a [Window],
    /// The arms decoded; all when empty.
    decode: &'a [String],
    rows_dir: Option<&'a Path>,
    fidelity_only: bool,
    /// Tokens each decode runs.
    tokens: usize,
    seed: u64,
}

/// Fitting draws the cascaded matmul's context basis is fitted on before any
/// draw is summed into it.
const CASCADE_BASIS_DRAWS: usize = 6;

/// The cascaded matmul's sums — fitted on, and choosing its ridge — over a
/// context basis fitted on `pending`'s sections, with `pending` summed in
/// and emptied.
fn cascade_fits(pending: &mut Vec<(bool, DrawRows)>) -> anyhow::Result<(CascadeFit, CascadeFit)> {
    let first = &pending
        .first()
        .context("no fitting draw gave rows for the cascade's basis")?
        .1;
    let (h, d, flat) = (first.n_kv_head, first.head_dim, first.flat.clone());
    let cfg = CascadeConfig::v1();
    let mut vectors: Vec<Vec<Vec<f32>>> = Vec::new();
    for (_, draw) in pending.iter() {
        vectors.extend(reference_contexts(&cfg, draw, None)?);
    }
    let basis = CascadeBasis::fit(&vectors, h, cfg.rank)?;
    let mut train = CascadeFit::new(cfg.clone(), basis.clone(), h, d, &flat);
    let mut val = CascadeFit::new(cfg, basis, h, d, &flat);
    for (fitted_on, draw) in pending.drain(..) {
        if fitted_on { &mut train } else { &mut val }.add(&draw, None, None, 1)?;
    }
    Ok((train, val))
}

/// The run-off (`docs/kv_placed_unmask.md` §11): the learned matmul fitted
/// on `fit` draws — the first three quarters fitted on, the last choosing
/// each form's ridge — then `n` other draws, each corrected section's
/// first-KV-layer K given every arm's rows, scored row by row against the
/// pass of §10 over the prompt (what production installs; the fresh slot's,
/// a prefill of every layer, is an arm beside it), and decoded fresh over the
/// sealed slot with those rows, under production's recurrence. The learned
/// matmul is fitted to the same pass. The decoded draws are the first `n` of
/// `seed`'s, the recurrence run's.
fn runoff(z: &ZendRun, plan: &RunoffPlan<'_>) -> anyhow::Result<Value> {
    let &RunoffPlan {
        n,
        fit,
        windows,
        decode,
        rows_dir,
        fidelity_only,
        tokens,
        seed,
    } = plan;
    let _entered = z.rt.enter();
    let decoded = |name: &str| decode.is_empty() || decode.iter().any(|d| d == name);
    anyhow::ensure!(
        fit >= 2,
        "the learned matmul needs --runoff-fit of 2 or more"
    );
    let draws = held_draws(z, n + fit, tokens, seed);
    let split = n + (fit * 3).div_ceil(4).min(fit - 1);
    let mut train: Option<LearnedFit> = None;
    let mut val: Option<LearnedFit> = None;
    // The cascaded matmul's sums, once its context basis is fitted on the
    // first draws; those draws wait, with whether each is fitted on.
    let mut cascade: Option<(CascadeFit, CascadeFit)> = None;
    let mut pending: Vec<(bool, DrawRows)> = Vec::new();
    for (i, (req, what)) in draws.iter().enumerate().skip(n) {
        let start = Instant::now();
        let fitted_on = i < split;
        let into = if fitted_on { &mut train } else { &mut val };
        let got = (|| -> anyhow::Result<(usize, usize)> {
            let path = rows_dir.map(|dir| rows_path(dir, seed, i, req, what));
            let draw = match load_rows(&path)? {
                Some(rows) => rows.draw,
                None => {
                    restore(z, req)?;
                    let half = z.session.sealed_half(&SealedFreshReq {
                        n: 1,
                        ..req.clone()
                    })?;
                    let rows = sealed_rows(half.engine(), half.dump(), half.layout())?;
                    keep_rows(&path, &rows)?;
                    rows.draw
                }
            };
            into.get_or_insert_with(|| LearnedFit::new(draw.n_kv_head, draw.head_dim, &draw.flat))
                .add(&draw)?;
            let counts = (draw.sections.len(), draw.rows());
            match cascade.as_mut() {
                Some((t, v)) => if fitted_on { t } else { v }.add(&draw, None, None, 1)?,
                None => {
                    pending.push((fitted_on, draw));
                    if pending.len() >= CASCADE_BASIS_DRAWS {
                        cascade = Some(cascade_fits(&mut pending)?);
                    }
                }
            }
            Ok(counts)
        })();
        let set = if i < split { "fit" } else { "ridge" };
        match got {
            Ok((sections, rows)) => println!(
                "runoff {set} {i:>3} · {what} · {sections} sections, {rows} rows · {:.1} s",
                start.elapsed().as_secs_f64()
            ),
            Err(e) => println!("runoff {set} {i:>3} · {what} · failed: {e:#}"),
        }
    }
    let train = train.context("no fitting draw gave rows")?;
    let val = val.context("no ridge-choosing draw gave rows")?;
    let mut all = train.clone();
    all.merge(&val)?;
    let mut maps = Vec::new();
    let mut fitted = Vec::new();
    for form in [Form::Row, Form::RowContext] {
        let (lambda, share) = choose_lambda(&train, &val, form, &RUNOFF_RIDGES)?;
        println!(
            "runoff learned {} · ridge {lambda:e} · removes {:.1}% of the ridge draws' error \
             fitted on {} rows",
            form.name(),
            100.0 * share,
            train.rows()
        );
        fitted.push(
            json!({"form": form.name(), "ridge": lambda, "val_share": share,
                           "train_rows": train.rows(), "val_rows": val.rows()}),
        );
        maps.push(all.solve(form, lambda)?);
    }
    let self_ridge = maps.last().map_or(1e-3, |m| m.lambda);
    let (cascade_train, cascade_val) = match cascade {
        Some(fits) => fits,
        None => cascade_fits(&mut pending)?,
    };
    let (lambda, share) = choose_cascade_lambda(&cascade_train, &cascade_val, &RUNOFF_RIDGES)?;
    println!(
        "runoff learned cascade · ridge {lambda:e} · removes {:.1}% of the ridge draws' error \
         fitted on {} rows",
        100.0 * share,
        cascade_train.rows()
    );
    fitted.push(
        json!({"form": "cascade", "ridge": lambda, "val_share": share,
                       "train_rows": cascade_train.rows(), "val_rows": cascade_val.rows(),
                       "rank": CASCADE_RANK}),
    );
    let mut cascade_all = cascade_train;
    cascade_all.merge(&cascade_val)?;
    let cascade_map = cascade_all.solve(lambda)?;

    let mut fidelity = Fidelity::default();
    let mut each = Vec::new();
    for (i, (req, what)) in draws.iter().enumerate().take(n) {
        let start = Instant::now();
        let got = (|| -> anyhow::Result<Value> {
            let path = rows_dir.map(|dir| rows_path(dir, seed, i, req, what));
            // Scored alone, a draw read before is read from its rows; decoded,
            // or never read, it is laid out on production's sealed turn.
            let cached = if fidelity_only {
                load_rows(&path)?
            } else {
                None
            };
            // The reference every arm is scored against: the pass of §10 over
            // the prompt.
            let (half, rows) = match cached {
                Some(rows) => (None, rows),
                None => {
                    restore(z, req)?;
                    let half = z.session.sealed_half(&SealedFreshReq {
                        n: 1,
                        ..req.clone()
                    })?;
                    let rows = sealed_rows(half.engine(), half.dump(), half.layout())?;
                    keep_rows(&path, &rows)?;
                    (Some(half), rows)
                }
            };
            let SealedRows {
                draw,
                ranges,
                pass_tokens,
                pass_ms,
                ..
            } = rows;
            let (h, d) = (draw.n_kv_head, draw.head_dim);
            let mut costs = serde_json::Map::new();
            costs.insert(
                "full_pass".into(),
                json!({"tokens": pass_tokens, "ms": pass_ms}),
            );
            let stored: ArmRows = draw.sections.iter().map(|s| s.stored.clone()).collect();
            let full: ArmRows = draw
                .sections
                .iter()
                .map(|s| {
                    (0..h)
                        .map(|k| splice(&s.stored[k], &s.fresh[k], 0, &draw.flat, d))
                        .collect::<anyhow::Result<Vec<_>>>()
                })
                .collect::<anyhow::Result<_>>()?;
            let gap = |a: &ArmRows, b: &ArmRows| relative_gap(a, b, &draw.flat, d);
            let mut gaps = serde_json::Map::new();
            gaps.insert("stored_vs_full_pass".into(), json!(gap(&stored, &full)));
            // On a sealed half: its slot's first KV layer as the projection
            // installed it — how far production's is from the reference — and
            // what a decode transplants.
            let slot = match &half {
                Some(half) => {
                    let sealed_k = half
                        .engine()
                        .read_capture_values(half.layout().capture, 0, KvSide::K)
                        .map_err(|e| anyhow::anyhow!("the sealed slot's first KV layer: {e}"))?
                        .chunks;
                    let production = draw.split(&gather_rows(&sealed_k, &ranges, h, d)?)?;
                    gaps.insert(
                        "production_vs_full_pass".into(),
                        json!(gap(&production, &full)),
                    );
                    Some((half, sealed_k, half.live_tail()?))
                }
                None => None,
            };
            let decoding = !fidelity_only;
            let live_tail = slot.as_ref().map(|s| s.2);
            let mut texts = serde_json::Map::new();
            let mut mine = Fidelity::default();
            if let Some((half, _, _)) = slot.as_ref().filter(|_| decoding && decoded("fresh_kv")) {
                texts.insert(
                    "fresh_kv".into(),
                    json!(
                        half.fresh(&SealedFreshReq {
                            fresh_kv: Source::Fresh,
                            fresh_recurrent: Recurrent::Sealed,
                            live_tail: 0,
                            ..req.clone()
                        })?
                        .fresh_text
                    ),
                );
            }
            let mut arm = |name: &str, rows: ArmRows| -> anyhow::Result<()> {
                for (s, r) in draw.sections.iter().zip(&rows) {
                    mine.add(name, s, r, &draw.flat, d);
                }
                if let Some((half, sealed_k, live_tail)) =
                    slot.as_ref().filter(|_| decoding && decoded(name))
                {
                    let engine = half.engine();
                    let capture = half.layout().capture;
                    let writes = arm_writes(sealed_k, &ranges, &rows, d)?;
                    let fork = arm_capture(engine, capture, writes)?;
                    let run = half.fresh_from(
                        &SealedFreshReq {
                            fresh_kv: Source::Sealed,
                            fresh_recurrent: Recurrent::Sealed,
                            live_tail: *live_tail,
                            ..req.clone()
                        },
                        fork,
                    );
                    engine.release_capture(fork);
                    texts.insert(name.into(), json!(run?.fresh_text));
                }
                Ok(())
            };
            arm("stored", stored)?;
            arm("full_pass", full)?;
            // The windows' passes need the model's slot, which a draw read
            // from its rows does not open.
            if let Some(half) = &half {
                for &w in windows {
                    let a = window_arm(half.engine(), &draw, w)?;
                    let name = format!("window_{w}");
                    costs.insert(name.clone(), json!({"tokens": a.tokens, "ms": a.ms}));
                    arm(&name, a.rows)?;
                }
            }
            for map in &maps {
                let rows = draw
                    .sections
                    .iter()
                    .map(|s| (0..h).map(|k| map.predict(s, k)).collect())
                    .collect();
                arm(&format!("learned_{}", map.form.name()), rows)?;
            }
            // The most a map of these features could do on this draw: fitted
            // on the draw itself.
            let mut own = LearnedFit::new(h, d, &draw.flat);
            own.add(&draw)?;
            let map = own.solve(Form::RowContext, self_ridge)?;
            let rows = draw
                .sections
                .iter()
                .map(|s| (0..h).map(|k| map.predict(s, k)).collect())
                .collect();
            arm("learned_self", rows)?;
            arm(
                "learned_cascade",
                cascade_map.predict(&draw, None, None, &Device::Cpu)?,
            )?;
            let shares: serde_json::Map<String, Value> = mine
                .arms()
                .map(|a| {
                    (
                        a.to_string(),
                        json!(mine.total(a).and_then(|t| t.left_share())),
                    )
                })
                .collect();
            fidelity.merge(&mine);
            Ok(json!({"draw": i, "what": what, "question": req.question,
                      "live_tail": live_tail, "sections": draw.sections.len(),
                      "rows": draw.rows(), "prompt_tokens": draw.prompt.len(),
                      "gaps": gaps, "left_share": shares, "costs": costs, "texts": texts}))
        })();
        match got {
            Ok(v) => {
                println!(
                    "runoff {i:>3} · {what} · {} sections, {} rows · {:.1} s",
                    v["sections"],
                    v["rows"],
                    start.elapsed().as_secs_f64()
                );
                if let Some(shares) = v["left_share"].as_object() {
                    let line: Vec<String> = shares
                        .iter()
                        .map(|(a, s)| {
                            format!(
                                "{a} {}",
                                s.as_f64().map_or("-".into(), |x| format!("{x:.3}"))
                            )
                        })
                        .collect();
                    println!("runoff {i:>3} error left · {}", line.join(", "));
                }
                println!("runoff {i:>3} gaps · {}", v["gaps"]);
                if let Some(costs) = v["costs"].as_object() {
                    let line: Vec<String> = costs
                        .iter()
                        .map(|(a, c)| format!("{a} {} tokens {} ms", c["tokens"], c["ms"]))
                        .collect();
                    println!("runoff {i:>3} passes · {}", line.join(", "));
                }
                if let Some(texts) = v["texts"].as_object() {
                    for (arm, text) in texts {
                        let text: String = text
                            .as_str()
                            .unwrap_or_default()
                            .chars()
                            .take(OFFSET_SHOWN)
                            .collect();
                        println!("runoff {i:>3} {arm:<24} {}", text.replace('\n', " ⏎ "));
                    }
                }
                each.push(v);
            }
            Err(e) => println!("runoff {i:>3} · {what} · failed: {e:#}"),
        }
    }
    println!(
        "\nrunoff over {} draws, first KV layer, flat dims:\n{}",
        each.len(),
        fidelity.table()
    );
    let windows: Vec<String> = windows.iter().map(ToString::to_string).collect();
    Ok(
        json!({"draws": each.len(), "tokens": tokens, "fit": fit, "learned": fitted,
              "windows": windows, "fidelity": fidelity.to_json(), "each": each}),
    )
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
    let args = Args::parse();
    let draws_only = (args.patch > 0
        || args.recurrence > 0
        || args.attention > 0
        || args.offset > 0
        || args.bias_verify > 0
        || args.runoff > 0)
        && args.pairs == 0
        && args.held_out == 0;
    anyhow::ensure!(
        draws_only || (args.pairs > 0 && args.held_out > 0 && args.rank > 0),
        "--pairs, --held-out and --rank must be above zero, or both pairs counts zero with \
         --patch, --recurrence, --attention, --offset, --bias-verify or --runoff"
    );
    let mut sink = Sink {
        side: args.side.kv(),
        fitting: Fitting::new(),
    };
    let drawn = match &args.tenant {
        Tenant::Zend {
            workspace,
            agent,
            max_after_tokens,
            disable_layer,
        } => zend(
            &args,
            workspace,
            agent,
            *max_after_tokens,
            disable_layer,
            &mut sink,
        )?,
        Tenant::Npcd { data, mind } => npcd(&args, data, mind, &mut sink)?,
    };
    let run = json!({
        "pairs": args.pairs,
        "held_out": args.held_out,
        "seed": args.seed,
        "side": format!("{:?}", args.side),
        "drawn": drawn.run,
    });
    if args.patch > 0 {
        let z = drawn
            .zend
            .as_ref()
            .context("the patching run reads zend's knowledge base")?;
        let report = patch(z, args.patch, args.verify_tokens, args.seed)?;
        std::fs::create_dir_all(&args.out)?;
        std::fs::write(
            args.out.join("patch.json"),
            serde_json::to_vec_pretty(&json!({"run": run, "patch": report}))?,
        )?;
        println!("wrote {}", args.out.join("patch.json").display());
    }
    if args.recurrence > 0 {
        let z = drawn
            .zend
            .as_ref()
            .context("the recurrence run reads zend's knowledge base")?;
        let report = recurrence(
            z,
            args.recurrence,
            &args.recurrence_arms,
            args.verify_tokens,
            args.seed,
        )?;
        std::fs::create_dir_all(&args.out)?;
        std::fs::write(
            args.out.join("recurrence.json"),
            serde_json::to_vec_pretty(&json!({"run": run, "recurrence": report}))?,
        )?;
        println!("wrote {}", args.out.join("recurrence.json").display());
    }
    if args.attention > 0 {
        let z = drawn
            .zend
            .as_ref()
            .context("the attention measure reads zend's knowledge base")?;
        let report = attention(
            z,
            args.attention,
            args.attention_fit,
            args.attention_queries,
            args.seed,
        )?;
        std::fs::create_dir_all(&args.out)?;
        std::fs::write(
            args.out.join("attention.json"),
            serde_json::to_vec_pretty(&json!({"run": run, "attention": report}))?,
        )?;
        println!("wrote {}", args.out.join("attention.json").display());
    }
    if args.offset > 0 {
        let z = drawn
            .zend
            .as_ref()
            .context("the offset decode reads zend's knowledge base")?;
        let report = offset_decode(
            z,
            args.offset,
            &args.offset_draws,
            args.offset_fit,
            args.verify_tokens,
            args.seed,
        )?;
        std::fs::create_dir_all(&args.out)?;
        std::fs::write(
            args.out.join("offset.json"),
            serde_json::to_vec_pretty(&json!({"run": run, "offset": report}))?,
        )?;
        println!("wrote {}", args.out.join("offset.json").display());
    }
    if args.bias_verify > 0 {
        let z = drawn
            .zend
            .as_ref()
            .context("the class bias's verify reads zend's knowledge base")?;
        let report = bias_verify(
            z,
            args.bias_verify,
            args.offset_fit,
            args.verify_tokens,
            args.seed,
        )?;
        std::fs::create_dir_all(&args.out)?;
        std::fs::write(
            args.out.join("bias.json"),
            serde_json::to_vec_pretty(&json!({"run": run, "bias": report}))?,
        )?;
        println!("wrote {}", args.out.join("bias.json").display());
    }
    if args.runoff > 0 {
        let z = drawn
            .zend
            .as_ref()
            .context("the run-off reads zend's knowledge base")?;
        let report = runoff(
            z,
            &RunoffPlan {
                n: args.runoff,
                fit: args.runoff_fit,
                windows: &args.runoff_window,
                decode: &args.runoff_decode,
                rows_dir: args.runoff_rows.as_deref(),
                fidelity_only: args.runoff_fidelity_only,
                tokens: args.verify_tokens,
                seed: args.seed,
            },
        )?;
        std::fs::create_dir_all(&args.out)?;
        std::fs::write(
            args.out.join("runoff.json"),
            serde_json::to_vec_pretty(&json!({"run": run, "runoff": report}))?,
        )?;
        println!("wrote {}", args.out.join("runoff.json").display());
    }
    if args.pairs == 0 {
        return Ok(());
    }
    let report = sink.fitting.report(args.rank, args.ridge)?;
    println!("\n{}", report.table());
    report.save(&args.out, &run, drawn.trunk)?;
    println!("wrote {}", args.out.display());
    Ok(())
}
