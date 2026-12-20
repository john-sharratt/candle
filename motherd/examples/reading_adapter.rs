//! `reading_adapter` — fit the reading adapter of `docs/kv_reading_adapter.md`
//! from a tenant's substrate, READ-ONLY, test it on held-out draws, and with
//! `--verify` measure it end to end.
//!
//! Each draw is a projection the tenant makes as its own turns make them, with
//! a reader text read over it. It is prefilled twice — sealed, its sections
//! placed as production places them, and fresh, every token prefilled — and the
//! V of every placed section's tokens is read from both slots at every KV
//! layer. The first `--pairs` draws are fitted on and the next `--held-out`
//! are summed apart.
//!
//! - `--form class-core` (the default): the class core zend's calibration
//!   fits (`class_core::CorePass`), solved at each of `--core-ranks`, each
//!   head's ridge chosen on the held-out pairs; the rank that explains the
//!   most held out is kept and written as `adapter.safetensors`, the
//!   substrate's own form of it (`stored.rs`), beside `class_core.json`.
//! - `--form linear`: the linear map's diagnostic report, `report.json`, by
//!   rank and by where a placed token sits.
//! - `--side k`: either form over K instead of V, to measure K's
//!   displacement; nothing is written as an adapter or loaded.
//! - `--side kv --trial N` (zend, class core): K's and V's cores fitted from
//!   the same pairs, then N held-out draws decoded fresh over the sealed K/V
//!   as it is and with its placed sections corrected on the host by V's
//!   cores, K's and both (`reading_adapter::correct`) — what the kernels
//!   applying them would read — in `class_core.json`.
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
//! - `--offset N` (zend): N of the patching run's draws decoded fresh over
//!   the sealed K/V with each corrected section's shared displacement taken
//!   out of K, V sealed or fresh (`reading_adapter::offset`), as
//!   `offset.json`.
//! - `--verify N` (zend, class core): N further draws decoded sealed and
//!   fresh (`session::sealed_fresh`), first with the model's adapter buffer the
//!   identity and then with the fitted adapter loaded into it; how long the
//!   sealed side agrees with the fresh one, each way, is `verify.json`.
//!
//! - `zend`: any file the knowledge base places as the needle, read under a
//!   question a user asks of a file, the seed's files ahead of it, other files
//!   in a drawn order beside it up to a random token count, the needle first
//!   or last, under a random tools mode (`session::reading_pairs`).
//! - `npcd`: a character's conversation, resumed under the mind's projection as
//!   its talk turn resumes it, and one of the lines its turns read.
//!
//! With `--capture` each draw's rows are kept for the lab
//! (`reading_adapter_lab`). Nothing is written to the substrate: it is opened
//! read-only and every turn lives in RAM. The model takes the whole card, so
//! stop the daemon first. On WhiteWorld, whose zend works in `D:\prog`:
//! ```sh
//! cargo run --release -p motherd --example reading_adapter -- --pairs 128 --held-out 32 \
//!   --verify 24 --out D:\reading_adapter\core1 zend --workspace D:\prog \
//!   --agent D:\reading_adapter\agent-readonly.yaml
//! ```

use std::cmp::Ordering;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context};
use candle::Device;
use candle_conversation::persistence::content_hash::ContentHash;
use candle_conversation::persistence::SUBSTRATE_DIR;
use candle_conversation::reading_adapter::attention::rank::{FIT_ROWS, RANKS};
use candle_conversation::reading_adapter::attention::rope::Rotary;
use candle_conversation::reading_adapter::attention::{measure_pair, ClassOffsets, Offsets, Tally};
use candle_conversation::reading_adapter::capture::{
    kept, write_layer, write_places, CapturePlaces,
};
use candle_conversation::reading_adapter::class_core::{
    class_of, CorePass, HeadCore, SolvedPass, CLASSES,
};
use candle_conversation::reading_adapter::class_correct::class_capture;
use candle_conversation::reading_adapter::correct::{correct_capture, TrialCores};
use candle_conversation::reading_adapter::offset::{offset_capture, Fix, Layers};
use candle_conversation::reading_adapter::pair::{matched, Matched};
use candle_conversation::reading_adapter::rows::LayerRows;
use candle_conversation::reading_adapter::{
    Draw, Fitted, Fitting, ReadingPair, SealedSide, StoredAdapter,
};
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
use zend::session::sealed_fresh::{SealedFresh, SealedFreshReq, Side as FreshSide, Source};
use zend::session::sealed_fresh_sweep::common_prefix_chars;
use zend::session::ZendSession;
use zend::substrate_git::open_workspace;

/// What a run fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Form {
    /// The class core zend's calibration fits, and the adapter written.
    ClassCore,
    /// The linear map's diagnostic report.
    Linear,
}

/// The sides a run reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Side {
    K,
    V,
    /// K and V, each fitted from the same pairs.
    Kv,
}

impl Side {
    fn sides(self) -> &'static [KvSide] {
        match self {
            Side::K => &[KvSide::K],
            Side::V => &[KvSide::V],
            Side::Kv => &[KvSide::K, KvSide::V],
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
    /// What is fitted.
    #[arg(long, value_enum, default_value_t = Form::ClassCore)]
    form: Form,
    /// The sides fitted: V, which the adapter buffer corrects; K; or both,
    /// for the trial.
    #[arg(long, value_enum, default_value_t = Side::V)]
    side: Side,
    /// The class core's ranks tried; the best held out is kept.
    #[arg(long, value_delimiter = ',', default_values_t = [8, 16, 32])]
    core_ranks: Vec<usize>,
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
    /// Further draws decoded sealed and fresh, without the adapter and with
    /// it (zend, class core).
    #[arg(long, default_value_t = 0)]
    verify: usize,
    /// Tokens each side of a verifying draw decodes.
    #[arg(long, default_value_t = 64)]
    verify_tokens: usize,
    /// Draws the patching run decodes (zend): sealed once, then fresh with
    /// its own K/V, the sealed K/V, the sealed V alone and the sealed K alone.
    /// With `--pairs 0 --held-out 0` nothing is fitted.
    #[arg(long, default_value_t = 0)]
    patch: usize,
    /// Draws the trial decodes (zend, class core): sealed once, then fresh
    /// over the sealed K/V as it is and corrected on the host by the fitted
    /// cores — V's, K's and both.
    #[arg(long, default_value_t = 0)]
    trial: usize,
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
    /// Also keep each draw's rows here, a folder per draw
    /// (`candle_conversation::reading_adapter::capture`), for the lab
    /// (`reading_adapter_lab`).
    #[arg(long)]
    capture: Option<PathBuf>,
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

/// What a run sums its pairs into, a side at a time.
enum Sink {
    Linear(KvSide, Fitting),
    Core(Vec<(KvSide, CorePass)>),
}

impl Sink {
    fn new(form: Form, side: Side) -> anyhow::Result<Self> {
        Ok(match form {
            Form::Linear => {
                let &[one] = side.sides() else {
                    bail!("the linear report reads one side");
                };
                Sink::Linear(one, Fitting::new())
            }
            Form::ClassCore => {
                Sink::Core(side.sides().iter().map(|&s| (s, CorePass::new())).collect())
            }
        })
    }

    fn sides(&self) -> Vec<KvSide> {
        match self {
            Sink::Linear(s, _) => vec![*s],
            Sink::Core(passes) => passes.iter().map(|(s, _)| *s).collect(),
        }
    }

    fn add_layer(
        &mut self,
        side: KvSide,
        matched: &Matched,
        layer: usize,
        rows: &LayerRows,
        classes: &[usize],
        held_out: bool,
    ) -> anyhow::Result<()> {
        match self {
            Sink::Linear(_, f) => f.add_layer(matched, layer, rows, held_out),
            Sink::Core(passes) => {
                let (_, p) = passes
                    .iter_mut()
                    .find(|(s, _)| *s == side)
                    .context("a side this run does not fit")?;
                p.add_layer(matched.layers, layer, rows, classes, held_out)
            }
        }
    }

    fn count_pair(&mut self, held_out: bool) {
        if let Sink::Core(passes) = self {
            for (_, p) in passes {
                p.count_pair(held_out);
            }
        }
    }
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

/// `pair` into `sink` a KV layer and side at a time, and its kept rows into a
/// capture folder under `capture` when one is given (one side only): its
/// corrected sections and rows.
fn fit_pair(
    sink: &mut Sink,
    pair: &ReadingPair<'_>,
    held_out: bool,
    capture: Option<&Path>,
) -> anyhow::Result<(usize, usize)> {
    let matched = &pair.matched;
    let classes: Vec<usize> = matched.places.iter().map(class_of).collect();
    let keep = capture.map(|_| kept(&matched.places));
    let mut shape = None;
    for layer in 0..matched.layers {
        for side in sink.sides() {
            match (capture, keep.as_ref()) {
                (Some(dir), Some(keep)) => {
                    let (rows, context) = pair.layer_with_context(layer, side)?;
                    sink.add_layer(side, matched, layer, &rows, &classes, held_out)?;
                    write_layer(dir, layer, &rows, keep, &context)?;
                    shape = Some((rows.n_kv_head, rows.head_dim));
                }
                _ => {
                    let rows = pair.layer(layer, side)?;
                    sink.add_layer(side, matched, layer, &rows, &classes, held_out)?;
                }
            }
        }
    }
    sink.count_pair(held_out);
    if let (Some(dir), Some(keep)) = (capture, keep) {
        let (n_kv_head, head_dim) = shape.context("a pair with no KV layer")?;
        write_places(
            dir,
            &CapturePlaces {
                n_kv_head,
                head_dim,
                layers: matched.layers,
                sections: matched.sealed.len(),
                places: keep.iter().map(|&r| matched.places[r].clone()).collect(),
            },
        )?;
    }
    Ok((matched.sealed.len(), matched.rows))
}

/// The capture folder of draw `i`, when the run captures.
fn capture_dir(args: &Args, i: usize) -> Option<PathBuf> {
    args.capture.as_ref().map(|c| c.join(format!("pair{i:04}")))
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
    frame: Option<ContentHash>,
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
        ..DaemonConfig::new(open_workspace(workspace)?)
    };
    let session = Arc::new(ZendSession::new(config));
    session.start_loading();
    rt.block_on(session.wait_ready());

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
            session.draw_pair(&req, |pair| {
                fit_pair(sink, pair, held_out, capture_dir(args, i).as_deref())
            })
        });
        failed += usize::from(!ok);
    }
    let (trunk, frame) = session
        .fitted_against()
        .context("the model is not loaded")?;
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
        frame,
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
            fit_pair(sink, &pair, held_out, capture_dir(args, i).as_deref())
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
        frame: None,
        zend: None,
    })
}

/// How many decoded tokens `r`'s sealed side agrees with its fresh side for.
fn agreed(r: &SealedFresh) -> usize {
    r.first_divergence
        .unwrap_or(r.sealed_decoded.min(r.fresh_decoded))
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

/// The trial (`docs/kv_reading_adapter.md` §9): `n` draws the fit did not
/// use, each decoded sealed once and then fresh over five K/Vs — its own; the
/// sealed slot's as it is; and the sealed slot's with its corrected sections
/// corrected on the host by the fitted V cores, the K cores, and both. The
/// corrected arms read what the kernels applying those cores would read.
fn trial(
    z: &ZendRun,
    cores: &[(KvSide, Vec<Vec<HeadCore>>)],
    n: usize,
    tokens: usize,
    seed: u64,
) -> anyhow::Result<Value> {
    let _entered = z.rt.enter();
    let of = |side: KvSide| {
        cores
            .iter()
            .find(|(s, _)| *s == side)
            .map(|(_, c)| c.as_slice())
    };
    let (k, v) = (of(KvSide::K), of(KvSide::V));
    anyhow::ensure!(
        k.is_some() && v.is_some(),
        "the trial needs K's and V's cores: --side kv"
    );
    let corrected: [(&str, TrialCores<'_>); 3] = [
        ("corrected_v", TrialCores { k: None, v }),
        ("corrected_k", TrialCores { k, v: None }),
        ("corrected_kv", TrialCores { k, v }),
    ];
    let mut each = Vec::new();
    for (i, (req, what)) in held_draws(z, n, tokens, seed).into_iter().enumerate() {
        let start = Instant::now();
        let got = (|| -> anyhow::Result<Value> {
            restore(z, &req)?;
            // The sealed side decodes one token, as a fit's draw does: the
            // slot is described with its prompt laid out piece by piece, which
            // a longer turn re-lays. Every arm decodes `tokens` over it.
            let half = z.session.sealed_half(&SealedFreshReq {
                n: 1,
                ..req.clone()
            })?;
            let engine = half.engine();
            let live_tail = half.live_tail()?;
            let sealed = half.layout();
            let matched = matched(half.dump(), sealed, sealed, engine.reading_adapter_layers())?;
            let transplanted = SealedFreshReq {
                fresh_kv: Source::Sealed,
                live_tail,
                ..req.clone()
            };
            let mut texts = serde_json::Map::new();
            let fresh = half.fresh(&SealedFreshReq {
                fresh_kv: Source::Fresh,
                ..req.clone()
            })?;
            texts.insert("fresh".into(), json!(fresh.fresh_text));
            texts.insert(
                "sealed_kv".into(),
                json!(half.fresh(&transplanted)?.fresh_text),
            );
            let mut refused = 0;
            for (name, with) in corrected {
                let (fork, r) = correct_capture(engine, sealed.capture, &matched, with)?;
                refused += r;
                let run = half.fresh_from(&transplanted, fork);
                engine.release_capture(fork);
                texts.insert(name.into(), json!(run?.fresh_text));
            }
            Ok(
                json!({"draw": i, "what": what, "question": req.question, "live_tail": live_tail,
                      "corrected_rows": matched.rows, "refused_writes": refused, "texts": texts}),
            )
        })();
        match got {
            Ok(v) => {
                let t = &v["texts"];
                let fresh = t["fresh"].as_str().unwrap_or_default();
                let with =
                    |arm: &str| common_prefix_chars(t[arm].as_str().unwrap_or_default(), fresh);
                println!(
                    "trial {i:>3} · {what} · chars agreeing with fresh: sealed {}, \
                     corrected V {}, K {}, K+V {} · {} writes refused · {:.1} s",
                    with("sealed_kv"),
                    with("corrected_v"),
                    with("corrected_k"),
                    with("corrected_kv"),
                    v["refused_writes"],
                    start.elapsed().as_secs_f64()
                );
                each.push(v);
            }
            Err(e) => println!("trial {i:>3} · {what} · failed: {e:#}"),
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
const OFFSET_ARMS: [(&str, Fix, Fix, Layers); 4] = [
    ("k_flat_v_sealed", Fix::FreshFlat, Fix::Sealed, Layers::All),
    ("k_r32_v_fresh", Fix::FlatRank(32), Fix::Fresh, Layers::All),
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

/// `n` draws the fit did not use, each decoded sealed and fresh twice: with
/// the model's adapter buffer the identity, then with `adapter` loaded.
fn verify(
    z: &ZendRun,
    adapter: &StoredAdapter,
    n: usize,
    tokens: usize,
    seed: u64,
) -> anyhow::Result<Value> {
    let _entered = z.rt.enter();
    let reqs = held_draws(z, n, tokens, seed);
    let run_all = |label: &str| -> Vec<Option<SealedFresh>> {
        reqs.iter()
            .enumerate()
            .map(|(i, (req, what))| {
                let start = Instant::now();
                let got = restore(z, req).and_then(|_| z.session.sealed_fresh(req));
                match &got {
                    Ok(r) => println!(
                        "verify {label} {i:>3} · {what} · agrees {} of {} · {:.1} s",
                        agreed(r),
                        r.sealed_decoded.min(r.fresh_decoded),
                        start.elapsed().as_secs_f64()
                    ),
                    Err(e) => println!("verify {label} {i:>3} · {what} · failed: {e:#}"),
                }
                got.ok()
            })
            .collect()
    };
    z.session.install_reading_adapter(None)?;
    let base = run_all("identity");
    z.session.install_reading_adapter(Some(adapter.host()?))?;
    let adapted = run_all("adapter ");
    z.session.install_reading_adapter(None)?;

    let mut draws = Vec::new();
    let (mut sum_base, mut sum_adapted, mut counted) = (0usize, 0usize, 0usize);
    let (mut better, mut worse, mut same, mut whole_base, mut whole_adapted) = (0, 0, 0, 0, 0);
    for (i, ((req, what), (b, a))) in reqs.iter().zip(base.iter().zip(&adapted)).enumerate() {
        let (Some(b), Some(a)) = (b, a) else {
            continue;
        };
        let (ab, aa) = (agreed(b), agreed(a));
        counted += 1;
        sum_base += ab;
        sum_adapted += aa;
        match aa.cmp(&ab) {
            Ordering::Greater => better += 1,
            Ordering::Less => worse += 1,
            Ordering::Equal => same += 1,
        }
        whole_base += usize::from(b.first_divergence.is_none());
        whole_adapted += usize::from(a.first_divergence.is_none());
        draws.push(json!({
            "draw": i,
            "what": what,
            "question": req.question,
            "agreed_identity": ab,
            "agreed_adapter": aa,
            "identity_sealed": b.sealed_text,
            "adapter_sealed": a.sealed_text,
            "fresh": b.fresh_text,
        }));
    }
    let mean = |s: usize| {
        if counted > 0 {
            s as f64 / counted as f64
        } else {
            0.0
        }
    };
    println!(
        "\nverify: {counted} draws · mean agreement {:.1} → {:.1} tokens · better {better}, \
         worse {worse}, same {same} · whole agreement {whole_base} → {whole_adapted}",
        mean(sum_base),
        mean(sum_adapted)
    );
    Ok(json!({
        "draws": counted,
        "tokens": tokens,
        "mean_agreed_identity": mean(sum_base),
        "mean_agreed_adapter": mean(sum_adapted),
        "better": better,
        "worse": worse,
        "same": same,
        "whole_identity": whole_base,
        "whole_adapter": whole_adapted,
        "each": draws,
    }))
}

/// One side's class core solved at each rank, the best held out kept: its
/// report and the kept solve.
fn solve_side(
    args: &Args,
    side: KvSide,
    pass: &CorePass,
) -> anyhow::Result<(Value, usize, SolvedPass)> {
    let (fit_pairs, held_pairs) = pass.pairs();
    println!("\n{side:?} class core over {fit_pairs} fitting and {held_pairs} held-out pairs");
    let mut ranks = Vec::new();
    let mut best: Option<(usize, SolvedPass)> = None;
    for &rank in &args.core_ranks {
        let start = Instant::now();
        let solved = pass.solve(rank)?;
        println!(
            "{side:?} rank {rank:>2}: held-out share {:.2}% · {:.0} s",
            solved.share * 100.0,
            start.elapsed().as_secs_f64()
        );
        let heads: Vec<Value> = solved
            .cores
            .iter()
            .enumerate()
            .flat_map(|(l, heads)| {
                heads.iter().enumerate().map(move |(h, c)| {
                    json!({"kv_layer": l, "head": h, "held": c.held, "ridge": c.ridge,
                           "held_energy": c.held_energy})
                })
            })
            .collect();
        ranks.push(json!({"rank": rank, "share": solved.share, "heads": heads}));
        if best.as_ref().is_none_or(|(_, b)| solved.share > b.share) {
            best = Some((rank, solved));
        }
    }
    let (rank, solved) = best.context("no rank tried")?;
    println!(
        "{side:?} kept rank {rank}: {:.2}% held out",
        solved.share * 100.0
    );
    Ok((
        json!({"ranks": ranks, "kept_rank": rank, "share": solved.share}),
        rank,
        solved,
    ))
}

/// Each side's class core solved, the best rank held out kept, as
/// `class_core.json`; V's, with a frame, written as `adapter.safetensors` and
/// verified through the model's buffer; then, with both sides, the trial.
fn class_core(
    args: &Args,
    passes: &[(KvSide, CorePass)],
    drawn: &Drawn,
    run: &Value,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(&args.out)?;
    let mut report = json!({"run": run});
    let mut cores: Vec<(KvSide, Vec<Vec<HeadCore>>)> = Vec::new();
    for (side, pass) in passes {
        let (side_report, _, solved) = solve_side(args, *side, pass)?;
        report[format!("{side:?}")] = side_report;
        // Only V's fit is the adapter the buffer holds: K's is never written
        // as one or loaded into it.
        if *side == KvSide::V {
            if let Some(frame) = drawn.frame {
                report["verify"] = v_adapter(args, &solved, drawn, frame)?;
            }
        }
        cores.push((*side, solved.cores));
    }
    if let (Some(z), true) = (&drawn.zend, args.trial > 0) {
        report["trial"] = trial(z, &cores, args.trial, args.verify_tokens, args.seed)?;
    }
    std::fs::write(
        args.out.join("class_core.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("wrote {}", args.out.join("class_core.json").display());
    Ok(())
}

/// V's solve as the substrate's adapter file, and — asked — verified through
/// the model's adapter buffer.
fn v_adapter(
    args: &Args,
    solved: &SolvedPass,
    drawn: &Drawn,
    frame: ContentHash,
) -> anyhow::Result<Value> {
    {
        let layout = solved.cores[0][0].layout;
        let adapter = StoredAdapter::from_cores(
            Fitted {
                trunk: drawn.trunk,
                frame,
                rank: layout.r,
                classes: CLASSES,
                kv_layers: solved.cores.len(),
                n_kv_head: solved.cores[0].len(),
                head_dim: layout.d,
                share: solved.share,
                pairs: solved.pairs,
            },
            &solved.cores,
        )?;
        std::fs::write(args.out.join("adapter.safetensors"), adapter.to_bytes()?)?;
        println!("wrote {}", args.out.join("adapter.safetensors").display());
        match (&drawn.zend, args.verify > 0) {
            (Some(z), true) => verify(z, &adapter, args.verify, args.verify_tokens, args.seed),
            _ => Ok(Value::Null),
        }
    }
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
    let args = Args::parse();
    let draws_only =
        (args.patch > 0 || args.attention > 0 || args.offset > 0 || args.bias_verify > 0)
            && args.pairs == 0
            && args.held_out == 0;
    anyhow::ensure!(
        draws_only || (args.pairs > 0 && args.held_out > 0 && args.rank > 0),
        "--pairs, --held-out and --rank must be above zero, or both pairs counts zero with \
         --patch, --attention, --offset or --bias-verify"
    );
    anyhow::ensure!(
        args.core_ranks.iter().all(|&r| (1..=32).contains(&r)),
        "the class core's ranks are 1 to 32, the kernels' widest"
    );
    anyhow::ensure!(
        args.capture.is_none() || args.side.sides().len() == 1,
        "a capture keeps one side's rows"
    );
    let mut sink = Sink::new(args.form, args.side)?;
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
    if args.pairs == 0 {
        return Ok(());
    }
    match &sink {
        Sink::Linear(_, fitting) => {
            let report = fitting.report(args.rank, args.ridge)?;
            println!("\n{}", report.table());
            report.save(&args.out, &run, drawn.trunk)?;
            println!("wrote {}", args.out.display());
        }
        Sink::Core(passes) => class_core(&args, passes, &drawn, &run)?,
    }
    Ok(())
}
