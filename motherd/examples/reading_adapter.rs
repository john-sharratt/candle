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
use candle_conversation::reading_adapter::capture::{
    kept, write_layer, write_places, CapturePlaces,
};
use candle_conversation::reading_adapter::class_core::{class_of, CorePass, SolvedPass, CLASSES};
use candle_conversation::reading_adapter::pair::Matched;
use candle_conversation::reading_adapter::rows::LayerRows;
use candle_conversation::reading_adapter::{
    Draw, Fitted, Fitting, ReadingPair, SealedSide, StoredAdapter,
};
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
use zend::session::sealed_fresh::SealedFresh;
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

/// What a run sums its pairs into.
enum Sink {
    Linear(Fitting),
    Core(CorePass),
}

impl Sink {
    fn new(form: Form) -> Self {
        match form {
            Form::Linear => Sink::Linear(Fitting::new()),
            Form::ClassCore => Sink::Core(CorePass::new()),
        }
    }

    fn add_layer(
        &mut self,
        matched: &Matched,
        layer: usize,
        rows: &LayerRows,
        classes: &[usize],
        held_out: bool,
    ) -> anyhow::Result<()> {
        match self {
            Sink::Linear(f) => f.add_layer(matched, layer, rows, held_out),
            Sink::Core(p) => p.add_layer(matched.layers, layer, rows, classes, held_out),
        }
    }

    fn count_pair(&mut self, held_out: bool) {
        if let Sink::Core(p) = self {
            p.count_pair(held_out);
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

/// `pair` into `sink` a KV layer at a time, and its kept rows into a capture
/// folder under `capture` when one is given: its corrected sections and rows.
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
        match (capture, keep.as_ref()) {
            (Some(dir), Some(keep)) => {
                let (rows, context) = pair.layer_with_context(layer)?;
                sink.add_layer(matched, layer, &rows, &classes, held_out)?;
                write_layer(dir, layer, &rows, keep, &context)?;
                shape = Some((rows.n_kv_head, rows.head_dim));
            }
            _ => {
                let rows = pair.layer(layer)?;
                sink.add_layer(matched, layer, &rows, &classes, held_out)?;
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
    let mut draw = Draw::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x7e51f);
    let picks: Vec<usize> = draw
        .sample(z.pool.len(), z.pool.len())
        .into_iter()
        .filter(|at| !z.used.contains(at))
        .take(n)
        .collect();
    let reqs: Vec<_> = picks
        .into_iter()
        .map(|at| {
            let (mut req, what) = draw_request(&mut draw, &z.files, z.pool[at], z.max_after_tokens);
            req.n = tokens;
            (req, what)
        })
        .collect();
    let run_all = |label: &str| -> Vec<Option<SealedFresh>> {
        reqs.iter()
            .enumerate()
            .map(|(i, (req, what))| {
                let start = Instant::now();
                let mut placed = req.after.clone();
                placed.extend(req.file.iter().cloned());
                let got = z
                    .session
                    .restore_recorded_files(&placed)
                    .and_then(|_| z.session.sealed_fresh(req));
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

/// The class core solved at each rank, the best held out kept: written as
/// `class_core.json` and, with a frame, `adapter.safetensors`; then verified.
fn class_core(args: &Args, pass: &CorePass, drawn: &Drawn, run: &Value) -> anyhow::Result<()> {
    let (fit_pairs, held_pairs) = pass.pairs();
    println!("\nclass core over {fit_pairs} fitting and {held_pairs} held-out pairs");
    let mut ranks = Vec::new();
    let mut best: Option<(usize, SolvedPass)> = None;
    for &rank in &args.core_ranks {
        let start = Instant::now();
        let solved = pass.solve(rank)?;
        println!(
            "rank {rank:>2}: held-out share {:.2}% · {:.0} s",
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
    println!("kept rank {rank}: {:.2}% held out", solved.share * 100.0);
    std::fs::create_dir_all(&args.out)?;
    let mut report = json!({"run": run, "ranks": ranks, "kept_rank": rank, "share": solved.share});
    if let Some(frame) = drawn.frame {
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
        if let (Some(z), true) = (&drawn.zend, args.verify > 0) {
            report["verify"] = verify(z, &adapter, args.verify, args.verify_tokens, args.seed)?;
        }
    }
    std::fs::write(
        args.out.join("class_core.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("wrote {}", args.out.join("class_core.json").display());
    Ok(())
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
        args.pairs > 0 && args.held_out > 0 && args.rank > 0,
        "--pairs, --held-out and --rank must be above zero"
    );
    anyhow::ensure!(
        args.core_ranks.iter().all(|&r| (1..=32).contains(&r)),
        "the class core's ranks are 1 to 32, the kernels' widest"
    );
    let mut sink = Sink::new(args.form);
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
        "drawn": drawn.run,
    });
    match &sink {
        Sink::Linear(fitting) => {
            let report = fitting.report(args.rank, args.ridge)?;
            println!("\n{}", report.table());
            report.save(&args.out, &run, drawn.trunk)?;
            println!("wrote {}", args.out.display());
        }
        Sink::Core(pass) => class_core(&args, pass, &drawn, &run)?,
    }
    Ok(())
}
