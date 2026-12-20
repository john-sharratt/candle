//! decode_ab — correctness + throughput harness for the paged-decode INT8 kernel.
//!
//! Drives the INT8 split-KV / warp-stripe / batched-M decode kernel over
//! synthetic fixtures and reports correctness against an FP32 ground truth plus
//! throughput. (Historically this was an A/B harness vs the legacy V2 kernel;
//! that kernel has been removed, so the FP32 golden is now the reference.)
//!
//! Test data is fully synthetic and deterministic: a KV arena is populated by
//! prefilling hash-seeded tokens at a chosen storage format, then a single
//! decode step is run on freshly-rebuilt slot metadata. No model download or
//! capture/replay needed.
//!
//! Examples:
//!   cargo run --release --features cuda --example decode_ab -- compare
//!   cargo run --release --features cuda --example decode_ab -- compare \
//!       --scenarios gqa3_ctx512_b8 --formats q4_0,q8_0,f16 --out report.md
//!   cargo run --release --features cuda --example decode_ab -- bench --iters 200
//!   cargo run --release --features cuda --example decode_ab -- profile \
//!       --scenarios gqa4_ctx2048_b16 --formats rq-uni-q0_v-L0,rq-uni-q0_x-L0

mod adapter;
mod fixture;
mod formats;
mod metrics;
mod report;
mod scenarios;
mod timing;

use anyhow::{bail, Context, Result};
use candle::quantized::pinned_staging::PinnedStager;
use candle::{DType, Device};
use clap::{Parser, Subcommand};

use fixture::{Fixture, Rope};
use formats::{
    all_formats, deep_formats, default_formats, quant_formats, select_formats, ArenaFmt,
};
use metrics::Metrics;
use report::{
    render_bench, render_golden, render_profile, BenchRow, GoldenOutcome, GoldenRow, ProfileRow,
};
use scenarios::{
    default_scenarios, flash_next_deep_scenarios, flash_next_holed_scenarios, flash_next_scenarios,
    perf_scenarios, select_scenarios, single_decode_scenarios, suite_deep_scenarios,
    suite_scenarios, Scenario,
};
use timing::median;

#[derive(Parser)]
#[command(
    name = "decode_ab",
    about = "Correctness + throughput harness for the INT8 paged-decode kernel"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,

    /// Comma-separated scenario names to run (default: all).
    #[arg(long, global = true)]
    scenarios: Option<String>,

    /// Comma-separated arena-format labels to run (e.g. f16,q4_0,q8_0).
    #[arg(long, global = true)]
    formats: Option<String>,

    /// Sweep every kernel-supported arena format (overrides the default set).
    #[arg(long, global = true)]
    all_formats: bool,

    /// Write the markdown report to this file in addition to stdout.
    #[arg(long, global = true)]
    out: Option<String>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Check the INT8 decode kernel against FP32 attention (identity RoPE) over
    /// the context AS STORED — dequantized, scaled and placed exactly as the
    /// kernels read it — and gate on that; the cosine against the unquantized
    /// truth is reported beside it as the format's precision.
    Compare {
        /// Pass gate: min cosine of the int8 output vs FP32 attention over the
        /// stored context. With the storage format's loss taken out of the
        /// reference, what is left is the kernel's own INT8 arithmetic, the
        /// same few parts in 10⁴ at every format and compression level; a
        /// structural bug — a wrong block, rank, scale, side or codebook —
        /// falls far below it at any precision. Calibrated on the prefill
        /// sweep over every format (RTX 4090 Mobile, 2026-10-01): the lowest
        /// correct cell reads 0.99971 (uniform Q0_X), the host codec
        /// mismatches the gate was built to catch read 0.98 and below.
        #[arg(long, default_value_t = 0.999)]
        stored_cosine_tol: f32,
    },
    /// Check the INT8 prefill kernel the same way: FP32 causal attention over
    /// the stored context plus the fresh tokens, gated as `compare` gates the
    /// decode.
    ComparePrefill {
        /// Pass gate: min cosine vs FP32 attention over the stored context.
        #[arg(long, default_value_t = 0.999)]
        stored_cosine_tol: f32,
        /// Fresh tokens per slot in the checked prefill.
        #[arg(long, default_value_t = 64)]
        prefill_tokens: usize,
    },
    /// Check the reading adapter's decode (`docs/kv_reading_adapter.md`
    /// §3.3) on segmented scenarios: the same decode with the adapter and
    /// without it, their difference against the FP32 reference correction of
    /// the stored context's per-class sums (gated), and the adapted output
    /// against FP32 attention plus that correction (reported). With
    /// `--prefill-tokens` the same of a prefill step of that many fresh tokens
    /// per slot.
    CompareAdapter {
        /// Pass gate: min cosine of the kernel's correction against the
        /// reference correction.
        #[arg(long, default_value_t = 0.999)]
        cosine_tol: f32,
        /// Check a prefill step of this many fresh tokens per slot instead of
        /// a decode step.
        #[arg(long)]
        prefill_tokens: Option<usize>,
    },
    /// Check the class bias's decode (`docs/kv_placed_unmask_theory.md` §4)
    /// on segmented scenarios: the decode with each corrected key's score
    /// biased by its class's K offset, against FP32 attention over the stored
    /// context with each corrected key less its class's offset (gated), and
    /// the same decode's output against FP32 attention without them
    /// (reported: how far the bias moved it).
    CompareBias {
        /// Pass gate: min cosine against FP32 attention over the biased keys.
        #[arg(long, default_value_t = 0.999)]
        cosine_tol: f32,
        /// Check a prefill step of this many fresh tokens per slot instead of
        /// a decode step.
        #[arg(long)]
        prefill_tokens: Option<usize>,
    },
    /// Benchmark per-call INT8 kernel time across the matrix.
    Bench {
        /// Timed iterations per (scenario, format).
        #[arg(long, default_value_t = 100)]
        iters: usize,
        /// Warmup iterations (untimed) before measuring.
        #[arg(long, default_value_t = 20)]
        warmup: usize,
    },
    /// Device time of every production stage that touches the stored arena:
    /// the seal (format selection + palette conversion), a decode step, and a
    /// batched prefill step over the stored context. Run it under `nsys
    /// profile -t cuda` for the per-kernel breakdown inside each stage.
    Profile {
        /// Timed decode steps per cell.
        #[arg(long, default_value_t = 50)]
        iters: usize,
        /// Timed prefill steps per cell.
        #[arg(long, default_value_t = 8)]
        prefill_iters: usize,
        /// New tokens per slot in each prefill step.
        #[arg(long, default_value_t = 64)]
        prefill_tokens: usize,
        /// Untimed warmup iterations of each timed stage.
        #[arg(long, default_value_t = 5)]
        warmup: usize,
        /// Decode and prefill with the reading adapter of each scenario's
        /// sections (segmented scenarios only).
        #[arg(long)]
        adapter: bool,
        /// Decode and prefill with an adapter whose class tables are all
        /// zero: the adapter's kernels with nothing to correct.
        #[arg(long)]
        adapter_empty: bool,
        /// Decode and prefill with the class bias of each scenario's sections
        /// (segmented scenarios only).
        #[arg(long)]
        bias: bool,
    },
    /// Comprehensive ground-truth regression suite: run the golden gate across
    /// the full quant × shape matrix in one pass. Defaults to a codec sweep
    /// (every codec at shallow/mid shapes) plus a depth/scale sweep (production
    /// native-INT8 formats at deep & large-batch shapes); `--scenarios` /
    /// `--formats` / `--all-formats` override either axis.
    Suite {
        /// Pass gate: min cosine vs FP32 attention over the stored context.
        #[arg(long, default_value_t = 0.999)]
        stored_cosine_tol: f32,
    },
}

fn resolve_matrix(cli: &Cli, is_suite: bool) -> Result<(Vec<Scenario>, Vec<ArenaFmt>)> {
    let scenarios = match &cli.scenarios {
        Some(f) => select_scenarios(f).map_err(|e| anyhow::anyhow!(e))?,
        None if is_suite => suite_scenarios(),
        None => default_scenarios(),
    };
    let formats = match (&cli.formats, cli.all_formats) {
        (Some(f), _) => select_formats(f).map_err(|e| anyhow::anyhow!(e))?,
        (None, true) => all_formats(),
        (None, false) if is_suite => quant_formats(),
        (None, false) => default_formats(),
    };
    if scenarios.is_empty() {
        bail!("no scenarios selected");
    }
    if formats.is_empty() {
        bail!("no formats selected");
    }
    Ok((scenarios, formats))
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let device = Device::cuda_if_available(0).context("opening CUDA device")?;
    if !device.is_cuda() {
        bail!("decode_ab requires a CUDA device (build with --features cuda and a GPU present)");
    }
    let stager = PinnedStager::new_from_device(&device);

    let is_suite = matches!(cli.cmd, Cmd::Suite { .. });
    let (scenarios, fmts) = resolve_matrix(&cli, is_suite)?;

    let markdown = match &cli.cmd {
        Cmd::Compare { stored_cosine_tol } => run_golden(
            &scenarios,
            &fmts,
            *stored_cosine_tol,
            Stage::Decode,
            &device,
            &stager,
        )?,
        Cmd::ComparePrefill {
            stored_cosine_tol,
            prefill_tokens,
        } => run_golden(
            &scenarios,
            &fmts,
            *stored_cosine_tol,
            Stage::Prefill(*prefill_tokens),
            &device,
            &stager,
        )?,
        Cmd::Bench { iters, warmup } => {
            // Default the bench to the batch-8 perf set (fills the MMA M dim),
            // the batch-1 deep-context single-decode set (the grid-starved
            // regime split-KV targets), and the wide-head Flash-Next shape at
            // shallow and deep context; an explicit --scenarios still overrides.
            let bench_scen = if cli.scenarios.is_none() {
                let mut s = perf_scenarios();
                s.extend(single_decode_scenarios());
                s.extend(flash_next_scenarios());
                s.extend(flash_next_deep_scenarios());
                s.extend(flash_next_holed_scenarios());
                s
            } else {
                scenarios.clone()
            };
            run_bench(&bench_scen, &fmts, *iters, *warmup, &device, &stager)?
        }
        Cmd::Profile {
            iters,
            prefill_iters,
            prefill_tokens,
            warmup,
            adapter,
            adapter_empty,
            bias,
        } => run_profile(
            &scenarios,
            &fmts,
            StageIters {
                decode: *iters,
                prefill: *prefill_iters,
                prefill_tokens: *prefill_tokens,
                warmup: *warmup,
                adapter: *adapter,
                adapter_empty: *adapter_empty,
                bias: *bias,
            },
            &device,
            &stager,
        )?,
        Cmd::CompareBias {
            cosine_tol,
            prefill_tokens,
        } => run_golden_bias(
            &scenarios,
            &fmts,
            *cosine_tol,
            prefill_tokens.map_or(Stage::Decode, Stage::Prefill),
            &device,
            &stager,
        )?,
        Cmd::CompareAdapter {
            cosine_tol,
            prefill_tokens,
        } => run_golden_adapter(
            &scenarios,
            &fmts,
            *cosine_tol,
            prefill_tokens.map_or(Stage::Decode, Stage::Prefill),
            &device,
            &stager,
        )?,
        Cmd::Suite { stored_cosine_tol } => {
            // Default suite = two sweeps:
            //   • CODEC: every quant format at the cheap shallow/mid shapes
            //     (resolve_matrix already set scenarios/fmts to
            //     suite_scenarios × quant_formats) — validates each codec.
            //   • DEPTH/SCALE: only the production native-INT8 formats at the
            //     expensive deep / large-batch shapes — exercises the deep-scan /
            //     split-KV path (codec-agnostic).
            // An explicit --scenarios/--formats/--all-formats collapses to one
            // flat group for ad-hoc runs.
            let overridden = cli.scenarios.is_some() || cli.formats.is_some() || cli.all_formats;
            let groups: Vec<(Vec<Scenario>, Vec<ArenaFmt>, &str)> = if overridden {
                vec![(scenarios.clone(), fmts.clone(), "override")]
            } else {
                vec![
                    (
                        scenarios.clone(),
                        fmts.clone(),
                        "codec sweep — all quants × shallow/mid shapes",
                    ),
                    (
                        suite_deep_scenarios(),
                        deep_formats(),
                        "depth/scale — Q8_0/Q4_0/f16 × deep & large-batch shapes",
                    ),
                ]
            };
            let mut golden = String::from("# Decode suite — vs FP32 over the stored context\n");
            for (scn, fmt, label) in &groups {
                golden.push_str(&format!("\n## {label}\n\n"));
                golden.push_str(&run_golden(
                    scn,
                    fmt,
                    *stored_cosine_tol,
                    Stage::Decode,
                    &device,
                    &stager,
                )?);
            }
            golden
        }
    };

    println!("{markdown}");
    if let Some(path) = &cli.out {
        std::fs::write(path, &markdown).with_context(|| format!("writing report to {path}"))?;
        eprintln!("report written to {path}");
    }
    Ok(())
}

/// Which kernel a golden check runs: one decode step, or a prefill of that
/// many fresh tokens per slot over the stored context.
#[derive(Clone, Copy)]
enum Stage {
    Decode,
    Prefill(usize),
}

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Stage::Decode => "decode",
            Stage::Prefill(_) => "prefill",
        }
    }
}

/// The golden gate: run the int8 kernel for each cell, compare it to FP32
/// attention over the context as stored (the gate) and over the unquantized
/// truth (the format's precision, reported), and pass/FAIL on the first.
fn run_golden(
    scenarios: &[Scenario],
    fmts: &[ArenaFmt],
    stored_cosine_tol: f32,
    stage: Stage,
    device: &Device,
    stager: &PinnedStager,
) -> Result<String> {
    let mut rows = Vec::new();
    let mut any_fail = false;
    'outer: for sc in scenarios {
        for &fmt in fmts {
            eprint!("golden  {:<24} {:<14} ... ", sc.name, fmt.label());
            let outcome = match golden_cell(sc, fmt, stage, device, stager) {
                Ok((stored, truth)) => {
                    let passed = stored.cosine >= stored_cosine_tol;
                    any_fail |= !passed;
                    eprintln!(
                        "{} stored_cos={:.6} truth_cos={:.5} truth_mae={:.2e}",
                        if passed { "pass" } else { "FAIL" },
                        stored.cosine,
                        truth.cosine,
                        truth.mae,
                    );
                    GoldenOutcome::Ran {
                        stored,
                        truth,
                        passed,
                    }
                }
                Err(e) => {
                    let msg = short_err(&e);
                    eprintln!("skip ({msg})");
                    if is_context_fatal(&msg) {
                        rows.push(GoldenRow {
                            scenario: sc.name.to_string(),
                            format: fmt.label(),
                            outcome: GoldenOutcome::Skipped(msg),
                        });
                        eprintln!("FATAL: CUDA context poisoned — stopping early.");
                        break 'outer;
                    }
                    GoldenOutcome::Skipped(msg)
                }
            };
            rows.push(GoldenRow {
                scenario: sc.name.to_string(),
                format: fmt.label(),
                outcome,
            });
        }
    }
    if any_fail {
        eprintln!(
            "note: one or more GOLDEN cells FAILED — the kernel diverged from attention over \
             the context it was given."
        );
    }
    Ok(render_golden(stage.name(), &rows, stored_cosine_tol))
}

/// One cell: the int8 kernel's output against FP32 attention over the stored
/// context, and against FP32 attention over the unquantized truth. The
/// fixture is built fresh with identity RoPE (the references are plain
/// attention), which guarantees pristine, deterministic input — a decode or
/// prefill commits its tokens, so fixtures are not reused across checks. The
/// stored context is read before the kernel runs; it is the prefilled
/// tokens, which neither kernel rewrites.
fn golden_cell(
    sc: &Scenario,
    fmt: ArenaFmt,
    stage: Stage,
    device: &Device,
    stager: &PinnedStager,
) -> candle::Result<(Metrics, Metrics)> {
    if !sc.head_dim_supported() {
        candle::bail!("head_dim {} unsupported", sc.head_dim);
    }
    if matches!(
        (stage, fmt),
        (Stage::Prefill(_), ArenaFmt::Float(DType::F8E4M3))
    ) {
        // FP8 is a post-seal storage format: a prefill's compute dtype is its
        // cache's, F16/BF16 only, and production never prefills over a cache
        // forced to F8E4M3 (`prefill_utils`). Its read path is the decode's.
        candle::bail!("no FP8 prefill: FP8 is a post-seal storage format");
    }
    let mut fix = Fixture::build(sc, fmt, Rope::Identity, device, stager)?;
    let stored: Vec<(Vec<f32>, Vec<f32>)> = (0..sc.num_slots)
        .map(|s| fix.stored_context(s))
        .collect::<candle::Result<_>>()?;
    let stored_ctx = |s: usize| Ok(stored[s].clone());
    let truth_ctx = |s: usize| fixture::synthetic_context(sc, s, device);
    let (out, gold_stored, gold_truth) = match stage {
        Stage::Decode => (
            fix.decode(device, stager)?.0,
            fixture::golden_decode(sc, device, stored_ctx)?,
            fixture::golden_decode(sc, device, truth_ctx)?,
        ),
        Stage::Prefill(n) => (
            fix.prefill_step(n, device, stager)?.0,
            fixture::golden_prefill(sc, n, device, stored_ctx)?,
            fixture::golden_prefill(sc, n, device, truth_ctx)?,
        ),
    };
    Ok((
        Metrics::compute(&gold_stored, &out, sc.n_q_head, sc.head_dim)?,
        Metrics::compute(&gold_truth, &out, sc.n_q_head, sc.head_dim)?,
    ))
}

fn run_bench(
    scenarios: &[Scenario],
    fmts: &[ArenaFmt],
    iters: usize,
    warmup: usize,
    device: &Device,
    stager: &PinnedStager,
) -> Result<String> {
    let mut rows = Vec::new();
    'outer: for sc in scenarios {
        for &fmt in fmts {
            if !sc.head_dim_supported() {
                continue;
            }
            eprint!("bench   {:<24} {:<8} ... ", sc.name, fmt.label());
            let run = || -> candle::Result<std::time::Duration> {
                let mut fix = Fixture::build(sc, fmt, Rope::Real, device, stager)?;
                for _ in 0..warmup {
                    let _ = fix.decode(device, stager)?;
                }
                let mut ts: Vec<std::time::Duration> = Vec::with_capacity(iters.max(1));
                for _ in 0..iters.max(1) {
                    let (_, dt) = fix.decode(device, stager)?;
                    ts.push(dt);
                }
                ts.sort();
                Ok(ts[ts.len() / 2])
            };
            let int8 = match run() {
                Ok(d) => d,
                Err(e) => {
                    let msg = short_err(&e);
                    eprintln!("skip ({msg})");
                    if is_context_fatal(&msg) {
                        eprintln!(
                            "FATAL: CUDA context poisoned by {}/{} — stopping bench early.",
                            sc.name,
                            fmt.label()
                        );
                        break 'outer;
                    }
                    continue;
                }
            };
            let int8_us = int8.as_secs_f64() * 1e6;
            let tps = sc.num_slots as f64 * 1e6 / int8_us;
            eprintln!("int8={int8_us:.1}µs ({tps:.0} tok/s)");
            rows.push(BenchRow {
                scenario: sc.name.to_string(),
                format: fmt.label(),
                num_slots: sc.num_slots,
                int8_us,
            });
        }
    }
    Ok(render_bench(&rows))
}

/// How much of each stage `run_profile` times.
struct StageIters {
    decode: usize,
    prefill: usize,
    prefill_tokens: usize,
    warmup: usize,
    /// Decode and prefill with the reading adapter attached.
    adapter: bool,
    /// Decode and prefill with an adapter that corrects nothing attached: the
    /// cost of the adapter's kernels themselves.
    adapter_empty: bool,
    /// Decode and prefill with the class bias attached.
    bias: bool,
}

/// The reading adapter's gate: per cell, two fresh identity-RoPE fixtures of
/// the same scenario take one step of `stage`, one with the adapter; their
/// difference is the kernel's correction, held to the FP32 correction of the
/// stored context's per-class sums.
fn run_golden_adapter(
    scenarios: &[Scenario],
    fmts: &[ArenaFmt],
    cosine_tol: f32,
    stage: Stage,
    device: &Device,
    stager: &PinnedStager,
) -> Result<String> {
    let mut out = format!(
        "# decode_ab adapter ({}) — the kernel's correction against FP32\n\n\
         | scenario | format | correction cos | correction rel err | adapted vs FP32 cos | gate |\n\
         |---|---|---|---|---|---|\n",
        stage.name()
    );
    let mut any_fail = false;
    for sc in scenarios.iter().filter(|s| !s.segments.is_empty()) {
        for &fmt in fmts {
            eprint!("adapter {:<24} {:<14} ... ", sc.name, fmt.label());
            let cell = || -> candle::Result<(f32, f32, f32)> {
                let mut with = Fixture::build(sc, fmt, Rope::Identity, device, stager)?;
                with.attach_adapter(false, device)?;
                let stored: Vec<(Vec<f32>, Vec<f32>)> = (0..sc.num_slots)
                    .map(|s| with.stored_context(s))
                    .collect::<candle::Result<_>>()?;
                let mut base = Fixture::build(sc, fmt, Rope::Identity, device, stager)?;
                let (adapted, plain) = match stage {
                    Stage::Decode => (
                        with.decode(device, stager)?.0,
                        base.decode(device, stager)?.0,
                    ),
                    Stage::Prefill(n) => (
                        with.prefill_step(n, device, stager)?.0,
                        base.prefill_step(n, device, stager)?.0,
                    ),
                };
                let flat = |t: &candle::Tensor| -> candle::Result<Vec<f32>> {
                    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
                };
                let (a, b) = (flat(&adapted)?, flat(&plain)?);
                let adapter = with.adapter().expect("attached");
                let ctx = |s: usize| Ok(stored[s].clone());
                let reference = match stage {
                    Stage::Decode => fixture::golden_correction(sc, device, adapter, ctx)?,
                    Stage::Prefill(n) => {
                        fixture::golden_prefill_correction(sc, n, device, adapter, ctx)?
                    }
                };
                let kernel: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
                let dot: f64 = kernel
                    .iter()
                    .zip(&reference)
                    .map(|(x, y)| f64::from(x * y))
                    .sum();
                let nk: f64 = kernel.iter().map(|x| f64::from(x * x)).sum::<f64>().sqrt();
                let nr: f64 = reference
                    .iter()
                    .map(|x| f64::from(x * x))
                    .sum::<f64>()
                    .sqrt();
                let err: f64 = kernel
                    .iter()
                    .zip(&reference)
                    .map(|(x, y)| f64::from((x - y) * (x - y)))
                    .sum::<f64>()
                    .sqrt();
                let gold = match stage {
                    Stage::Decode => fixture::golden_decode(sc, device, ctx)?,
                    Stage::Prefill(n) => fixture::golden_prefill(sc, n, device, ctx)?,
                };
                let gold: Vec<f32> = flat(&gold)?
                    .iter()
                    .zip(&reference)
                    .map(|(g, c)| g + c)
                    .collect();
                let gold = candle::Tensor::from_vec(gold, adapted.shape(), device)?;
                let full = Metrics::compute(&gold, &adapted, sc.n_q_head, sc.head_dim)?;
                Ok((
                    (dot / (nk * nr).max(1e-30)) as f32,
                    (err / nr.max(1e-30)) as f32,
                    full.cosine,
                ))
            };
            match cell() {
                Ok((cos, rel, full)) => {
                    let pass = cos >= cosine_tol;
                    any_fail |= !pass;
                    eprintln!(
                        "{} correction_cos={cos:.6} rel_err={rel:.2e} adapted_cos={full:.6}",
                        if pass { "pass" } else { "FAIL" }
                    );
                    out.push_str(&format!(
                        "| {} | {} | {cos:.6} | {rel:.2e} | {full:.6} | {} |\n",
                        sc.name,
                        fmt.label(),
                        if pass { "pass" } else { "FAIL" }
                    ));
                }
                Err(e) => {
                    let msg = short_err(&e);
                    eprintln!("skip ({msg})");
                    out.push_str(&format!(
                        "| {} | {} | skip: {msg} | | | |\n",
                        sc.name,
                        fmt.label()
                    ));
                    if is_context_fatal(&msg) {
                        break;
                    }
                }
            }
        }
    }
    if any_fail {
        eprintln!("note: one or more adapter cells FAILED");
    }
    Ok(out)
}

/// The class bias's gate: per cell, an identity-RoPE fixture with the class
/// bias attached takes one step of `stage`; its output is held to FP32
/// attention over the stored context with every corrected key less its
/// class's offset, and set beside FP32 attention over the context as stored.
fn run_golden_bias(
    scenarios: &[Scenario],
    fmts: &[ArenaFmt],
    cosine_tol: f32,
    stage: Stage,
    device: &Device,
    stager: &PinnedStager,
) -> Result<String> {
    let mut out = format!(
        "# decode_ab class bias ({}) — the biased kernel against FP32\n\n\
         | scenario | format | vs FP32 biased cos | vs FP32 biased MAE | vs FP32 unbiased cos | gate |\n\
         |---|---|---|---|---|---|\n",
        stage.name()
    );
    let mut any_fail = false;
    for sc in scenarios.iter().filter(|s| !s.segments.is_empty()) {
        for &fmt in fmts {
            eprint!("bias {:<24} {:<14} ... ", sc.name, fmt.label());
            let cell = || -> candle::Result<(f32, f32, f32)> {
                let mut fix = Fixture::build(sc, fmt, Rope::Identity, device, stager)?;
                fix.attach_bias(device)?;
                let stored: Vec<(Vec<f32>, Vec<f32>)> = (0..sc.num_slots)
                    .map(|s| fix.stored_context(s))
                    .collect::<candle::Result<_>>()?;
                let out = match stage {
                    Stage::Decode => fix.decode(device, stager)?.0,
                    Stage::Prefill(n) => fix.prefill_step(n, device, stager)?.0,
                };
                let bias = fix.adapter().expect("attached");
                let biased_ctx = |s: usize| {
                    Ok(bias.biased_context(s, stored[s].clone(), sc.n_kv_head, sc.head_dim))
                };
                let plain_ctx = |s: usize| Ok(stored[s].clone());
                let (biased, plain) = match stage {
                    Stage::Decode => (
                        fixture::golden_decode(sc, device, biased_ctx)?,
                        fixture::golden_decode(sc, device, plain_ctx)?,
                    ),
                    Stage::Prefill(n) => (
                        fixture::golden_prefill(sc, n, device, biased_ctx)?,
                        fixture::golden_prefill(sc, n, device, plain_ctx)?,
                    ),
                };
                let with = Metrics::compute(&biased, &out, sc.n_q_head, sc.head_dim)?;
                let without = Metrics::compute(&plain, &out, sc.n_q_head, sc.head_dim)?;
                Ok((with.cosine, with.mae, without.cosine))
            };
            match cell() {
                Ok((cos, mae, plain)) => {
                    let pass = cos >= cosine_tol;
                    any_fail |= !pass;
                    eprintln!(
                        "{} biased_cos={cos:.6} mae={mae:.2e} unbiased_cos={plain:.6}",
                        if pass { "pass" } else { "FAIL" }
                    );
                    let measures = format!("{cos:.6} | {mae:.2e} | {plain:.6}");
                    out_row(&mut out, sc, fmt, &measures, pass);
                }
                Err(e) => {
                    let msg = short_err(&e);
                    eprintln!("skip ({msg})");
                    out.push_str(&format!(
                        "| {} | {} | skip: {msg} | | | |\n",
                        sc.name,
                        fmt.label()
                    ));
                    if is_context_fatal(&msg) {
                        break;
                    }
                }
            }
        }
    }
    if any_fail {
        eprintln!("note: one or more class-bias cells FAILED");
    }
    Ok(out)
}

/// One gate table row: the cell, its measures and its verdict.
fn out_row(out: &mut String, sc: &Scenario, fmt: ArenaFmt, measures: &str, pass: bool) {
    out.push_str(&format!(
        "| {} | {} | {measures} | {} |\n",
        sc.name,
        fmt.label(),
        if pass { "pass" } else { "FAIL" }
    ));
}

/// The stage profile: per cell, build a real-RoPE fixture (the seal is timed
/// inside the build), then time decode steps, then prefill steps — each walks
/// the contexts forward, so the prefill reads the decoded tokens too.
fn run_profile(
    scenarios: &[Scenario],
    fmts: &[ArenaFmt],
    it: StageIters,
    device: &Device,
    stager: &PinnedStager,
) -> Result<String> {
    // A cold GPU clocks differently from one under load: the first cell of a
    // run otherwise reads ~20% slow. Run it once, untimed, before the matrix.
    if let (Some(sc), Some(&fmt)) = (
        scenarios.iter().find(|s| s.head_dim_supported()),
        fmts.first(),
    ) {
        eprintln!("profile warmup {} {}", sc.name, fmt.label());
        let mut fix = Fixture::build(sc, fmt, Rope::Real, device, stager)?;
        for _ in 0..it.decode.max(1) {
            fix.decode(device, stager)?;
        }
        for _ in 0..it.prefill.max(1) {
            fix.prefill_step(it.prefill_tokens, device, stager)?;
        }
    }
    let mut rows = Vec::new();
    'outer: for sc in scenarios {
        for &fmt in fmts {
            if !sc.head_dim_supported() {
                continue;
            }
            eprint!("profile {:<24} {:<14} ... ", sc.name, fmt.label());
            let run = || -> candle::Result<ProfileRow> {
                let mut fix = Fixture::build(sc, fmt, Rope::Real, device, stager)?;
                if it.bias {
                    fix.attach_bias(device)?;
                } else if it.adapter || it.adapter_empty {
                    fix.attach_adapter(it.adapter_empty, device)?;
                }
                for _ in 0..it.warmup {
                    fix.decode(device, stager)?;
                }
                let decode = median(
                    (0..it.decode.max(1))
                        .map(|_| fix.decode(device, stager).map(|(_, dt)| dt))
                        .collect::<candle::Result<_>>()?,
                );
                for _ in 0..it.warmup {
                    fix.decode_q8(device, stager)?;
                }
                let decode_q8 = median(
                    (0..it.decode.max(1))
                        .map(|_| fix.decode_q8(device, stager).map(|(_, dt)| dt))
                        .collect::<candle::Result<_>>()?,
                );
                for _ in 0..it.warmup {
                    fix.prefill_step(it.prefill_tokens, device, stager)?;
                }
                let prefill = median(
                    (0..it.prefill.max(1))
                        .map(|_| {
                            fix.prefill_step(it.prefill_tokens, device, stager)
                                .map(|(_, dt)| dt)
                        })
                        .collect::<candle::Result<_>>()?,
                );
                Ok(ProfileRow {
                    scenario: sc.name.to_string(),
                    format: fmt.label(),
                    seal_us: fix.seal.as_secs_f64() * 1e6,
                    decode_us: decode.as_secs_f64() * 1e6,
                    decode_q8_us: decode_q8.as_secs_f64() * 1e6,
                    prefill_tokens: it.prefill_tokens,
                    prefill_us: prefill.as_secs_f64() * 1e6,
                })
            };
            match run() {
                Ok(row) => {
                    eprintln!(
                        "seal={:.1}µs decode={:.1}µs decode_q8={:.1}µs prefill={:.1}µs",
                        row.seal_us, row.decode_us, row.decode_q8_us, row.prefill_us
                    );
                    rows.push(row);
                }
                Err(e) => {
                    let msg = short_err(&e);
                    eprintln!("skip ({msg})");
                    if is_context_fatal(&msg) {
                        eprintln!("FATAL: CUDA context poisoned — stopping profile early.");
                        break 'outer;
                    }
                }
            }
        }
    }
    Ok(render_profile(&rows))
}

/// Whether an error string indicates a CUDA context-poisoning failure (an
/// illegal memory access leaves the context dead; every subsequent CUDA call —
/// including unrelated allocations — will fail, so the run must stop).
fn is_context_fatal(msg: &str) -> bool {
    let m = msg.to_ascii_lowercase();
    m.contains("illegal") || m.contains("drivererror") || m.contains("cuda_error")
}

/// First line of an error, trimmed for table cells.
fn short_err(e: &candle::Error) -> String {
    let s = e.to_string();
    let first = s.lines().next().unwrap_or("");
    if first.len() > 80 {
        format!("{}…", &first[..79])
    } else {
        first.to_string()
    }
}
