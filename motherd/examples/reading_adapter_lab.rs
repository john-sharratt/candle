//! `reading_adapter_lab` — compare forms of the reading adapter on a capture
//! (`docs/kv_reading_adapter.md` §5.3), on the host alone.
//!
//! The capture is written by `reading_adapter --capture <dir>`. Every form —
//! linear, affine, a shift per class, a class core (one matrix whose argument
//! is the class), the section's context, and a nonlinear map's capacity — is
//! fitted on the same pairs in closed form, its ridge chosen on validation
//! pairs, and scored on test pairs, whole and by offset band. Prints a table
//! per form and writes `lab.json` beside the capture.
//! ```sh
//! cargo run --release -p motherd --example reading_adapter_lab -- \
//!   --capture D:\reading_adapter\cap1
//! ```

use std::fmt::Write as _;
use std::path::PathBuf;

use anyhow::Context;
use candle_conversation::reading_adapter::lab::blocks::Scheme;
use candle_conversation::reading_adapter::lab::{run, summarise, LabArgs};
use clap::Parser;
use serde_json::json;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(about = "Compare forms of the reading adapter on a capture")]
struct Args {
    /// The capture folder, a folder per pair.
    #[arg(long)]
    capture: PathBuf,
    /// The class core's rank.
    #[arg(long, default_value_t = 16)]
    rank: usize,
    /// Random features measuring a nonlinear map's capacity.
    #[arg(long, default_value_t = 512)]
    rf: usize,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Only these KV layers (repeatable); every layer when none.
    #[arg(long = "layer")]
    layers: Vec<usize>,
    /// At most this many pairs, from the first.
    #[arg(long, default_value_t = usize::MAX)]
    max_pairs: usize,
    /// The split's cycle: its last pair tested on, the one before validating
    /// (none in a cycle of 2, whose test pair then chooses the ridge).
    #[arg(long, default_value_t = 5)]
    cycle: usize,
    /// What a token's class reads: full, offset, ordinal, offset_member or
    /// offset_ordinal.
    #[arg(long, default_value = "full")]
    classes: String,
    /// Where `lab.json` is written; beside the capture when not given.
    #[arg(long)]
    out: Option<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
    let args = Args::parse();
    let lab = LabArgs {
        capture: args.capture.clone(),
        rank: args.rank,
        rf: args.rf,
        seed: args.seed,
        layers: args.layers.clone(),
        max_pairs: args.max_pairs,
        cycle: args.cycle,
        scheme: Scheme::parse(&args.classes)?,
    };
    let scores = run(&lab)?;
    let summary = summarise(&scores);

    let mut table = String::from("form                 epilogue  test     0-7    8-31     32+\n");
    for s in &summary {
        let _ = writeln!(
            table,
            "{:<20} {:<8} {:>6.3} {:>7.3} {:>7.3} {:>7.3}",
            s.form,
            if s.applicable { "yes" } else { "no" },
            s.test,
            s.bands[0].1,
            s.bands[1].1,
            s.bands[2].1
        );
    }
    println!("{table}");

    let out = args
        .out
        .unwrap_or_else(|| args.capture.with_extension("lab.json"));
    let body = json!({
        "capture": args.capture.display().to_string(),
        "rank": args.rank,
        "rf": args.rf,
        "seed": args.seed,
        "cycle": args.cycle,
        "classes": args.classes,
        "summary": summary,
        "scores": scores,
    });
    std::fs::write(&out, serde_json::to_string_pretty(&body)?)
        .with_context(|| format!("writing {}", out.display()))?;
    println!("wrote {}", out.display());
    Ok(())
}
