//! `runoff_sweep` — the cascaded matmul's variants fitted and scored from a
//! run-off's kept rows (`motherd/examples/reading_adapter --runoff
//! --runoff-rows DIR`), with no model and no GPU (`docs/kv_placed_unmask.md`
//! §11).
//!
//! The draws are split as the run-off splits them: the first `--held` of a
//! seed's draws scored, the next `--fit` fitted on — the first three quarters
//! of those summed, the last quarter choosing the ridge. Each variant is
//! fitted on the same draws and scored on the same held-out ones by the share
//! of the stored rows' first-layer error it leaves, by depth into a section.
//!
//! ```sh
//! cargo run --release -p candle-conversation --example runoff_sweep -- \
//!   --rows D:\reading_adapter\rows2 --variants v1,decayed,intra,aux
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Context;
use candle::Device;
use candle_conversation::reading_adapter::runoff::cache::decode;
use candle_conversation::reading_adapter::runoff::cascade_store::encode_map;
use candle_conversation::reading_adapter::runoff::cascade_train::RIDGES;
use candle_conversation::reading_adapter::runoff::{
    CascadeConfig, CascadeMap, CascadeTrainer, Fidelity, Reach, SealedRows, StageRows, Trained,
};
use clap::Parser;
use serde_json::{json, Value};

#[derive(Parser)]
#[command(about = "Fit and score the cascaded matmul's variants from a run-off's kept rows")]
struct Args {
    /// The run-off's kept rows.
    #[arg(long)]
    rows: PathBuf,
    /// The run-off's seed.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Draws scored: the seed's first.
    #[arg(long, default_value_t = 16)]
    held: usize,
    /// Draws fitted on, after the scored ones.
    #[arg(long, default_value_t = 24)]
    fit: usize,
    /// Every `stride`-th row of a fitting draw is summed.
    #[arg(long, default_value_t = 2)]
    stride: usize,
    /// The variants, by name (see `variant`); a `+` joins several into one.
    #[arg(long, value_delimiter = ',')]
    variants: Vec<String>,
    /// Where the results are written, as JSON.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Where each variant's fitted map is written, as the bytes a calibration
    /// stores (`runoff::cascade_store`): the last variant's is what is left.
    #[arg(long)]
    save_map: Option<PathBuf>,
}

/// A variant: a cascade's inputs, and whether it is a second stage on the
/// first cascade.
struct Variant {
    cfg: CascadeConfig,
    stacked: bool,
}

/// One named adjustment of `v` — or several joined by `+`, applied in turn.
fn variant(name: &str) -> anyhow::Result<Variant> {
    let mut v = Variant {
        cfg: CascadeConfig::v1(),
        stacked: false,
    };
    for part in name.split('+') {
        match part {
            "v1" => {}
            "rank12" => v.cfg.rank = 12,
            "bands10" => v.cfg.bounds = vec![4, 16, 32, 64, 128, 256, 512, 1024, 2048],
            "decayed" => v.cfg.reach = Reach::Decayed(0.7),
            "gap" => v.cfg.gap = true,
            "intra" => v.cfg.intra = Some(0.98),
            "intra90" => v.cfg.intra = Some(0.9),
            "aux" => v.cfg.aux = true,
            "stacked" => v.stacked = true,
            other => anyhow::bail!("no variant {other:?}"),
        }
    }
    Ok(v)
}

/// The kept draws of `seed` in `dir`, by index.
fn draws(dir: &Path, seed: u64) -> anyhow::Result<BTreeMap<usize, PathBuf>> {
    let prefix = format!("{seed}-");
    let mut out = BTreeMap::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = entry?.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(rest) = name.strip_prefix(&prefix) else {
            continue;
        };
        if let Some(i) = rest.split('-').next().and_then(|i| i.parse::<usize>().ok()) {
            out.insert(i, path);
        }
    }
    Ok(out)
}

fn load(path: &Path) -> anyhow::Result<SealedRows> {
    decode(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)
        .with_context(|| format!("decoding {}", path.display()))
}

/// The first stage's rows of a draw, when the variant is a second stage.
fn first_rows(first: Option<&CascadeMap>, rows: &SealedRows) -> anyhow::Result<Option<StageRows>> {
    first
        .map(|m| m.predict(&rows.draw, Some(&rows.aux), None, &Device::Cpu))
        .transpose()
}

/// A cascade of `cfg` trained on `fit` (fitted on, or choosing the ridge);
/// with `first`, a second stage stacked on it.
fn fit_cascade(
    cfg: &CascadeConfig,
    fit: &[(bool, PathBuf)],
    first: Option<&CascadeMap>,
    stride: usize,
) -> anyhow::Result<Trained> {
    let mut trainer = CascadeTrainer::new(cfg.clone(), stride, first.cloned())?;
    for (fitted_on, path) in fit {
        trainer.add(*fitted_on, load(path)?)?;
    }
    trainer.finish(&RIDGES)
}

/// The share of the stored rows' error `map` leaves on `held`, with `first`
/// its first stage when it is a second.
fn score(
    map: &CascadeMap,
    first: Option<&CascadeMap>,
    held: &[PathBuf],
) -> anyhow::Result<(Fidelity, Vec<f64>)> {
    let mut all = Fidelity::default();
    let mut each = Vec::new();
    for path in held {
        let rows = load(path)?;
        let own = first_rows(first, &rows)?;
        let got = map.predict(&rows.draw, Some(&rows.aux), own.as_ref(), &Device::Cpu)?;
        let mut mine = Fidelity::default();
        for (s, r) in rows.draw.sections.iter().zip(&got) {
            mine.add("arm", s, r, &rows.draw.flat, rows.draw.head_dim);
        }
        each.push(
            mine.total("arm")
                .and_then(|t| t.left_share())
                .unwrap_or(f64::NAN),
        );
        all.merge(&mine);
    }
    Ok((all, each))
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let found = draws(&args.rows, args.seed)?;
    let held: Vec<PathBuf> = (0..args.held)
        .filter_map(|i| found.get(&i).cloned())
        .collect();
    let split = args.held + (args.fit * 3).div_ceil(4).min(args.fit.saturating_sub(1));
    let fit: Vec<(bool, PathBuf)> = (args.held..args.held + args.fit)
        .filter_map(|i| found.get(&i).map(|p| (i < split, p.clone())))
        .collect();
    println!(
        "{} held-out draws, {} fitted on, {} choosing the ridge",
        held.len(),
        fit.iter().filter(|(f, _)| *f).count(),
        fit.iter().filter(|(f, _)| !*f).count()
    );
    anyhow::ensure!(
        !held.is_empty() && !fit.is_empty(),
        "no draws in {}",
        args.rows.display()
    );
    // The first cascade, once, for every stacked variant.
    let mut base: Option<CascadeMap> = None;
    let mut results = serde_json::Map::new();
    for name in &args.variants {
        let start = Instant::now();
        let v = variant(name)?;
        let first = if v.stacked {
            if base.is_none() {
                base = Some(fit_cascade(&CascadeConfig::v1(), &fit, None, args.stride)?.map);
            }
            base.as_ref()
        } else {
            None
        };
        let cfg = CascadeConfig {
            own_corrected: v.stacked,
            ..v.cfg
        };
        let Trained {
            map,
            held_share: val_share,
            rows,
        } = fit_cascade(&cfg, &fit, first, args.stride)?;
        let (fidelity, each) = score(&map, first, &held)?;
        let total = fidelity.total("arm").unwrap_or_default();
        let by: Vec<String> = fidelity.to_json()["arm"]["by_depth"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|b| {
                let depth = b["depth"].as_str()?;
                let share = b["left_share"].as_f64()?;
                ["0", "16-31", "128-255", "1024-2047"]
                    .contains(&depth)
                    .then(|| format!("{depth} {share:.3}"))
            })
            .collect();
        println!(
            "{name:<24} ridge {:e} · removes {:.1}% of the ridge draws' error · held-out left {:.3} \
             · by depth {} · {rows} rows fitted · {:.0} s",
            map.lambda,
            100.0 * val_share,
            total.left_share().unwrap_or(f64::NAN),
            by.join(", "),
            start.elapsed().as_secs_f64()
        );
        println!(
            "{name:<24} per draw {}",
            each.iter()
                .map(|x| format!("{x:.3}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        results.insert(
            name.clone(),
            json!({"ridge": map.lambda, "val_share": val_share, "rows": rows,
                   "held_left": total.left_share(), "per_draw": each,
                   "fidelity": fidelity.to_json()}),
        );
        if let Some(path) = &args.save_map {
            std::fs::write(path, encode_map(&map))?;
            println!("{name:<24} map written to {}", path.display());
        }
    }
    if let Some(out) = &args.out {
        std::fs::write(out, serde_json::to_vec_pretty(&Value::Object(results))?)?;
        println!("wrote {}", out.display());
    }
    Ok(())
}
