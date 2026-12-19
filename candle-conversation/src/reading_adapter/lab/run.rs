//! The lab's run over a capture (`docs/kv_reading_adapter.md` §5.3): every
//! form of the adapter fitted on the same pairs and scored on the same
//! held-out ones.
//!
//! The pairs are split by index in cycles ([`split_of`]): the last of each
//! cycle is the test set, the one before it the validation set, the rest are
//! fitted on. Per KV layer, two passes over
//! the pairs: the first sums the linear fit's statistics, which give the class
//! core's projection `A` and the random features' scale; the second builds
//! every token's full feature row and sums its Gram statistics per split. Each
//! form is solved from its blocks at each ridge, the ridge chosen on the
//! validation pairs, and scored on the test pairs, whole and by offset band.

use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::Serialize;

use super::super::capture::{read_layer, read_places, CaptureLayer, CapturePlaces};
use super::super::draw::Draw;
use super::super::fit::fit;
use super::super::normal_eq::Gram;
use super::super::stats::HeadStats;
use super::blocks::{rows, Basis, Block, Scheme, Widths};
use super::output::{output_basis, project_output};

/// A form of the adapter: the blocks it reads.
#[derive(Debug, Clone, Copy)]
pub struct Form {
    pub name: &'static str,
    pub blocks: &'static [Block],
    /// Whether a per-row epilogue can apply it (`docs/kv_reading_adapter.md`
    /// §3.3): linear in `v` given the token's class and its section.
    pub applicable: bool,
}

pub const FORMS: [Form; 9] = [
    Form {
        name: "linear",
        blocks: &[Block::V],
        applicable: true,
    },
    Form {
        name: "affine",
        blocks: &[Block::V, Block::One],
        applicable: true,
    },
    Form {
        name: "class_shift",
        blocks: &[Block::V, Block::Class],
        applicable: true,
    },
    Form {
        name: "class_core",
        blocks: &[Block::V, Block::Class, Block::Core],
        applicable: true,
    },
    // The class core without its per-class shift: what the attention kernels
    // apply from per-class sums of a·v alone, with no per-class attention mass.
    Form {
        name: "class_core_noshift",
        blocks: &[Block::V, Block::Core],
        applicable: true,
    },
    Form {
        name: "context",
        blocks: &[Block::V, Block::Class, Block::CtxAll, Block::CtxLocal],
        applicable: true,
    },
    Form {
        name: "class_core_context",
        blocks: &[
            Block::V,
            Block::Class,
            Block::Core,
            Block::CtxAll,
            Block::CtxLocal,
        ],
        applicable: true,
    },
    Form {
        name: "nonlinear",
        blocks: &[Block::V, Block::One, Block::Rf],
        applicable: false,
    },
    Form {
        name: "everything",
        blocks: &[
            Block::V,
            Block::Class,
            Block::Core,
            Block::CtxAll,
            Block::CtxLocal,
            Block::Rf,
        ],
        applicable: false,
    },
];

/// The ridges tried, each relative to a column's own energy.
pub const RIDGES: [f64; 3] = [1e-3, 1e-2, 1e-1];

/// The class core with its output reduced to its top `R` directions — the
/// width the attention kernels accumulate (`class_core::output`) — by `R`.
pub const OUT_FORMS: [(usize, &str); 4] = [
    (16, "class_core_out16"),
    (32, "class_core_out32"),
    (64, "class_core_out64"),
    (128, "class_core_out128"),
];

/// The class core with its linear part on `x` kept whole and only its class
/// part — the shift and the core, `[e_c | e_c ⊗ A·x]` — reduced to its top
/// `R` output directions, by `R`: a full-width placed sum and an `R`-wide one
/// in the kernels.
pub const SPLIT_FORMS: [(usize, &str); 3] = [
    (16, "class_core_split16"),
    (32, "class_core_split32"),
    (64, "class_core_split64"),
];

/// Offset bands the test share is broken down by.
pub const BANDS: [(usize, &str); 3] = [(0, "0-7"), (8, "8-31"), (32, "32+")];

fn band_of(offset: usize) -> usize {
    BANDS.iter().rposition(|&(e, _)| e <= offset).unwrap_or(0)
}

/// Which split pair `i` is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Fit,
    Val,
    Test,
}

/// Pair `i`'s split in cycles of `cycle` pairs: the last of each cycle is
/// tested on, the one before it validates, the rest are fitted on. A cycle
/// of 2 has no validation pair — the ridge is then chosen on the test pair,
/// an early indicator to be confirmed on a longer cycle.
pub fn split_of(i: usize, cycle: usize) -> Split {
    let at = i % cycle;
    if at + 1 == cycle {
        Split::Test
    } else if cycle >= 3 && at + 2 == cycle {
        Split::Val
    } else {
        Split::Fit
    }
}

/// One form on one KV head, scored on the test pairs.
#[derive(Debug, Clone, Serialize)]
pub struct FormScore {
    pub layer: usize,
    pub head: usize,
    pub form: &'static str,
    pub ridge: f64,
    pub val: f64,
    pub test: f64,
    pub test_energy: f64,
    /// By offset band: (band, share, energy).
    pub bands: Vec<(&'static str, f64, f64)>,
}

/// The lab's settings.
#[derive(Debug, Clone)]
pub struct LabArgs {
    pub capture: PathBuf,
    pub rank: usize,
    pub rf: usize,
    pub seed: u64,
    /// Only these KV layers, or every layer when empty.
    pub layers: Vec<usize>,
    /// At most this many pairs, from the first.
    pub max_pairs: usize,
    /// The split's cycle ([`split_of`]); at least 2.
    pub cycle: usize,
    /// What a token's class reads.
    pub scheme: Scheme,
}

/// A standard normal, by Box–Muller.
fn normal(draw: &mut Draw) -> f32 {
    let u1 = ((draw.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let u2 = ((draw.next_u64() >> 11) as f64) / (1u64 << 53) as f64;
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

/// The capture's pair folders, in name order.
pub fn pair_dirs(capture: &Path, max: usize) -> anyhow::Result<Vec<PathBuf>> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(capture)
        .with_context(|| format!("reading {}", capture.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("places.safetensors").is_file())
        .collect();
    dirs.sort();
    dirs.truncate(max);
    Ok(dirs)
}

/// Per pair, one layer's `y = fresh − sealed` and the sealed rows of `head`,
/// and the context of each row's section, `n × d` each.
struct HeadRows {
    sealed: Vec<f32>,
    y: Vec<f32>,
    ctx_all: Vec<f32>,
    ctx_local: Vec<f32>,
}

fn head_rows(places: &CapturePlaces, layer: &CaptureLayer, head: usize) -> HeadRows {
    let d = places.head_dim;
    let sealed = layer.sealed[head].clone();
    let y: Vec<f32> = layer.fresh[head]
        .iter()
        .zip(&sealed)
        .map(|(f, s)| f - s)
        .collect();
    let mut ctx_all = Vec::with_capacity(sealed.len());
    let mut ctx_local = Vec::with_capacity(sealed.len());
    for p in &places.places {
        let s = p.ordinal;
        ctx_all.extend_from_slice(&layer.context.all[head][s * d..(s + 1) * d]);
        ctx_local.extend_from_slice(&layer.context.local[head][s * d..(s + 1) * d]);
    }
    HeadRows {
        sealed,
        y,
        ctx_all,
        ctx_local,
    }
}

/// Every form on every head of `layer`, over `pairs` (their places read).
pub fn run_layer(
    args: &LabArgs,
    pairs: &[(PathBuf, CapturePlaces)],
    layer: usize,
) -> anyhow::Result<Vec<FormScore>> {
    let (n_kv_head, d) = pairs
        .first()
        .map(|(_, p)| (p.n_kv_head, p.head_dim))
        .context("no pairs")?;

    // Pass 1: the linear fit per head, for A and the scale of v.
    let mut linear: Vec<HeadStats> = (0..n_kv_head).map(|_| HeadStats::new(d)).collect();
    for (i, (dir, _)) in pairs.iter().enumerate() {
        if split_of(i, args.cycle) != Split::Fit {
            continue;
        }
        let data = read_layer(dir, layer)?;
        for (h, stats) in linear.iter_mut().enumerate() {
            stats.add(&data.sealed[h], &data.fresh[h])?;
        }
    }
    let widths = Widths {
        d,
        r: args.rank.min(d),
        rf: args.rf,
        classes: args.scheme.count(),
    };
    let mut draw = Draw::new(args.seed ^ layer as u64);
    let bases = linear
        .iter()
        .map(|stats| {
            let head = fit(stats, 1e-3)?;
            let (a, _) = head.lora(widths.r);
            let var = (stats.x_sq / (stats.rows.max(1) as f64 * d as f64)).max(1e-12);
            let scale = (1.0 / (d as f64 * var)).sqrt() as f32;
            Ok(Basis {
                widths,
                a,
                rf_w: (0..widths.rf * d)
                    .map(|_| normal(&mut draw) * scale)
                    .collect(),
                rf_b: (0..widths.rf).map(|_| normal(&mut draw)).collect(),
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    // Pass 2: every token's full row, summed per split, and per band on test.
    let p = widths.total();
    let fresh = || Gram::new(p, d);
    let mut fit_g: Vec<Gram> = (0..n_kv_head).map(|_| fresh()).collect();
    let mut val_g: Vec<Gram> = (0..n_kv_head).map(|_| fresh()).collect();
    let mut test_g: Vec<Gram> = (0..n_kv_head).map(|_| fresh()).collect();
    let mut band_g: Vec<Vec<Gram>> = (0..n_kv_head)
        .map(|_| BANDS.iter().map(|_| fresh()).collect())
        .collect();
    for (i, (dir, places)) in pairs.iter().enumerate() {
        let data = read_layer(dir, layer)?;
        let classes: Vec<usize> = places
            .places
            .iter()
            .map(|p| args.scheme.class_of(p))
            .collect();
        let bands: Vec<usize> = places.places.iter().map(|p| band_of(p.offset)).collect();
        for h in 0..n_kv_head {
            let hr = head_rows(places, &data, h);
            let z = rows(&bases[h], &hr.sealed, &classes, &hr.ctx_all, &hr.ctx_local)?;
            match split_of(i, args.cycle) {
                Split::Fit => fit_g[h].add(&z, &hr.y)?,
                Split::Val => val_g[h].add(&z, &hr.y)?,
                Split::Test => {
                    test_g[h].add(&z, &hr.y)?;
                    for (b, gram) in band_g[h].iter_mut().enumerate() {
                        let idx: Vec<usize> = (0..bands.len()).filter(|&t| bands[t] == b).collect();
                        let zb: Vec<f32> = idx
                            .iter()
                            .flat_map(|&t| z[t * p..(t + 1) * p].iter().copied())
                            .collect();
                        let yb: Vec<f32> = idx
                            .iter()
                            .flat_map(|&t| hr.y[t * d..(t + 1) * d].iter().copied())
                            .collect();
                        gram.add(&zb, &yb)?;
                    }
                }
            }
        }
    }

    // Solve every form, in parallel over forms, per head.
    let mut out = Vec::new();
    for h in 0..n_kv_head {
        let scores: Vec<anyhow::Result<FormScore>> = std::thread::scope(|s| {
            let handles: Vec<_> = FORMS
                .iter()
                .map(|form| {
                    // No validation pair in a cycle of 2: the test pair
                    // chooses the ridge.
                    let val = if val_g[h].rows > 0 {
                        &val_g[h]
                    } else {
                        &test_g[h]
                    };
                    let (fit_g, val_g, test_g, band_g) = (&fit_g[h], val, &test_g[h], &band_g[h]);
                    s.spawn(move || -> anyhow::Result<FormScore> {
                        let cols = widths.columns(form.blocks);
                        let mut best: Option<(f64, f64, Vec<f64>)> = None;
                        for &ridge in &RIDGES {
                            let w = fit_g.solve(&cols, ridge)?;
                            let val = val_g.explained(&cols, &w);
                            if best.as_ref().is_none_or(|(_, v, _)| val > *v) {
                                best = Some((ridge, val, w));
                            }
                        }
                        let (ridge, val, w) = best.context("no ridge")?;
                        Ok(FormScore {
                            layer,
                            head: h,
                            form: form.name,
                            ridge,
                            val,
                            test: test_g.explained(&cols, &w),
                            test_energy: test_g.y_sq,
                            bands: BANDS
                                .iter()
                                .zip(band_g)
                                .map(|(&(_, name), g)| (name, g.explained(&cols, &w), g.y_sq))
                                .collect(),
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|j| {
                    j.join()
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("a solve panicked")))
                })
                .collect()
        });
        let mut scores = scores.into_iter().collect::<anyhow::Result<Vec<_>>>()?;
        // The class core at its chosen ridge, its output reduced.
        let core = FORMS
            .iter()
            .find(|f| f.name == "class_core")
            .context("no class core form")?;
        let ridge = scores
            .iter()
            .find(|s| s.form == core.name)
            .map(|s| s.ridge)
            .context("the class core was not scored")?;
        let cols = widths.columns(core.blocks);
        let w = fit_g[h].solve(&cols, ridge)?;
        let energy = fit_g[h].output_energy(&cols, &w);
        // The class part's rows follow x's d rows.
        let class_cols = &cols[d..];
        let class_w = &w[d * d..];
        let class_energy = fit_g[h].output_energy(class_cols, class_w);
        let outs = OUT_FORMS.iter().map(|&(r_out, name)| {
            let basis = output_basis(&energy, d, r_out);
            (
                name,
                project_output(&w, cols.len(), d, &basis, r_out.min(d)),
            )
        });
        let splits = SPLIT_FORMS.iter().map(|&(r_out, name)| {
            let basis = output_basis(&class_energy, d, r_out);
            let mut split = w[..d * d].to_vec();
            split.extend(project_output(
                class_w,
                class_cols.len(),
                d,
                &basis,
                r_out.min(d),
            ));
            (name, split)
        });
        for (name, reduced) in outs.chain(splits) {
            let val = if val_g[h].rows > 0 {
                &val_g[h]
            } else {
                &test_g[h]
            };
            scores.push(FormScore {
                layer,
                head: h,
                form: name,
                ridge,
                val: val.explained(&cols, &reduced),
                test: test_g[h].explained(&cols, &reduced),
                test_energy: test_g[h].y_sq,
                bands: BANDS
                    .iter()
                    .zip(&band_g[h])
                    .map(|(&(_, band), g)| (band, g.explained(&cols, &reduced), g.y_sq))
                    .collect(),
            });
        }
        out.extend(scores);
    }
    Ok(out)
}

/// One form over every head and layer scored: each share weighed by the
/// energy it is a share of.
#[derive(Debug, Clone, Serialize)]
pub struct FormSummary {
    pub form: &'static str,
    pub applicable: bool,
    pub test: f64,
    pub bands: Vec<(&'static str, f64)>,
}

pub fn summarise(scores: &[FormScore]) -> Vec<FormSummary> {
    FORMS
        .iter()
        .map(|form| (form.name, form.applicable))
        .chain(OUT_FORMS.iter().map(|&(_, name)| (name, true)))
        .chain(SPLIT_FORMS.iter().map(|&(_, name)| (name, true)))
        .map(|(name, applicable)| {
            let of: Vec<&FormScore> = scores.iter().filter(|s| s.form == name).collect();
            let weigh = |pairs: &mut dyn Iterator<Item = (f64, f64)>| {
                let (mut resid, mut energy) = (0.0, 0.0);
                for (share, e) in pairs {
                    resid += (1.0 - share) * e;
                    energy += e;
                }
                if energy > 0.0 {
                    1.0 - resid / energy
                } else {
                    0.0
                }
            };
            FormSummary {
                form: name,
                applicable,
                test: weigh(&mut of.iter().map(|s| (s.test, s.test_energy))),
                bands: BANDS
                    .iter()
                    .enumerate()
                    .map(|(b, &(_, name))| {
                        (
                            name,
                            weigh(&mut of.iter().map(|s| (s.bands[b].1, s.bands[b].2))),
                        )
                    })
                    .collect(),
            }
        })
        .collect()
}

/// Every layer asked for, over the capture.
pub fn run(args: &LabArgs) -> anyhow::Result<Vec<FormScore>> {
    let dirs = pair_dirs(&args.capture, args.max_pairs)?;
    anyhow::ensure!(args.cycle >= 2, "a split cycle of {}", args.cycle);
    anyhow::ensure!(
        dirs.len() >= args.cycle,
        "{} pairs captured; the split needs {}",
        dirs.len(),
        args.cycle
    );
    let pairs = dirs
        .into_iter()
        .map(|dir| {
            let places = read_places(&dir)?;
            Ok((dir, places))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let layers: Vec<usize> = if args.layers.is_empty() {
        (0..pairs[0].1.layers).collect()
    } else {
        args.layers.clone()
    };
    let mut scores = Vec::new();
    for layer in layers {
        let started = std::time::Instant::now();
        let layer_scores = run_layer(args, &pairs, layer)?;
        tracing::info!(
            layer,
            secs = started.elapsed().as_secs_f64(),
            "lab: layer done"
        );
        scores.extend(layer_scores);
    }
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The last pair of a cycle is tested on, the one before it validates**;
    /// a cycle of 2 has no validation pair.
    #[test]
    fn the_split_cycles() {
        use Split::{Fit, Test, Val};
        let five: Vec<Split> = (0..10).map(|i| split_of(i, 5)).collect();
        assert_eq!(five, [Fit, Fit, Fit, Val, Test, Fit, Fit, Fit, Val, Test]);
        let two: Vec<Split> = (0..4).map(|i| split_of(i, 2)).collect();
        assert_eq!(two, [Fit, Test, Fit, Test]);
        let three: Vec<Split> = (0..3).map(|i| split_of(i, 3)).collect();
        assert_eq!(three, [Fit, Val, Test]);
    }

    /// **The summary weighs each head by its energy**: shares ½ on 1 and 1 on
    /// 3 sum to 1 − ½/4.
    #[test]
    fn the_summary_weighs_by_energy() {
        let score = |test, energy| FormScore {
            layer: 0,
            head: 0,
            form: "linear",
            ridge: 1e-3,
            val: 0.0,
            test,
            test_energy: energy,
            bands: vec![("0-7", test, energy), ("8-31", 0.0, 0.0), ("32+", 0.0, 0.0)],
        };
        let summary = summarise(&[score(0.5, 1.0), score(1.0, 3.0)]);
        let linear = summary.iter().find(|s| s.form == "linear").unwrap();
        assert_eq!(linear.test, 0.875);
        assert_eq!(linear.bands[0].1, 0.875);
        assert_eq!(linear.bands[1].1, 0.0);
    }

    /// **The normal draw is centred and of unit spread**, over many draws.
    #[test]
    fn the_normal_draw_is_standard() {
        let mut draw = Draw::new(3);
        let xs: Vec<f64> = (0..20000).map(|_| f64::from(normal(&mut draw))).collect();
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / xs.len() as f64;
        assert!(mean.abs() < 0.03, "{mean}");
        assert!((var - 1.0).abs() < 0.05, "{var}");
    }
}
