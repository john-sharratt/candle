//! Per-dim statistics of captured Q and K at the signature layers, the data
//! behind the version-2 signature's level threshold and the probe's int8
//! scale (`docs/provenance_signature_v2.md` §2–§3, `docs/provenance_selection_v2.md` §3.2).
//!
//! Over every token of every capture in a directory (`capture-q`'s
//! `<question id>.json`), per KV layer and band (Q, and K where captured):
//! - **the channels:** each dim's mean |x| over tokens and heads, its median
//!   over dims, and the dims past [`MASSIVE`] × that median, with how many are
//!   rotary;
//! - **the level bit:** for each threshold reference (the row's mean |x|, its
//!   median |x|), how often each dim's `|x| ≥ τ · reference` holds (`p_d`),
//!   binned into never, sometimes and always, and the mean `p(1 − p)`, the
//!   information a dim's bit carries;
//! - **int8:** for each scale rule (the row's max |x|, the max over the dims
//!   that are not massive, the massive ones saturating), the share of the
//!   ordinary dims' values that land on 2 or fewer int8 steps, and their
//!   relative quantisation error.
//!
//! A row is one token's layer: both KV heads, `n_kv_head × head_dim` values.

use std::fs;
use std::path::Path;

use anyhow::Context;
use candle_conversation::provenance::ProbeBand;

use crate::captured::{read_captured, read_captured_k};

/// A dim whose mean |x| is past this many times the median dim's is massive.
pub const MASSIVE: f32 = 4.0;

/// The level threshold, as a multiple of the row's reference magnitude.
pub const TAU: f32 = 1.5;

/// A `p_d` below this is "never", above `1 −` it "always".
pub const RARE: f32 = 0.02;

/// The KV layers read: L15, L43, L47.
pub const LAYERS: [(usize, &str); 3] = [(3, "L15"), (10, "L43"), (11, "L47")];

/// Rotary slots of the kernels' dim order: model dims `0..64` sit at slots
/// `0..32` and `128..160`, the pair of slot `i` at `i + 128`.
pub fn is_rope(d: usize) -> bool {
    d < 32 || (128..160).contains(&d)
}

/// What a row's level threshold is a multiple of.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reference {
    Mean,
    Median,
}

/// How a row's int8 scale is chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scale {
    /// `max |x| / 127` over the row.
    MaxAbs,
    /// `max |x| / 127` over the row's ordinary dims; massive ones saturate.
    MaxOrdinary,
}

/// The median of `v` (the mean of the middle two when even); 0 when empty.
pub fn median(v: &[f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(f32::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// Each head dim's mean |x| over `rows` and their heads.
pub fn mean_abs(rows: &[Vec<f32>], head_dim: usize) -> Vec<f32> {
    let mut sum = vec![0.0f64; head_dim];
    let mut n = 0usize;
    for r in rows {
        for head in r.chunks_exact(head_dim) {
            for (s, x) in sum.iter_mut().zip(head) {
                *s += x.abs() as f64;
            }
            n += 1;
        }
    }
    sum.iter().map(|s| (s / n.max(1) as f64) as f32).collect()
}

/// The dims of `mean` past [`MASSIVE`] × its median.
pub fn massive(mean: &[f32]) -> Vec<usize> {
    let m = median(mean);
    (0..mean.len()).filter(|&d| mean[d] > MASSIVE * m).collect()
}

/// Each head dim's `p_d`: the share of (row, head) vectors where
/// `|x_d| ≥ τ · reference`, the reference taken over the row.
pub fn level_rates(rows: &[Vec<f32>], head_dim: usize, reference: Reference) -> Vec<f32> {
    let mut set = vec![0usize; head_dim];
    let mut n = 0usize;
    for r in rows {
        let abs: Vec<f32> = r.iter().map(|x| x.abs()).collect();
        let refv = match reference {
            Reference::Mean => abs.iter().sum::<f32>() / abs.len().max(1) as f32,
            Reference::Median => median(&abs),
        };
        for head in abs.chunks_exact(head_dim) {
            for (s, a) in set.iter_mut().zip(head) {
                *s += usize::from(*a >= TAU * refv);
            }
            n += 1;
        }
    }
    set.iter().map(|&s| s as f32 / n.max(1) as f32).collect()
}

/// `rates` binned: dims never set, sometimes, always; and the mean `p(1 − p)`.
pub fn rate_bins(rates: &[f32]) -> (usize, usize, usize, f32) {
    let never = rates.iter().filter(|&&p| p < RARE).count();
    let always = rates.iter().filter(|&&p| p > 1.0 - RARE).count();
    let info = rates.iter().map(|p| p * (1.0 - p)).sum::<f32>() / rates.len().max(1) as f32;
    (never, rates.len() - never - always, always, info)
}

/// Over the ordinary dims (not in `big`) of every row quantised by `scale`:
/// the share of values at 2 or fewer int8 steps, and the relative error
/// `Σ(x − x̂)² / Σx²`.
pub fn int8_error(rows: &[Vec<f32>], head_dim: usize, big: &[usize], scale: Scale) -> (f32, f32) {
    let is_big = |i: usize| big.contains(&(i % head_dim));
    let (mut coarse, mut count) = (0usize, 0usize);
    let (mut err, mut energy) = (0.0f64, 0.0f64);
    for r in rows {
        let top = r
            .iter()
            .enumerate()
            .filter(|(i, _)| scale == Scale::MaxAbs || !is_big(*i))
            .map(|(_, x)| x.abs())
            .fold(0.0f32, f32::max);
        if top == 0.0 {
            continue;
        }
        let step = top / 127.0;
        for (i, &x) in r.iter().enumerate() {
            if is_big(i) {
                continue;
            }
            let q = (x / step).round().clamp(-127.0, 127.0);
            coarse += usize::from(q.abs() <= 2.0);
            count += 1;
            err += ((x - q * step) as f64).powi(2);
            energy += (x as f64).powi(2);
        }
    }
    (
        coarse as f32 / count.max(1) as f32,
        (err / energy.max(f64::MIN_POSITIVE)) as f32,
    )
}

/// Every token's row at KV layer `layer` of `b`.
pub fn layer_rows(b: &ProbeBand, layer: usize) -> Vec<Vec<f32>> {
    let w = b.width();
    let lw = b.n_kv_head * b.head_dim;
    b.values
        .chunks_exact(w)
        .map(|t| t[layer * lw..(layer + 1) * lw].to_vec())
        .collect()
}

/// The report for one band's rows at one layer.
fn report(name: &str, rows: &[Vec<f32>], head_dim: usize) {
    let mean = mean_abs(rows, head_dim);
    let big = massive(&mean);
    let med = median(&mean);
    let top = mean.iter().copied().fold(0.0f32, f32::max);
    println!(
        "  {name}: {} rows; dim mean|x| median {med:.4}, max {top:.4} ({:.1}×); {} massive (> {MASSIVE}×), {} rotary: {:?}",
        rows.len(),
        top / med.max(f32::MIN_POSITIVE),
        big.len(),
        big.iter().filter(|&&d| is_rope(d)).count(),
        big
    );
    for reference in [Reference::Mean, Reference::Median] {
        let (never, some, always, info) = rate_bins(&level_rates(rows, head_dim, reference));
        println!(
            "    level τ{TAU} × row {reference:?}: never {never}, sometimes {some}, always {always} of {head_dim}; mean p(1−p) {info:.3}"
        );
    }
    for scale in [Scale::MaxAbs, Scale::MaxOrdinary] {
        let (coarse, err) = int8_error(rows, head_dim, &big, scale);
        println!(
            "    int8 {scale:?}: ordinary values at ≤2 steps {:.1}%, relative error {:.2e}",
            100.0 * coarse,
            err
        );
    }
}

/// The statistics over every capture in `dir`.
pub fn run(dir: &Path) -> anyhow::Result<()> {
    let mut ids: Vec<String> = fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            e.file_name()
                .to_str()
                .and_then(|n| n.strip_suffix(".json"))
                .map(str::to_string)
        })
        .collect();
    ids.sort();
    let mut qs: Vec<ProbeBand> = Vec::new();
    let mut ks: Vec<ProbeBand> = Vec::new();
    for id in &ids {
        if let Some((q, _)) = read_captured(dir, id)? {
            qs.push(q);
        }
        if let Some(k) = read_captured_k(dir, id)? {
            ks.push(k);
        }
    }
    println!(
        "{} captures in {}: {} with Q, {} with K",
        ids.len(),
        dir.display(),
        qs.len(),
        ks.len()
    );
    let Some(head_dim) = qs.first().map(|b| b.head_dim) else {
        anyhow::bail!("no captured Q in {}", dir.display());
    };
    for (layer, label) in LAYERS {
        println!("{label} (KV layer {layer}):");
        let q: Vec<Vec<f32>> = qs.iter().flat_map(|b| layer_rows(b, layer)).collect();
        report("Q", &q, head_dim);
        if !ks.is_empty() {
            let k: Vec<Vec<f32>> = ks.iter().flat_map(|b| layer_rows(b, layer)).collect();
            report("K", &k, head_dim);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The median is the middle value**, or the mean of the middle two.
    #[test]
    fn the_median_is_the_middle() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(median(&[]), 0.0);
    }

    /// **A dim past 4× the median dim is massive**; rotary slots are counted
    /// by the kernels' order.
    #[test]
    fn a_dim_past_four_medians_is_massive() {
        // Head dim 4, two heads a row: dim 2 averages 10, the rest 1.
        let rows = vec![vec![1.0, -1.0, 10.0, 1.0, -1.0, 1.0, -10.0, 1.0]];
        let mean = mean_abs(&rows, 4);
        assert_eq!(mean, vec![1.0, 1.0, 10.0, 1.0]);
        assert_eq!(massive(&mean), vec![2]);
        assert!(is_rope(0) && is_rope(31) && is_rope(128) && is_rope(159));
        assert!(!is_rope(32) && !is_rope(127) && !is_rope(160));
    }

    /// **A massive channel takes the mean-based level from every other dim**;
    /// the median-based level keeps it for the dims that are large.
    #[test]
    fn a_massive_channel_takes_the_mean_based_level() {
        // One head of 8: dim 0 at 40, dim 1 at 2, the rest at 1. Mean |x| =
        // 48/8 = 6, so only dim 0 clears 1.5 × it. Median |x| = 1, so dims 0
        // and 1 clear 1.5.
        let rows = vec![vec![40.0, 2.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0]];
        assert_eq!(
            level_rates(&rows, 8, Reference::Mean),
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            level_rates(&rows, 8, Reference::Median),
            vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(rate_bins(&[0.0, 0.5, 1.0, 0.0]), (2, 1, 1, 0.0625));
    }

    /// **A max-abs scale leaves the ordinary dims a few int8 steps when one
    /// channel is massive**; scaling on the ordinary dims gives them the range.
    #[test]
    fn a_max_abs_scale_starves_the_ordinary_dims() {
        // Dim 0 massive at 127, ordinary dims at 1 and −0.5: max-abs steps
        // are 1.0, so they quantise to 1 and −1 (error 0.25 of 1.25 energy).
        // Over the ordinary dims alone the step is 1/127: exact to the step.
        let rows = vec![vec![127.0, 1.0, -0.5, 0.0]];
        let big = [0usize];
        let (coarse, err) = int8_error(&rows, 4, &big, Scale::MaxAbs);
        assert_eq!(coarse, 1.0);
        assert_eq!(err, 0.2);
        let (coarse, err) = int8_error(&rows, 4, &big, Scale::MaxOrdinary);
        assert_eq!(coarse, 1.0 / 3.0);
        assert!(err < 1e-4, "{err}");
    }
}
