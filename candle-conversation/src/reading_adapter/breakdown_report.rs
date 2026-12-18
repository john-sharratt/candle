//! The fit read bucket by bucket (`docs/kv_reading_adapter.md` §5.2): for
//! each bucket of the held-out rows, the share of its displacement that three
//! forms of the adapter explain.
//!
//! - **shared**: the one map fitted over every placed row, as it is applied.
//! - **gain**: the same map scaled by the bucket's own gain, fitted on the
//!   bucket's fitting rows — what a per-chunk class read by the attention
//!   kernel, scaling one shared correction, would buy.
//! - **own**: a map fitted on the bucket's fitting rows alone — what a
//!   separate correction per class would buy.
//!
//! Gain close to shared says one map serves every bucket; gain well above it
//! says the strength of the correction depends on the bucket; own well above
//! gain says the bucket needs a correction of its own direction.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::Serialize;

use super::breakdown::{Axis, Bucket, BucketStats};
use super::fit::{best_gain, explained, explained_with_gain, fit, HeadFit};

/// One bucket of one KV head, held out.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BucketReport {
    pub kv_layer: usize,
    pub head: usize,
    pub axis: Axis,
    pub bucket: String,
    pub fit_rows: u64,
    pub held_rows: u64,
    pub held_relative_displacement: f64,
    /// The held rows' displacement energy, `Σ|y|²`: what the shares are of.
    pub held_energy: f64,
    pub shared: f64,
    pub gain: f64,
    pub with_gain: f64,
    /// `None` when the bucket has no fitting rows to fit a map of its own.
    pub own: Option<f64>,
}

/// One bucket over every KV head and layer: each share weighted by the held
/// displacement energy it is a share of.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BucketSummary {
    pub axis: Axis,
    pub bucket: String,
    /// Held rows summed over every KV head and layer.
    pub held_rows: u64,
    /// The bucket's share of all held-out displacement energy.
    pub energy_share: f64,
    pub shared: f64,
    pub with_gain: f64,
    /// Over the heads whose bucket was fitted on its own.
    pub own: Option<f64>,
}

/// `held`'s buckets for one head, against `fitting`'s, at `rank`, the head's
/// fit over every placed row `whole` given.
pub fn head_buckets(
    kv_layer: usize,
    head: usize,
    whole: &HeadFit,
    fitting: &BucketStats,
    held: &BucketStats,
    rank: usize,
    ridge: f64,
) -> anyhow::Result<Vec<BucketReport>> {
    let m = whole.reduced(rank);
    let mut out = Vec::new();
    for ((axis, bucket), ho) in held {
        let f = fitting.get(&(*axis, bucket.clone()));
        let gain = f.map_or(1.0, |f| best_gain(f, &m));
        let own = match f {
            Some(f) if f.rows > 0 => {
                let own = fit(f, ridge)?;
                Some(explained(ho, &own.reduced(rank)))
            }
            _ => None,
        };
        out.push(BucketReport {
            kv_layer,
            head,
            axis: *axis,
            bucket: bucket.clone(),
            fit_rows: f.map_or(0, |f| f.rows),
            held_rows: ho.rows,
            held_relative_displacement: ho.relative_displacement(),
            held_energy: ho.y_sq,
            shared: explained(ho, &m),
            gain,
            with_gain: explained_with_gain(ho, &m, gain),
            own,
        });
    }
    Ok(out)
}

/// The residual a map leaves, from its share and the energy it is a share of.
fn residual(share: f64, y_sq: f64) -> f64 {
    (1.0 - share) * y_sq
}

/// Every bucket summed over heads and layers.
pub fn summarise(reports: &[BucketReport]) -> Vec<BucketSummary> {
    #[derive(Default)]
    struct Sum {
        rows: u64,
        y_sq: f64,
        shared: f64,
        with_gain: f64,
        own_y_sq: f64,
        own: f64,
    }
    let mut sums: BTreeMap<Bucket, Sum> = BTreeMap::new();
    for r in reports {
        let y_sq = r.held_energy;
        let s = sums.entry((r.axis, r.bucket.clone())).or_default();
        s.rows += r.held_rows;
        s.y_sq += y_sq;
        s.shared += residual(r.shared, y_sq);
        s.with_gain += residual(r.with_gain, y_sq);
        if let Some(own) = r.own {
            s.own_y_sq += y_sq;
            s.own += residual(own, y_sq);
        }
    }
    let mut total: BTreeMap<Axis, f64> = BTreeMap::new();
    for ((axis, _), s) in &sums {
        *total.entry(*axis).or_default() += s.y_sq;
    }
    let share = |resid: f64, y_sq: f64| if y_sq > 0.0 { 1.0 - resid / y_sq } else { 0.0 };
    sums.into_iter()
        .map(|((axis, bucket), s)| BucketSummary {
            axis,
            bucket,
            held_rows: s.rows,
            energy_share: match total[&axis] {
                t if t > 0.0 => s.y_sq / t,
                _ => 0.0,
            },
            shared: share(s.shared, s.y_sq),
            with_gain: share(s.with_gain, s.y_sq),
            own: (s.own_y_sq > 0.0).then(|| share(s.own, s.own_y_sq)),
        })
        .collect()
}

/// One line per bucket of `summary`.
pub fn summary_table(summary: &[BucketSummary]) -> String {
    let mut out = String::from(
        "axis     bucket                    held rows  energy     shared  with gain      own\n",
    );
    for s in summary {
        let axis = match s.axis {
            Axis::Offset => "offset",
            Axis::Ordinal => "ordinal",
            Axis::Kind => "kind",
        };
        let own = s.own.map_or("-".to_string(), |o| format!("{o:.3}"));
        let _ = writeln!(
            out,
            "{axis:<8} {:<24} {:>10} {:>7.3} {:>10.3} {:>10.3} {:>8}",
            s.bucket, s.held_rows, s.energy_share, s.shared, s.with_gain, own
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reading_adapter::fit::cross_quad;
    use crate::reading_adapter::stats::HeadStats;

    /// Statistics of d = 1 rows: `Σx²`, `Σxy`, `Σy²`.
    fn one_dim(g: f64, c: f64, y_sq: f64, rows: u64) -> HeadStats {
        HeadStats {
            d: 1,
            rows,
            g: vec![g],
            c: vec![c],
            y_sq,
            x_sq: g,
        }
    }

    fn key(axis: Axis, name: &str) -> Bucket {
        (axis, name.to_string())
    }

    /// **Each bucket is read three ways.** The whole fit is `y = ½x`; the
    /// "near" bucket's rows are displaced by `x` (gain 2 reads them in full),
    /// the "far" bucket's by nothing (gain 0).
    #[test]
    fn each_bucket_is_read_three_ways() {
        // Whole: x = 2, 0, 0, 0 over four rows, y = 1, … → G 4, C 2, M = ½ (an
        // exact Cholesky factor, 2).
        let whole = fit(&one_dim(4.0, 2.0, 1.0, 4), 0.0).unwrap();
        assert_eq!(whole.m, vec![0.5]);
        let mut fitting = BucketStats::new();
        fitting.insert(key(Axis::Offset, "near"), one_dim(1.0, 1.0, 1.0, 1));
        fitting.insert(key(Axis::Offset, "far"), one_dim(1.0, 0.0, 0.0, 1));
        let held = fitting.clone();
        let reports = head_buckets(0, 0, &whole, &fitting, &held, 1, 0.0).unwrap();
        let near = reports.iter().find(|r| r.bucket == "near").unwrap();
        assert_eq!(
            cross_quad(&held[&key(Axis::Offset, "near")], &[0.5]),
            (0.5, 0.25)
        );
        assert_eq!(near.shared, 0.75);
        assert_eq!(near.gain, 2.0);
        assert_eq!(near.with_gain, 1.0);
        assert_eq!(near.own, Some(1.0));
        let far = reports.iter().find(|r| r.bucket == "far").unwrap();
        // Nothing displaced: no share to explain.
        assert_eq!((far.shared, far.gain, far.with_gain), (0.0, 0.0, 0.0));
    }

    /// **A bucket with no fitting rows has no map of its own**, and reads the
    /// shared map at gain 1.
    #[test]
    fn a_bucket_unseen_in_fitting_has_no_own_map() {
        let whole = fit(&one_dim(4.0, 2.0, 1.0, 4), 0.0).unwrap();
        let mut held = BucketStats::new();
        held.insert(key(Axis::Kind, "tools"), one_dim(1.0, 1.0, 1.0, 1));
        let reports = head_buckets(0, 0, &whole, &BucketStats::new(), &held, 1, 0.0).unwrap();
        assert_eq!(reports[0].own, None);
        assert_eq!(reports[0].gain, 1.0);
        assert_eq!(reports[0].fit_rows, 0);
    }

    /// **The summary weighs each head by its displacement energy**: shares of
    /// ½ on energy 1 and 1 on energy 3 sum to 1 − ½/4.
    #[test]
    fn the_summary_weighs_by_energy() {
        let report = |shared, own, held_energy| BucketReport {
            kv_layer: 0,
            head: 0,
            axis: Axis::Kind,
            bucket: "files".into(),
            fit_rows: 1,
            held_rows: 1,
            held_relative_displacement: 0.0,
            held_energy,
            shared,
            gain: 1.0,
            with_gain: shared,
            own,
        };
        let summary = summarise(&[report(0.5, Some(0.5), 1.0), report(1.0, None, 3.0)]);
        assert_eq!(summary.len(), 1);
        assert_eq!(summary[0].held_rows, 2);
        assert_eq!(summary[0].energy_share, 1.0);
        assert_eq!(summary[0].shared, 0.875);
        assert_eq!(summary[0].own, Some(0.5));
    }
}
