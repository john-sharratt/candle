//! A run's fit: every KV head's statistics over the fitting pairs and, apart,
//! over the held-out ones, whole and bucket by bucket; each head solved; the
//! held-out share of the displacement explained at each rank and in each
//! bucket; and the adapter written.

use std::fmt::Write as _;
use std::path::Path;

use anyhow::Context;
use serde::Serialize;

use super::bolt_on::{file_name, hex, write_adapter, Fitted};
use super::breakdown::{add_by_bucket, rows_by_bucket, BucketStats};
use super::breakdown_report::{
    head_buckets, summarise, summary_table, BucketReport, BucketSummary,
};
use super::fit::{explained, fit};
use super::pair::{Matched, ReadingPair};
use super::rows::LayerRows;
use super::stats::HeadStats;
use crate::persistence::content_hash::ContentHash;

/// Per KV layer, per KV head.
type Grid = Vec<Vec<HeadStats>>;

/// Per KV layer, per KV head, per bucket.
type BucketGrid = Vec<Vec<BucketStats>>;

/// One side's statistics: whole, and by bucket.
#[derive(Debug)]
struct Side {
    whole: Grid,
    buckets: BucketGrid,
}

impl Side {
    fn new(layers: usize, n_kv_head: usize, d: usize) -> Self {
        Self {
            whole: (0..layers)
                .map(|_| (0..n_kv_head).map(|_| HeadStats::new(d)).collect())
                .collect(),
            buckets: (0..layers)
                .map(|_| (0..n_kv_head).map(|_| BucketStats::new()).collect())
                .collect(),
        }
    }
}

/// The statistics of a run's pairs, the fitting ones and the held-out ones
/// apart. Sized by the first pair added.
#[derive(Debug, Default)]
pub struct Fitting {
    sides: Option<(Side, Side)>,
}

/// One rank's held-out share.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RankShare {
    pub rank: usize,
    pub explained: f64,
}

/// One KV head's fit.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HeadReport {
    pub kv_layer: usize,
    pub head: usize,
    pub fit_rows: u64,
    pub held_rows: u64,
    pub relative_displacement: f64,
    pub held_relative_displacement: f64,
    /// The held-out share of the displacement explained, by rank.
    pub held_explained: Vec<RankShare>,
    /// The share of the fitting pairs' own displacement at the adapter's rank.
    pub fitted_explained: f64,
}

/// A run's fit, and the adapter it makes.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub rank: usize,
    pub ridge: f64,
    pub heads: Vec<HeadReport>,
    /// Every head's held-out buckets at the adapter's rank.
    pub buckets: Vec<BucketReport>,
    /// The buckets over every head and layer.
    pub breakdown: Vec<BucketSummary>,
    /// `(name, A or B, shape)` per head, `layers.{l}.heads.{h}.lora_A` (`r × d`)
    /// and `lora_B` (`d × r`).
    #[serde(skip)]
    lora: Vec<(String, Vec<f32>, (usize, usize))>,
}

/// The ranks reported: powers of two below the head's width, the width, and
/// the adapter's own.
pub fn ranks(d: usize, rank: usize) -> Vec<usize> {
    let mut out: Vec<usize> = (0..).map(|i| 1usize << i).take_while(|&r| r < d).collect();
    out.push(d);
    out.push(rank.min(d));
    out.sort_unstable();
    out.dedup();
    out
}

impl Fitting {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `pair`'s placed rows at every KV layer, to the held-out statistics
    /// when `held_out`.
    pub fn add(&mut self, pair: &ReadingPair<'_>, held_out: bool) -> anyhow::Result<()> {
        for layer in 0..pair.matched.layers {
            let rows = pair.layer(layer)?;
            self.add_layer(&pair.matched, layer, &rows, held_out)?;
        }
        Ok(())
    }

    /// Add KV layer `layer`'s rows of a pair matched as `matched`, already
    /// read, to the held-out statistics when `held_out`.
    pub fn add_layer(
        &mut self,
        matched: &Matched,
        layer: usize,
        rows: &LayerRows,
        held_out: bool,
    ) -> anyhow::Result<()> {
        let by_bucket = rows_by_bucket(&matched.places);
        let layers = matched.layers;
        let (fitting, held) = self.sides.get_or_insert_with(|| {
            (
                Side::new(layers, rows.n_kv_head, rows.head_dim),
                Side::new(layers, rows.n_kv_head, rows.head_dim),
            )
        });
        let side = if held_out { held } else { fitting };
        let (heads, buckets) = match (side.whole.get_mut(layer), side.buckets.get_mut(layer)) {
            (Some(h), Some(b)) => (h, b),
            _ => anyhow::bail!("a pair with more KV layers than the first"),
        };
        anyhow::ensure!(heads.len() == rows.n_kv_head, "a pair with other heads");
        for (h, (stats, by)) in heads.iter_mut().zip(buckets.iter_mut()).enumerate() {
            stats.add(&rows.sealed[h], &rows.fresh[h])?;
            add_by_bucket(
                by,
                &by_bucket,
                &rows.sealed[h],
                &rows.fresh[h],
                rows.head_dim,
            )?;
        }
        Ok(())
    }

    /// Fit every head at `rank` with ridge `ridge`, and test it held out.
    pub fn report(&self, rank: usize, ridge: f64) -> anyhow::Result<Report> {
        let (fitting, held) = self.sides.as_ref().context("no pair was added")?;
        let mut heads = Vec::new();
        let mut buckets = Vec::new();
        let mut lora = Vec::new();
        for (l, (fit_heads, held_heads)) in fitting.whole.iter().zip(&held.whole).enumerate() {
            for (h, (f, ho)) in fit_heads.iter().zip(held_heads).enumerate() {
                let d = f.d;
                let head = fit(f, ridge).with_context(|| format!("fitting layer {l} head {h}"))?;
                let r = rank.min(d);
                buckets.extend(
                    head_buckets(
                        l,
                        h,
                        &head,
                        &fitting.buckets[l][h],
                        &held.buckets[l][h],
                        r,
                        ridge,
                    )
                    .with_context(|| format!("layer {l} head {h}'s buckets"))?,
                );
                let (a, b) = head.lora(r);
                lora.push((format!("layers.{l}.heads.{h}.lora_A"), a, (r, d)));
                lora.push((format!("layers.{l}.heads.{h}.lora_B"), b, (d, r)));
                heads.push(HeadReport {
                    kv_layer: l,
                    head: h,
                    fit_rows: f.rows,
                    held_rows: ho.rows,
                    relative_displacement: f.relative_displacement(),
                    held_relative_displacement: ho.relative_displacement(),
                    held_explained: ranks(d, rank)
                        .into_iter()
                        .map(|r| RankShare {
                            rank: r,
                            explained: explained(ho, &head.reduced(r)),
                        })
                        .collect(),
                    fitted_explained: explained(f, &head.reduced(r)),
                });
            }
        }
        let breakdown = summarise(&buckets);
        Ok(Report {
            rank,
            ridge,
            heads,
            buckets,
            breakdown,
            lora,
        })
    }
}

impl Report {
    /// One line per head: its rows, its displacement, and its held-out share
    /// by rank.
    pub fn table(&self) -> String {
        let mut out = format!(
            "layer head  fit rows  held rows  |Δ|/|v|  held explained by rank  (fitted at rank {})\n",
            self.rank
        );
        for h in &self.heads {
            let sweep: Vec<String> = h
                .held_explained
                .iter()
                .map(|s| format!("r{}:{:.3}", s.rank, s.explained))
                .collect();
            let _ = writeln!(
                out,
                "{:>5} {:>4} {:>9} {:>10} {:>8.4}  {}  ({:.3})",
                h.kv_layer,
                h.head,
                h.fit_rows,
                h.held_rows,
                h.relative_displacement,
                sweep.join(" "),
                h.fitted_explained
            );
        }
        let _ = write!(
            out,
            "\nheld out by bucket, at rank {} (shared map; with a gain per bucket; a map per bucket)\n{}",
            self.rank,
            summary_table(&self.breakdown)
        );
        out
    }

    /// What the adapter this report makes is fitted against, the model's
    /// `trunk` and the fitting substrate's knowledge-base `frame` given.
    pub fn fitted(&self, trunk: [u8; 32], frame: Option<ContentHash>) -> anyhow::Result<Fitted> {
        let (_, _, (rank, head_dim)) = self.lora.first().context("the report fits no head")?;
        Ok(Fitted {
            trunk,
            frame,
            rank: *rank,
            kv_layers: self.heads.iter().map(|h| h.kv_layer + 1).max().unwrap_or(0),
            n_kv_head: self.heads.iter().map(|h| h.head + 1).max().unwrap_or(0),
            head_dim: *head_dim,
        })
    }

    /// Write `adapter.safetensors` — the file the repository carries, as
    /// [`Self::fitted`] records it — and `report.json`, this report beside
    /// `run`, what the caller drew, into `dir`.
    pub fn save(
        &self,
        dir: &Path,
        run: &serde_json::Value,
        trunk: [u8; 32],
        frame: Option<ContentHash>,
    ) -> anyhow::Result<()> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let fitted = self.fitted(trunk, frame)?;
        write_adapter(&dir.join("adapter.safetensors"), &self.lora, &fitted)?;
        let report = dir.join("report.json");
        let body = serde_json::json!({
            "run": run,
            "trunk": hex(&trunk),
            "file": file_name(&trunk),
            "fit": self,
        });
        std::fs::write(&report, serde_json::to_string_pretty(&body)?)
            .with_context(|| format!("writing {}", report.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The ranks are the powers of two below the width, the width and the
    /// adapter's own**, each once.
    #[test]
    fn the_ranks_reported() {
        assert_eq!(ranks(8, 3), vec![1, 2, 3, 4, 8]);
        assert_eq!(ranks(8, 4), vec![1, 2, 4, 8]);
        assert_eq!(ranks(8, 64), vec![1, 2, 4, 8]);
    }

    /// **Nothing added, nothing to fit.**
    #[test]
    fn an_empty_fitting_has_no_report() {
        assert!(Fitting::new().report(4, 1e-3).is_err());
    }
}
