//! A calibration pass's class core (`docs/kv_reading_adapter.md` §8.1): every
//! KV head's per-class statistics over the fitting pairs and, apart, over the
//! held-out ones, summed pair by pair; then each head solved and the adapter's
//! share, every head weighed by its held-out energy.
//!
//! Sized by the first pair added. A pair's rows are read a KV layer at a time
//! ([`ReadingPair::layer`]), so a pass holds one layer's rows at once beside its
//! sums.

use super::super::pair::ReadingPair;
use super::super::rows::LayerRows;
use super::class::{class_of, CLASSES};
use super::solve::{solve_head, weighed_share, HeadCore};
use super::stats::ClassStats;
use crate::KvSide;

/// Per KV layer, per KV head.
type Grid = Vec<Vec<ClassStats>>;

/// The class of each of `pair`'s corrected rows, in row order.
pub fn pair_classes(pair: &ReadingPair<'_>) -> Vec<usize> {
    pair.matched.places.iter().map(class_of).collect()
}

/// The statistics of a pass's pairs.
#[derive(Debug, Default)]
pub struct CorePass {
    /// `(fitting, held out)`.
    sides: Option<(Grid, Grid)>,
    /// Pairs added: fitting, held out.
    pairs: (u64, u64),
}

/// A pass solved: each KV layer's heads, from the first, and the share of
/// the held-out displacement they explain together.
#[derive(Debug, Clone)]
pub struct SolvedPass {
    pub cores: Vec<Vec<HeadCore>>,
    pub share: f64,
    pub pairs: u64,
}

impl CorePass {
    pub fn new() -> Self {
        Self::default()
    }

    /// Pairs added so far: fitting, held out.
    pub fn pairs(&self) -> (u64, u64) {
        self.pairs
    }

    /// Add `pair`'s corrected rows at every KV layer it holds, to the
    /// held-out statistics when `held_out`.
    pub fn add(&mut self, pair: &ReadingPair<'_>, held_out: bool) -> anyhow::Result<()> {
        let classes = pair_classes(pair);
        for layer in 0..pair.matched.layers {
            let rows = pair.layer(layer, KvSide::V)?;
            self.add_layer(pair.matched.layers, layer, &rows, &classes, held_out)?;
        }
        self.count_pair(held_out);
        Ok(())
    }

    /// Count a pair whose every layer was added ([`Self::add_layer`]).
    pub fn count_pair(&mut self, held_out: bool) {
        if held_out {
            self.pairs.1 += 1;
        } else {
            self.pairs.0 += 1;
        }
    }

    /// Add KV layer `layer`'s rows (of `layers`), each of class `classes[i]`.
    pub fn add_layer(
        &mut self,
        layers: usize,
        layer: usize,
        rows: &LayerRows,
        classes: &[usize],
        held_out: bool,
    ) -> anyhow::Result<()> {
        let grid = || -> Grid {
            (0..layers)
                .map(|_| {
                    (0..rows.n_kv_head)
                        .map(|_| ClassStats::new(rows.head_dim, CLASSES))
                        .collect()
                })
                .collect()
        };
        let (fitting, held) = self.sides.get_or_insert_with(|| (grid(), grid()));
        let side = if held_out { held } else { fitting };
        let Some(heads) = side.get_mut(layer) else {
            anyhow::bail!("a pair with more KV layers than the first");
        };
        anyhow::ensure!(heads.len() == rows.n_kv_head, "a pair with other heads");
        for (h, stats) in heads.iter_mut().enumerate() {
            stats.add(&rows.sealed[h], &rows.fresh[h], classes)?;
        }
        Ok(())
    }

    /// Every head solved at core rank `rank`, and the share they explain.
    pub fn solve(&self, rank: usize) -> anyhow::Result<SolvedPass> {
        let Some((fitting, held)) = &self.sides else {
            anyhow::bail!("a pass with no pair");
        };
        let cores = fitting
            .iter()
            .zip(held)
            .map(|(f, h)| {
                f.iter()
                    .zip(h)
                    .map(|(f, h)| solve_head(f, h, rank))
                    .collect::<anyhow::Result<Vec<_>>>()
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let share = weighed_share(&cores.iter().flatten().collect::<Vec<_>>());
        Ok(SolvedPass {
            cores,
            share,
            pairs: self.pairs.0 + self.pairs.1,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two heads of d = 2, two rows of classes 0 and 5, the second head's
    /// displacement twice the first's.
    fn rows(gain: f32) -> LayerRows {
        let sealed = vec![1.0, 2.0, -1.0, 0.5];
        let fresh: Vec<f32> = sealed.iter().map(|v| v * (1.0 + gain)).collect();
        LayerRows {
            n_kv_head: 2,
            head_dim: 2,
            rows: 2,
            sealed: vec![sealed.clone(), sealed.clone()],
            fresh: vec![
                fresh.clone(),
                sealed.iter().map(|v| v * (1.0 + 2.0 * gain)).collect(),
            ],
        }
    }

    /// **Each head's rows land in their classes, each side apart**, and a
    /// pair with another shape is refused.
    #[test]
    fn each_heads_rows_land_in_their_classes() {
        let mut pass = CorePass::new();
        pass.add_layer(1, 0, &rows(0.5), &[0, 5], false).unwrap();
        pass.add_layer(1, 0, &rows(0.5), &[5, 5], true).unwrap();
        let (fitting, held) = pass.sides.as_ref().unwrap();
        assert_eq!(fitting[0][0].n[0], 1);
        assert_eq!(fitting[0][0].n[5], 1);
        assert_eq!(held[0][1].n[5], 2);
        // Head 1's displacement of the first row: x·(2·0.5) = (1, 2).
        assert_eq!(&fitting[0][1].t[0..2], &[1.0, 2.0]);
        assert!(pass.add_layer(1, 1, &rows(0.5), &[0, 5], false).is_err());
        let mut narrow = rows(0.5);
        narrow.n_kv_head = 1;
        narrow.sealed.pop();
        narrow.fresh.pop();
        assert!(pass.add_layer(1, 0, &narrow, &[0, 5], false).is_err());
    }

    /// **No pair is no adapter.**
    #[test]
    fn no_pair_is_no_adapter() {
        assert!(CorePass::new().solve(1).is_err());
    }
}
