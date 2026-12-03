//! How a pool of runs is read from their attention summaries
//! (`docs/provenance_selection_v2.md` §6.4, §6.6): each run's value per query
//! token under a [`Kind`] at a temperature over a set of layer-heads, made one
//! per run by an [`Agg`], raw or standardised per query token across the pool.

use super::attn::{log_add, Attn};

/// What a run is read by, per query token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// The attention mass it draws in the pool, `exp(lse_run − lse_pool)`.
    Mass,
    /// Its mass per key, `lse_run − ln T`: free of its length.
    PerKey,
    /// Its hardest key's logit, no softmax.
    Max,
}

/// How a run's per-query-token values become one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Agg {
    /// Their mean: every query token counts.
    Mean,
    /// The mean of the largest `k`: the query tokens that find the run.
    Top(usize),
}

/// Each of `pool`'s runs' value per query token under `kind` at temperature
/// `temp`, averaged over `lhs`: `[run][query token]`.
pub fn token_values(pool: &[&Attn], kind: Kind, temp: usize, lhs: &[usize]) -> Vec<Vec<f32>> {
    let Some(n) = pool.first().map(|f| f.n) else {
        return Vec::new();
    };
    let mut out = vec![vec![0f32; n]; pool.len()];
    for &lh in lhs {
        for i in 0..n {
            let total = match kind {
                Kind::Mass => pool
                    .iter()
                    .map(|f| f.lse_at(temp, lh, i))
                    .fold(f32::NEG_INFINITY, log_add),
                Kind::PerKey | Kind::Max => 0.0,
            };
            for (o, f) in out.iter_mut().zip(pool) {
                o[i] += match kind {
                    Kind::Mass => (f.lse_at(temp, lh, i) - total).exp(),
                    Kind::PerKey => f.lse_at(temp, lh, i) - (f.tokens.max(1) as f32).ln(),
                    Kind::Max => f.max_at(lh, i),
                };
            }
        }
    }
    let k = lhs.len().max(1) as f32;
    out.iter_mut().flatten().for_each(|o| *o /= k);
    out
}

/// `values` made one under `agg`.
pub fn aggregate(values: &[f32], agg: Agg) -> f32 {
    match agg {
        Agg::Mean => values.iter().sum::<f32>() / values.len().max(1) as f32,
        Agg::Top(k) => {
            let mut v = values.to_vec();
            v.sort_by(|a, b| b.total_cmp(a));
            let k = k.min(v.len());
            v[..k].iter().sum::<f32>() / k.max(1) as f32
        }
    }
}

/// `values` (`[run][query token]`) standardised per query token across the
/// runs: each token's values less their mean, over their standard deviation.
/// A query token that meets every run alike — chat framing, a function word —
/// then counts for nothing, and one that singles a run out counts by how far.
/// A token whose values do not vary reads 0 everywhere.
pub fn standardise_tokens(values: &mut [Vec<f32>]) {
    let Some(n) = values.first().map(Vec::len) else {
        return;
    };
    let runs = values.len() as f32;
    for i in 0..n {
        let mean = values.iter().map(|v| v[i]).sum::<f32>() / runs;
        let var = values.iter().map(|v| (v[i] - mean).powi(2)).sum::<f32>() / runs;
        let sd = var.sqrt();
        for v in values.iter_mut() {
            v[i] = if sd > 0.0 { (v[i] - mean) / sd } else { 0.0 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run of one query token at one layer-head: its lse at every
    /// temperature, its max and its keys.
    fn run(lse: f32, max: f32, tokens: usize) -> Attn {
        let mut a = Attn::empty(1, 1);
        a.lse.fill(lse);
        a.max[0] = max;
        a.tokens = tokens;
        a
    }

    /// **Standardising a query token removes what it gives every run alike.**
    /// Token 0 reads 1, 3 over two runs (mean 2, sd 1): −1, 1. Token 1 reads 5
    /// for both: 0.
    #[test]
    fn standardising_removes_what_a_token_gives_every_run() {
        let mut v = vec![vec![1.0, 5.0], vec![3.0, 5.0]];
        standardise_tokens(&mut v);
        assert_eq!(v, vec![vec![-1.0, 0.0], vec![1.0, 0.0]]);
    }

    /// **A top-k aggregate is the mean of the k largest**; a mean, of all.
    #[test]
    fn a_top_k_aggregate_is_the_mean_of_the_largest() {
        let v = [0.5, 4.0, 1.0, 2.0];
        assert_eq!(aggregate(&v, Agg::Top(2)), 3.0);
        assert_eq!(aggregate(&v, Agg::Top(1)), 4.0);
        assert_eq!(aggregate(&v, Agg::Mean), 1.875);
        assert_eq!(aggregate(&[], Agg::Top(3)), 0.0);
    }

    /// **Per key is the lse less the log of the run's length; max is the
    /// hardest key; mass is normalised over the pool.** Runs of lse 1 (2 keys)
    /// and 0 (1 key): per key 1 − ln 2 and 0; masses e/(e+1) and 1/(e+1).
    #[test]
    fn each_kind_reads_the_summary_as_it_says() {
        let (a, b) = (run(1.0, 0.5, 2), run(0.0, 0.25, 1));
        assert_eq!(
            token_values(&[&a, &b], Kind::PerKey, 0, &[0]),
            vec![vec![1.0 - 2f32.ln()], vec![0.0]]
        );
        assert_eq!(
            token_values(&[&a, &b], Kind::Max, 0, &[0]),
            vec![vec![0.5], vec![0.25]]
        );
        let m = token_values(&[&a, &b], Kind::Mass, 0, &[0]);
        let e = 1f32.exp();
        assert!((m[0][0] - e / (e + 1.0)).abs() < 1e-6);
        assert!((m[0][0] + m[1][0] - 1.0).abs() < 1e-6);
    }
}
