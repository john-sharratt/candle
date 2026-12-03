//! Real attention over the substrate's stored keys: a probe's queries against
//! every token of a pool of candidate files, normalised over the whole pool,
//! each file scored by the attention mass it receives
//! (`docs/results/provenance_attention_2026-12-02.md`).
//!
//! For a query `q` at one (signed layer, KV head), a key's logit is `q·k / √d`
//! times a temperature, and its weight is the logit's softmax over every key
//! in the pool. A file's mass is the sum of its keys' weights: `exp(lse_file −
//! lse_pool)`, where each `lse` is the log-sum-exp of the logits it covers. A
//! component every key shares adds the same `q·k̄` to every logit and cancels
//! in that ratio — which a cosine, or a best-key read, does not do.
//!
//! So a file needs only its own log-sum-exp per (query token, layer-head,
//! temperature) to be placed in any pool later: the pool's is the
//! log-sum-exp of its files'. A file's hardest single key is kept beside it
//! (`max`), the no-softmax reading. The R16 blocks hold Q and K un-rotated,
//! so every reading is position-free as it stands.

use candle::{Device, Tensor};
use candle_conversation::provenance::SIG_LAYERS;

use crate::exp_sum::{exp_sum, row_max};

/// Dims a head, as the signed layers have them.
pub const HEAD_DIM: usize = 256;
/// KV heads a layer.
pub const N_KV_HEAD: usize = 2;
/// The (signed layer, KV head) pairs read.
pub const LH: usize = SIG_LAYERS * N_KV_HEAD;
/// Temperatures, as multiples of `1 / √HEAD_DIM`.
pub const TEMPS: [f32; 5] = [1.0, 2.0, 4.0, 8.0, 16.0];

/// A probe's queries, `[layer-head]` of `[query token][dim]`.
pub struct Queries {
    pub n: usize,
    per_lh: Vec<Tensor>,
}

impl Queries {
    /// From `rows`, `[query token][layer-head][dim]`.
    pub fn new(rows: &[f32], n: usize) -> candle::Result<Self> {
        if rows.len() != n * LH * HEAD_DIM {
            candle::bail!("{} query values for {n} tokens", rows.len());
        }
        let per_lh = (0..LH)
            .map(|lh| {
                let mut f = Vec::with_capacity(n * HEAD_DIM);
                for t in 0..n {
                    let at = (t * LH + lh) * HEAD_DIM;
                    f.extend_from_slice(&rows[at..at + HEAD_DIM]);
                }
                Tensor::from_vec(f, (n, HEAD_DIM), &Device::Cpu)
            })
            .collect::<candle::Result<_>>()?;
        Ok(Self { n, per_lh })
    }
}

/// One section's keys, `[layer-head]` of `[dim][token]`.
pub struct Keys {
    pub tokens: usize,
    per_lh: Vec<Tensor>,
}

impl Keys {
    /// From `k` laid `[layer-head][token][dim]` (as `key_reads` reads it).
    pub fn new(k: &[f32], tokens: usize) -> candle::Result<Self> {
        if k.len() != LH * tokens * HEAD_DIM {
            candle::bail!("{} key values for {tokens} tokens", k.len());
        }
        let per_lh = (0..LH)
            .map(|lh| {
                let s = &k[lh * tokens * HEAD_DIM..(lh + 1) * tokens * HEAD_DIM];
                Tensor::from_slice(s, (tokens, HEAD_DIM), &Device::Cpu)?.t()
            })
            .collect::<candle::Result<_>>()?;
        Ok(Self { tokens, per_lh })
    }
}

/// A file's attention summary against one probe: for every (temperature,
/// layer-head, query token), the log-sum-exp of its keys' logits; for every
/// (layer-head, query token), its largest logit at unit temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct FileAttn {
    pub n: usize,
    /// Keys the file holds.
    pub tokens: usize,
    /// `[temp][lh][query token]`.
    pub lse: Vec<f32>,
    /// `[lh][query token]`.
    pub max: Vec<f32>,
}

impl FileAttn {
    pub fn lse_at(&self, temp: usize, lh: usize, i: usize) -> f32 {
        self.lse[(temp * LH + lh) * self.n + i]
    }

    pub fn max_at(&self, lh: usize, i: usize) -> f32 {
        self.max[lh * self.n + i]
    }
}

/// `log(exp(a) + exp(b))`, exact at either end of the range.
pub fn log_add(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

impl FileAttn {
    /// Nothing attended, for `n` query tokens.
    pub fn empty(n: usize) -> Self {
        Self {
            n,
            tokens: 0,
            lse: vec![f32::NEG_INFINITY; TEMPS.len() * LH * n],
            max: vec![f32::NEG_INFINITY; LH * n],
        }
    }

    /// `other`'s keys folded in: the summary of both runs of keys together.
    pub fn merge(&mut self, other: &FileAttn) {
        self.tokens += other.tokens;
        for (a, &b) in self.lse.iter_mut().zip(&other.lse) {
            *a = log_add(*a, b);
        }
        for (a, &b) in self.max.iter_mut().zip(&other.max) {
            *a = a.max(b);
        }
    }
}

/// A file's [`FileAttn`] built up a run of keys at a time, from each query
/// token's raw logits `q · k` against them, at the temperatures it is asked
/// for — the others left empty.
///
/// An online softmax: each (layer-head, query token) keeps its largest
/// scaled logit so far, and each temperature its sum of `exp` taken against
/// that largest, rescaled when a run raises it. A run of any length costs its
/// exponentials and no logarithm; the log-sum-exp is taken once, at
/// [`AttnAcc::finish`].
pub struct AttnAcc {
    n: usize,
    tokens: usize,
    temps: Vec<usize>,
    /// `[lh][query token]`: the largest logit so far, at unit temperature.
    max: Vec<f32>,
    /// `[temp][lh][query token]`: `Σ exp(x · T − max · T)` so far.
    sums: Vec<f32>,
}

impl AttnAcc {
    /// Nothing attended yet, for `n` query tokens, at every temperature.
    pub fn new(n: usize) -> Self {
        Self::at(n, (0..TEMPS.len()).collect())
    }

    /// Nothing attended yet, for `n` query tokens, at the temperatures
    /// `temps` (indices into [`TEMPS`]).
    pub fn at(n: usize, temps: Vec<usize>) -> Self {
        Self {
            n,
            tokens: 0,
            temps,
            max: vec![f32::NEG_INFINITY; LH * n],
            sums: vec![0.0; TEMPS.len() * LH * n],
        }
    }

    /// `tokens` more keys attended.
    pub fn keys(&mut self, tokens: usize) {
        self.tokens += tokens;
    }

    /// Query token `i`'s raw logits at layer-head `lh` against a run of keys,
    /// folded in at every temperature asked for.
    pub fn add(&mut self, lh: usize, i: usize, row: &[f32]) {
        if row.is_empty() {
            return;
        }
        let n = self.n;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let at = lh * n + i;
        let old = self.max[at];
        let new = old.max(row_max(row) * scale);
        self.max[at] = new;
        for &ti in &self.temps {
            let temp = TEMPS[ti];
            let s_at = (ti * LH + lh) * n + i;
            let carried = if old == new {
                self.sums[s_at]
            } else if old == f32::NEG_INFINITY {
                0.0
            } else {
                self.sums[s_at] * ((old - new) * temp).exp()
            };
            self.sums[s_at] = carried + exp_sum(row, scale * temp, new * temp);
        }
    }

    pub fn finish(self) -> FileAttn {
        let mut attn = FileAttn::empty(self.n);
        attn.tokens = self.tokens;
        for &ti in &self.temps {
            let temp = TEMPS[ti];
            for at in 0..LH * self.n {
                let s_at = ti * LH * self.n + at;
                if self.max[at] != f32::NEG_INFINITY {
                    attn.lse[s_at] = self.max[at] * temp + self.sums[s_at].ln();
                }
            }
        }
        attn.max = self.max;
        attn
    }
}

/// `queries` against every token of a file's `sections`.
pub fn attend(queries: &Queries, sections: &[&Keys]) -> candle::Result<FileAttn> {
    let mut acc = AttnAcc::new(queries.n);
    for keys in sections {
        acc.keys(keys.tokens);
        if keys.tokens == 0 {
            continue;
        }
        for lh in 0..LH {
            let logits: Vec<Vec<f32>> = queries.per_lh[lh].matmul(&keys.per_lh[lh])?.to_vec2()?;
            for (i, row) in logits.iter().enumerate() {
                acc.add(lh, i, row);
            }
        }
    }
    Ok(acc.finish())
}

/// What a file is read by, per query token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// The attention mass it draws in the pool, `exp(lse_file − lse_pool)`.
    Mass,
    /// Its mass per key, `lse_file − ln T`: free of its length.
    PerKey,
    /// Its hardest key's logit, no softmax.
    Max,
}

/// How a file's per-query-token values become one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Agg {
    /// Their mean: every query token counts.
    Mean,
    /// The mean of the largest `k`: the query tokens that find the file.
    Top(usize),
}

/// Each of `pool`'s files' value per query token under `kind` at temperature
/// `temp`, averaged over `lhs`: `[file][query token]`.
pub fn token_values(pool: &[&FileAttn], kind: Kind, temp: usize, lhs: &[usize]) -> Vec<Vec<f32>> {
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

/// `values` (`[file][query token]`) standardised per query token across the
/// files: each token's values less their mean, over their standard
/// deviation. A query token that meets every file alike — chat framing, a
/// function word — then counts for nothing, and one that singles a file out
/// counts by how far. A token whose values do not vary reads 0 everywhere.
pub fn standardise_tokens(values: &mut [Vec<f32>]) {
    let Some(n) = values.first().map(Vec::len) else {
        return;
    };
    let files = values.len() as f32;
    for i in 0..n {
        let mean = values.iter().map(|v| v[i]).sum::<f32>() / files;
        let var = values.iter().map(|v| (v[i] - mean).powi(2)).sum::<f32>() / files;
        let sd = var.sqrt();
        for v in values.iter_mut() {
            v[i] = if sd > 0.0 { (v[i] - mean) / sd } else { 0.0 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One layer-head's keys, the others zero: `[lh][token][dim]`.
    fn keys(tokens: &[(usize, usize, f32)], n_tokens: usize) -> Keys {
        let mut k = vec![0f32; LH * n_tokens * HEAD_DIM];
        for &(t, d, x) in tokens {
            k[t * HEAD_DIM + d] = x;
        }
        Keys::new(&k, n_tokens).unwrap()
    }

    /// One query token, `+1` on dim `d` of every layer-head.
    fn query(d: usize) -> Queries {
        let mut q = vec![0f32; LH * HEAD_DIM];
        for lh in 0..LH {
            q[lh * HEAD_DIM + d] = 1.0;
        }
        Queries::new(&q, 1).unwrap()
    }

    /// **Standardising a query token removes what it gives every file
    /// alike.** Token 0 reads 1, 3 over two files (mean 2, sd 1): −1, 1.
    /// Token 1 reads 5 for both: 0.
    #[test]
    fn standardising_removes_what_a_token_gives_every_file() {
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

    /// **`log_add` is exact where one side is empty**, and symmetric.
    #[test]
    fn log_add_is_exact_where_one_side_is_empty() {
        assert_eq!(log_add(f32::NEG_INFINITY, 1.5), 1.5);
        assert_eq!(log_add(2.0, f32::NEG_INFINITY), 2.0);
        assert_eq!(log_add(0.0, 0.0), 2f32.ln());
    }

    /// **A file's log-sum-exp is over its keys, its max its hardest one.**
    /// Two keys on layer-head 0, logits 16/16 = 1 and 0: at unit temperature
    /// the file's lse is 1 + ln(1 + e⁻¹); its max is 1; per key, less ln 2.
    #[test]
    fn a_files_lse_is_over_its_keys() {
        let k = keys(&[(0, 40, 16.0)], 2);
        let f = attend(&query(40), &[&k]).unwrap();
        let lse = 1.0 + (1.0 + (-1f32).exp()).ln();
        assert_eq!(f.lse_at(0, 0, 0), lse);
        assert_eq!(f.max_at(0, 0), 1.0);
        assert_eq!(f.tokens, 2);
        assert_eq!(
            token_values(&[&f], Kind::PerKey, 0, &[0]),
            vec![vec![lse - 2f32.ln()]]
        );
        assert_eq!(token_values(&[&f], Kind::Max, 0, &[0]), vec![vec![1.0]]);
    }

    /// **A file attended a run of keys at a time is the file attended at
    /// once**: logits 16, 0, 32 in one run against 16 then 0, 32 in two.
    #[test]
    fn runs_of_keys_fold_into_one_summary() {
        let mut once = AttnAcc::new(1);
        once.keys(3);
        once.add(0, 0, &[16.0, 0.0, 32.0]);
        let mut runs = AttnAcc::new(1);
        runs.keys(1);
        runs.add(0, 0, &[16.0]);
        runs.keys(2);
        runs.add(0, 0, &[0.0, 32.0]);
        let (a, b) = (once.finish(), runs.finish());
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(a.max, b.max);
        for (x, y) in a.lse.iter().zip(&b.lse) {
            assert!(
                (x - y).abs() <= 1e-5 * x.abs().max(1.0) || (x.is_infinite() && y.is_infinite()),
                "{x} against {y}"
            );
        }
    }

    /// **Two runs' summaries merged are the runs attended together**, and an
    /// accumulator asked for one temperature leaves the others empty.
    #[test]
    fn merged_summaries_are_the_runs_together() {
        let mut both = AttnAcc::new(1);
        both.keys(3);
        both.add(0, 0, &[16.0, 0.0, 32.0]);
        let mut a = AttnAcc::new(1);
        a.keys(1);
        a.add(0, 0, &[16.0]);
        let mut b = AttnAcc::new(1);
        b.keys(2);
        b.add(0, 0, &[0.0, 32.0]);
        let mut merged = a.finish();
        merged.merge(&b.finish());
        let both = both.finish();
        assert_eq!(merged.tokens, 3);
        assert_eq!(merged.max, both.max);
        for (x, y) in merged.lse.iter().zip(&both.lse) {
            assert!(
                (x - y).abs() <= 1e-5 * x.abs().max(1.0) || (x.is_infinite() && y.is_infinite()),
                "{x} against {y}"
            );
        }
        let mut one = AttnAcc::at(1, vec![4]);
        one.add(0, 0, &[16.0]);
        let one = one.finish();
        assert!(one.lse_at(4, 0, 0).is_finite());
        assert!(
            one.lse_at(0, 0, 0).is_infinite(),
            "temperature 0 not asked for"
        );
    }

    /// **Mass is normalised over the pool and cancels a shared offset.** Two
    /// files of one key each, logits 1 + c and c: whatever c, their masses
    /// are e/(e+1) and 1/(e+1), summing to 1.
    #[test]
    fn mass_is_normalised_over_the_pool() {
        for c in [0.0f32, 3.0] {
            // Dim 40 carries the difference, dim 41 the shared offset.
            let a = keys(&[(0, 40, 16.0), (0, 41, 16.0 * c)], 1);
            let b = keys(&[(0, 41, 16.0 * c)], 1);
            let mut q = vec![0f32; LH * HEAD_DIM];
            q[40] = 1.0;
            q[41] = 1.0;
            let q = Queries::new(&q, 1).unwrap();
            let fa = attend(&q, &[&a]).unwrap();
            let fb = attend(&q, &[&b]).unwrap();
            let m: Vec<f32> = token_values(&[&fa, &fb], Kind::Mass, 0, &[0])
                .iter()
                .map(|v| aggregate(v, Agg::Mean))
                .collect();
            let e = 1f32.exp();
            assert!((m[0] - e / (e + 1.0)).abs() < 1e-6, "{m:?} at c={c}");
            assert!((m[0] + m[1] - 1.0).abs() < 1e-6);
        }
    }
}
