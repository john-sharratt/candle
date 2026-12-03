//! Real attention over the substrate's stored keys: a probe's queries against
//! every token of a pool of candidate files, normalised over the whole pool,
//! each file scored by the attention mass it receives.
//!
//! For a query `q` at one (layer, KV head), a key's logit is `q·k / √d` times
//! a temperature, and its weight is the logit's softmax over every key in the
//! pool. A file's mass is the sum of its keys' weights: `exp(lse_file −
//! lse_pool)`, where each `lse` is the log-sum-exp of the logits it covers. A
//! component every key shares adds the same `q·k̄` to every logit and cancels
//! in that ratio — which a cosine, or a best-key read, does not do.
//!
//! So a file needs only its own log-sum-exp per (query token, layer-head,
//! temperature, dim set) to be placed in any pool later: the pool's is the
//! log-sum-exp of its files'. One pass over the keys answers every pool size,
//! layer subset and temperature after the fact. A file's hardest single key
//! is kept beside it (`max`), the no-softmax reading.
//!
//! The dim sets: every dim, and the position-free ones (`nope`) — the rotary
//! slots of the kernels' dim order zeroed in the query.

use candle::{DType, Device, Tensor};

use crate::qk_score::{HEAD_DIM, N_KV_HEAD};

/// The (layer, KV head) pairs read: the two top capture layers × KV heads.
pub const LH: usize = 2 * N_KV_HEAD;
/// Temperatures, as multiples of `1 / √HEAD_DIM`.
pub const TEMPS: [f32; 5] = [1.0, 2.0, 4.0, 8.0, 16.0];
/// Dim sets: every dim, then the position-free ones.
pub const DIMS: usize = 2;
/// Rotary slots of the kernels' dim order (`qk_score`'s): model dims `0..32`
/// and `32..64` sit at slots `0..32` and `128..160`.
fn is_rope(d: usize) -> bool {
    d < 32 || (HEAD_DIM / 2..HEAD_DIM / 2 + 32).contains(&d)
}

/// A probe's queries, `[layer-head]` of `[query token][dim]`, once over every
/// dim and once with the rotary slots zeroed.
pub struct Queries {
    pub n: usize,
    full: Vec<Tensor>,
    nope: Vec<Tensor>,
}

impl Queries {
    /// From `rows`, `[query token][layer-head][dim]`.
    pub fn new(rows: &[f32], n: usize) -> candle::Result<Self> {
        if rows.len() != n * LH * HEAD_DIM {
            candle::bail!("{} query values for {n} tokens", rows.len());
        }
        let mut full = Vec::with_capacity(LH);
        let mut nope = Vec::with_capacity(LH);
        for lh in 0..LH {
            let mut f = Vec::with_capacity(n * HEAD_DIM);
            for t in 0..n {
                let at = (t * LH + lh) * HEAD_DIM;
                f.extend_from_slice(&rows[at..at + HEAD_DIM]);
            }
            let m: Vec<f32> = f
                .iter()
                .enumerate()
                .map(|(i, &x)| if is_rope(i % HEAD_DIM) { 0.0 } else { x })
                .collect();
            full.push(Tensor::from_vec(f, (n, HEAD_DIM), &Device::Cpu)?);
            nope.push(Tensor::from_vec(m, (n, HEAD_DIM), &Device::Cpu)?);
        }
        Ok(Self { n, full, nope })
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

/// A file's attention summary against one probe: for every (dim set,
/// temperature, layer-head, query token), the log-sum-exp of its keys'
/// logits; for every (dim set, layer-head, query token), its largest logit at
/// unit temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct FileAttn {
    pub n: usize,
    /// Keys the file holds.
    pub tokens: usize,
    /// `[dims][temp][lh][query token]`.
    pub lse: Vec<f32>,
    /// `[dims][lh][query token]`.
    pub max: Vec<f32>,
}

impl FileAttn {
    pub fn lse_at(&self, dims: usize, temp: usize, lh: usize, i: usize) -> f32 {
        self.lse[((dims * TEMPS.len() + temp) * LH + lh) * self.n + i]
    }

    pub fn max_at(&self, dims: usize, lh: usize, i: usize) -> f32 {
        self.max[(dims * LH + lh) * self.n + i]
    }

    /// The file's attention per key under `r`, free of its length: its
    /// log-sum-exp less `ln T`, averaged over query tokens and layer-heads —
    /// the log of the mean weight its keys draw against a common pool.
    pub fn per_key(&self, r: Reading) -> f32 {
        let mut s = 0f32;
        for &lh in r.lhs {
            for i in 0..self.n {
                s += self.lse_at(r.dims, r.temp, lh, i);
            }
        }
        s / (self.n * r.lhs.len()).max(1) as f32 - (self.tokens.max(1) as f32).ln()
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

/// `queries` against every token of a file's `sections`.
pub fn attend(queries: &Queries, sections: &[&Keys]) -> candle::Result<FileAttn> {
    let n = queries.n;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let mut lse = vec![f32::NEG_INFINITY; DIMS * TEMPS.len() * LH * n];
    let mut max = vec![f32::NEG_INFINITY; DIMS * LH * n];
    let tokens = sections.iter().map(|k| k.tokens).sum();
    for keys in sections {
        if keys.tokens == 0 {
            continue;
        }
        for dims in 0..DIMS {
            for lh in 0..LH {
                let q = if dims == 0 {
                    &queries.full[lh]
                } else {
                    &queries.nope[lh]
                };
                let logits: Vec<Vec<f32>> = q.matmul(&keys.per_lh[lh])?.to_vec2()?;
                for (i, row) in logits.iter().enumerate() {
                    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) * scale;
                    let at = (dims * LH + lh) * n + i;
                    max[at] = max[at].max(m);
                    for (ti, &temp) in TEMPS.iter().enumerate() {
                        let s = scale * temp;
                        let top = m * temp;
                        let sum: f32 = row.iter().map(|&x| (x * s - top).exp()).sum();
                        let at = ((dims * TEMPS.len() + ti) * LH + lh) * n + i;
                        lse[at] = log_add(lse[at], top + sum.ln());
                    }
                }
            }
        }
    }
    Ok(FileAttn {
        n,
        tokens,
        lse,
        max,
    })
}

/// Keys a chunk holds, for the chunk prefilter.
pub const CHUNK: usize = 32;

/// A file's 32-token chunks as a prefilter reads them, every dim, averaged
/// over the layer-heads, per query token: `[chunk][query token]`.
///
/// - `centroid`: the query's logit against the chunk's mean key — the mean of
///   its keys' logits, so one dot product per chunk where the full read takes
///   32.
/// - `sign`: the chunk's best key by `sign(q)·sign(k)` — a popcount, no
///   multiply.
/// - `best`: the chunk's best key by its true logit, scaled `1/√d` — what an
///   exact read of the chunk finds.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkScores {
    pub n: usize,
    pub chunks: usize,
    pub centroid: Vec<f32>,
    pub sign: Vec<f32>,
    pub best: Vec<f32>,
}

/// `queries` against a file's `sections`, chunk by chunk.
pub fn chunk_scores(queries: &Queries, sections: &[&Keys]) -> candle::Result<ChunkScores> {
    let n = queries.n;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let (mut centroid, mut sign, mut best) = (Vec::new(), Vec::new(), Vec::new());
    let mut chunks = 0usize;
    for keys in sections {
        let t = keys.tokens;
        if t == 0 {
            continue;
        }
        let c = t.div_ceil(CHUNK);
        let at = chunks * n;
        chunks += c;
        centroid.resize(chunks * n, 0f32);
        sign.resize(chunks * n, 0f32);
        best.resize(chunks * n, 0f32);
        for lh in 0..LH {
            let q = &queries.full[lh];
            let logits: Vec<Vec<f32>> = q.matmul(&keys.per_lh[lh])?.to_vec2()?;
            let k_sign = keys.per_lh[lh]
                .ge(0f32)?
                .to_dtype(DType::F32)?
                .affine(2.0, -1.0)?;
            let q_sign = q.ge(0f32)?.to_dtype(DType::F32)?.affine(2.0, -1.0)?;
            let agree: Vec<Vec<f32>> = q_sign.matmul(&k_sign)?.to_vec2()?;
            for i in 0..n {
                for ci in 0..c {
                    let r = ci * CHUNK..((ci + 1) * CHUNK).min(t);
                    let len = r.len() as f32;
                    let row = &logits[i][r.clone()];
                    let mean = row.iter().sum::<f32>() / len;
                    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let s = agree[i][r]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let o = at + ci * n + i;
                    centroid[o] += mean * scale / LH as f32;
                    best[o] += top * scale / LH as f32;
                    sign[o] += s / LH as f32;
                }
            }
        }
    }
    Ok(ChunkScores {
        n,
        chunks,
        centroid,
        sign,
        best,
    })
}

/// How the prefilter ranks chunks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Prefilter {
    Centroid,
    Sign,
}

/// Each of `pool`'s files' value per query token when each query token reads
/// only the `keep` chunks of the whole pool its prefilter ranks highest: the
/// best of those chunks' best keys that the file holds, or `None` when none
/// of them is its. `[file][query token]`.
pub fn prefiltered(pool: &[&ChunkScores], by: Prefilter, keep: usize) -> Vec<Vec<Option<f32>>> {
    let Some(n) = pool.first().map(|f| f.n) else {
        return Vec::new();
    };
    // One column a query token, `[query token][file]`, then laid file-major.
    let columns: Vec<Vec<Option<f32>>> = (0..n)
        .map(|i| {
            let mut column: Vec<Option<f32>> = vec![None; pool.len()];
            let mut ranked: Vec<(f32, usize, usize)> = pool
                .iter()
                .enumerate()
                .flat_map(|(fi, f)| {
                    (0..f.chunks).map(move |c| {
                        let s = match by {
                            Prefilter::Centroid => f.centroid[c * n + i],
                            Prefilter::Sign => f.sign[c * n + i],
                        };
                        (s, fi, c)
                    })
                })
                .collect();
            let keep = keep.min(ranked.len());
            if keep < ranked.len() {
                ranked.select_nth_unstable_by(keep, |a, b| b.0.total_cmp(&a.0));
            }
            for &(_, fi, c) in &ranked[..keep] {
                let v = pool[fi].best[c * n + i];
                let o = &mut column[fi];
                *o = Some(o.map_or(v, |x: f32| x.max(v)));
            }
            column
        })
        .collect();
    (0..pool.len())
        .map(|fi| columns.iter().map(|c| c[fi]).collect())
        .collect()
}

/// What a file's mass is read over: its dim set, temperature and the
/// layer-heads averaged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reading {
    pub dims: usize,
    pub temp: usize,
    pub lhs: &'static [usize],
}

/// What a file is read by, per query token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// The attention mass it draws in the pool, `exp(lse_file − lse_pool)`.
    Mass,
    /// Its mass per key, `lse_file − ln T`: free of its length.
    PerKey,
}

/// How a file's per-query-token values become one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Agg {
    /// Their mean: every query token counts.
    Mean,
    /// The mean of the largest `k`: the query tokens that find the file.
    Top(usize),
}

/// Each of `pool`'s files' value per query token under `kind` and `r`,
/// averaged over `r`'s layer-heads: `[file][query token]`.
pub fn token_values(pool: &[&FileAttn], kind: Kind, r: Reading) -> Vec<Vec<f32>> {
    let Some(n) = pool.first().map(|f| f.n) else {
        return Vec::new();
    };
    let mut out = vec![vec![0f32; n]; pool.len()];
    for &lh in r.lhs {
        for i in 0..n {
            let total = match kind {
                Kind::Mass => pool
                    .iter()
                    .map(|f| f.lse_at(r.dims, r.temp, lh, i))
                    .fold(f32::NEG_INFINITY, log_add),
                Kind::PerKey => 0.0,
            };
            for (o, f) in out.iter_mut().zip(pool) {
                let lse = f.lse_at(r.dims, r.temp, lh, i);
                o[i] += match kind {
                    Kind::Mass => (lse - total).exp(),
                    Kind::PerKey => lse - (f.tokens.max(1) as f32).ln(),
                };
            }
        }
    }
    let k = r.lhs.len().max(1) as f32;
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

/// Each of `pool`'s files' attention mass under `r`, averaged over query
/// tokens and layer-heads.
pub fn masses(pool: &[&FileAttn], r: Reading) -> Vec<f32> {
    token_values(pool, Kind::Mass, r)
        .iter()
        .map(|v| aggregate(v, Agg::Mean))
        .collect()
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

    /// **A chunk's centroid logit is its keys' mean logit, its best its
    /// hardest key's; the prefilter reads only the chunks it keeps.** One key
    /// of 16 along the query's dim at token 3 of 40 on layer-head 0: chunk 0
    /// reads a centroid of (16 / 32) / 16 / 4 and a best of 16 / 16 / 4; chunk
    /// 1 reads nothing. Kept to one chunk over this file and an empty one, the
    /// file holding it reads its best and the other nothing.
    #[test]
    fn a_chunks_centroid_is_its_mean_logit() {
        let a = keys(&[(3, 40, 16.0)], 40);
        let empty = keys(&[], 40);
        let s = chunk_scores(&query(40), &[&a]).unwrap();
        assert_eq!(s.chunks, 2);
        assert_eq!(s.centroid, vec![0.0078125, 0.0]);
        assert_eq!(s.best, vec![0.25, 0.0]);
        let e = chunk_scores(&query(40), &[&empty]).unwrap();
        assert_eq!(
            prefiltered(&[&s, &e], Prefilter::Centroid, 1),
            vec![vec![Some(0.25)], vec![None]]
        );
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
    /// the file's lse is ln(e + 1); its max is 1. On a rotary dim, the
    /// position-free reading sees two zero logits: ln 2.
    #[test]
    fn a_files_lse_is_over_its_keys() {
        let k = keys(&[(0, 40, 16.0)], 2);
        let f = attend(&query(40), &[&k]).unwrap();
        assert_eq!(f.lse_at(0, 0, 0, 0), 1.0 + (1.0 + (-1f32).exp()).ln());
        assert_eq!(f.max_at(0, 0, 0), 1.0);
        let k = keys(&[(0, 5, 16.0)], 2);
        let f = attend(&query(5), &[&k]).unwrap();
        assert_eq!(f.lse_at(1, 0, 0, 0), 2f32.ln());
        // Two zero logits per key: ln 2 − ln 2 = 0.
        let r = Reading {
            dims: 1,
            temp: 0,
            lhs: &[0],
        };
        assert_eq!(f.tokens, 2);
        assert_eq!(f.per_key(r), 0.0);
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
            let m = masses(
                &[&fa, &fb],
                Reading {
                    dims: 0,
                    temp: 0,
                    lhs: &[0],
                },
            );
            let e = 1f32.exp();
            assert!((m[0] - e / (e + 1.0)).abs() < 1e-6, "{m:?} at c={c}");
            assert!((m[0] + m[1] - 1.0).abs() < 1e-6);
        }
    }
}
