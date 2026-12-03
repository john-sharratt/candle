//! Real attention over the substrate's stored keys, decoded to floats: a
//! probe's queries against every token of a pool of candidate files, each file
//! summarised as `candle_conversation::provenance::three_phase::attn` summarises
//! a run of keys (`docs/results/provenance_attention_2026-12-02.md`). The R16
//! blocks hold Q and K un-rotated, so every reading is position-free as it
//! stands.

use candle::{Device, Tensor};
use candle_conversation::provenance::three_phase::attn::{Attn, AttnAcc, TEMPS};
use candle_conversation::provenance::SIG_LAYERS;

/// Dims a head, as the signed layers have them.
pub const HEAD_DIM: usize = 256;
/// KV heads a layer.
pub const N_KV_HEAD: usize = 2;
/// The (signed layer, KV head) pairs read.
pub const LH: usize = SIG_LAYERS * N_KV_HEAD;

/// Every temperature, as indices into [`TEMPS`].
pub fn all_temps() -> Vec<usize> {
    (0..TEMPS.len()).collect()
}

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

/// `queries` against every token of a file's `sections`.
pub fn attend(queries: &Queries, sections: &[&Keys]) -> candle::Result<Attn> {
    let mut acc = AttnAcc::new(queries.n, LH, HEAD_DIM, all_temps());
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

#[cfg(test)]
mod tests {
    use super::*;
    use candle_conversation::provenance::three_phase::readings::{
        aggregate, token_values, Agg, Kind,
    };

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

    /// **A file's log-sum-exp is over its keys, its max its hardest one.**
    /// Two keys on layer-head 0, logits 16/16 = 1 and 0: at unit temperature
    /// the file's lse is 1 + ln(1 + e⁻¹); its max is 1; per key, less ln 2.
    #[test]
    fn a_files_lse_is_over_its_keys() {
        let k = keys(&[(0, 40, 16.0)], 2);
        let f = attend(&query(40), &[&k]).unwrap();
        let lse = 1.0 + (1.0 + (-1f32).exp()).ln();
        assert!((f.lse_at(0, 0, 0) - lse).abs() < 1e-6);
        assert_eq!(f.max_at(0, 0), 1.0);
        assert_eq!(f.tokens, 2);
        assert_eq!(token_values(&[&f], Kind::Max, 0, &[0]), vec![vec![1.0]]);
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
