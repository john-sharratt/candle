//! Causal multi-head attention over a window, with its key/value cache.
//!
//! One projection gives `q`, `k` and `v`, laid out `(part, head, dim)`: every
//! query head, then every key head, then every value head. A query at position
//! `p` reads the keys at positions `p − context + 1 ..= p`. The temporal
//! transformer shares one set of weights across positions and turns `q` and `k`
//! by RoPE; the depth transformer has a set per position (`steps`) and no
//! positional embedding — its position *is* which weights it reads.

use candle::{DType, Result, Tensor};
use candle_nn::VarBuilder;

use super::rope::Rope;

/// The keys and values a stream of positions has written, trimmed to the
/// window, and the next position.
#[derive(Debug, Clone, Default)]
pub struct KvCache {
    k: Option<Tensor>,
    v: Option<Tensor>,
    offset: usize,
}

impl KvCache {
    /// The position the next token is written at.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Forget every position.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// One attention.
#[derive(Debug, Clone)]
pub struct Attention {
    /// `[steps · 3d, d]`.
    in_proj: Tensor,
    /// `[steps · d, d]`.
    out_proj: Tensor,
    /// Weight sets, one a position; 1 when every position shares them.
    steps: usize,
    d: usize,
    heads: usize,
    context: usize,
    rope: Option<Rope>,
}

impl Attention {
    /// Load `{vb}.in_proj_weight` and `{vb}.out_proj.weight`.
    pub fn load(
        d: usize,
        heads: usize,
        steps: usize,
        context: usize,
        rope: Option<Rope>,
        vb: VarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            in_proj: vb.get((steps * 3 * d, d), "in_proj_weight")?,
            out_proj: vb.get((steps * d, d), "out_proj.weight")?,
            steps,
            d,
            heads,
            context,
            rope,
        })
    }

    /// The `rows`-row slice of a stacked weight for position `pos`.
    fn weight(&self, stacked: &Tensor, rows: usize, pos: usize) -> Result<Tensor> {
        if self.steps == 1 {
            Ok(stacked.clone())
        } else {
            if pos >= self.steps {
                candle::bail!(
                    "position {pos} has no weights: this attention has {} steps",
                    self.steps
                );
            }
            stacked.narrow(0, pos * rows, rows)
        }
    }

    /// Project each position of `x`, `[b, t, d_in]`, by its own weights.
    fn project(&self, x: &Tensor, stacked: &Tensor, rows: usize, offset: usize) -> Result<Tensor> {
        if self.steps == 1 {
            return x.broadcast_matmul(&stacked.t()?);
        }
        let t = x.dim(1)?;
        let mut parts = Vec::with_capacity(t);
        for i in 0..t {
            let w = self.weight(stacked, rows, offset + i)?;
            parts.push(x.narrow(1, i, 1)?.broadcast_matmul(&w.t()?)?);
        }
        Tensor::cat(&parts, 1)
    }

    /// Attend `x`, `[b, t, d]`, whose first position is the cache's next one,
    /// and write its keys and values into the cache.
    pub fn forward(&self, x: &Tensor, cache: &mut KvCache) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let offset = cache.offset;
        let head_dim = self.d / self.heads;
        let qkv = self.project(x, &self.in_proj, 3 * self.d, offset)?;
        let qkv = qkv
            .reshape((b, t, 3, self.heads, head_dim))?
            .permute((2, 0, 3, 1, 4))?;
        let mut q = qkv.get(0)?.contiguous()?;
        let mut k = qkv.get(1)?.contiguous()?;
        let v = qkv.get(2)?.contiguous()?;
        if let Some(rope) = &self.rope {
            q = rope.apply(&q, offset)?;
            k = rope.apply(&k, offset)?;
        }
        let k = match &cache.k {
            Some(prev) => Tensor::cat(&[prev, &k], 2)?,
            None => k,
        };
        let v = match &cache.v {
            Some(prev) => Tensor::cat(&[prev, &v], 2)?,
            None => v,
        };
        let keys = k.dim(2)?;
        // The first cached key's position.
        let first = offset + t - keys;

        let scale = 1.0 / (head_dim as f64).sqrt();
        let scores = (q.matmul(&k.t()?)? * scale)?;
        let mut mask = Vec::with_capacity(t * keys);
        for qi in 0..t {
            let pq = offset + qi;
            for ki in 0..keys {
                let pk = first + ki;
                let visible = pk <= pq && pq - pk < self.context;
                mask.push(if visible { 0.0f32 } else { f32::NEG_INFINITY });
            }
        }
        let mask = Tensor::from_vec(mask, (t, keys), x.device())?.to_dtype(scores.dtype())?;
        let probs = candle_nn::ops::softmax_last_dim(&scores.broadcast_add(&mask)?)?;
        let out = probs.matmul(&v)?.transpose(1, 2)?.reshape((b, t, self.d))?;
        let out = self.project(&out, &self.out_proj, self.d, offset)?;

        // Keep only the window: no later query reads further back.
        let keep = keys.min(self.context.saturating_sub(1).max(1));
        let (k, v) = if keep < keys {
            (
                k.narrow(2, keys - keep, keep)?,
                v.narrow(2, keys - keep, keep)?,
            )
        } else {
            (k, v)
        };
        cache.k = Some(k);
        cache.v = Some(v);
        cache.offset = offset + t;
        Ok(out)
    }

    /// The scores' type, for a caller building inputs alongside.
    pub fn dtype(&self) -> DType {
        self.in_proj.dtype()
    }
}

/// `softmax` over the last dimension, exposed for the tests' arithmetic.
#[cfg(test)]
fn softmax(xs: &[f32]) -> Vec<f32> {
    let m = xs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = xs.iter().map(|x| (x - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::Device;

    /// One head of width 1, identity projections: the output at a position is
    /// the softmax-weighted mean of the values it can see.
    fn identity_attention(context: usize) -> Result<Attention> {
        let dev = Device::Cpu;
        Ok(Attention {
            in_proj: Tensor::new(&[[1.0f32], [1.0], [1.0]], &dev)?,
            out_proj: Tensor::new(&[[1.0f32]], &dev)?,
            steps: 1,
            d: 1,
            heads: 1,
            context,
            rope: None,
        })
    }

    /// Stepped one position at a time, a window of two reads the current and
    /// the previous position only.
    #[test]
    fn a_query_reads_its_window_and_no_further() -> Result<()> {
        let dev = Device::Cpu;
        let attn = identity_attention(2)?;
        let mut cache = KvCache::default();
        let xs = [1.0f32, 2.0, 3.0];
        let mut got = Vec::new();
        for &x in &xs {
            let y = attn.forward(&Tensor::new(&[[[x]]], &dev)?, &mut cache)?;
            got.push(y.flatten_all()?.to_vec1::<f32>()?[0]);
        }
        // Position 2 sees positions 1 and 2: scores 3·2 and 3·3.
        let p = softmax(&[6.0, 9.0]);
        let want2 = p[0] * 2.0 + p[1] * 3.0;
        assert!((got[2] - want2).abs() < 1e-6, "{} against {want2}", got[2]);
        assert_eq!(cache.offset(), 3);
        Ok(())
    }

    /// The whole block at once and one position at a time give the same
    /// outputs: the mask and the cache say the same thing.
    #[test]
    fn a_block_and_its_steps_agree() -> Result<()> {
        let dev = Device::Cpu;
        let attn = identity_attention(2)?;
        let block = attn.forward(
            &Tensor::new(&[[[1.0f32], [2.0], [3.0]]], &dev)?,
            &mut KvCache::default(),
        )?;
        let block = block.flatten_all()?.to_vec1::<f32>()?;
        let mut cache = KvCache::default();
        for (i, x) in [1.0f32, 2.0, 3.0].into_iter().enumerate() {
            let y = attn.forward(&Tensor::new(&[[[x]]], &dev)?, &mut cache)?;
            let y = y.flatten_all()?.to_vec1::<f32>()?[0];
            assert!(
                (y - block[i]).abs() < 1e-6,
                "position {i}: {y} against {}",
                block[i]
            );
        }
        Ok(())
    }
}
