//! The temporal transformer's rotary embedding: interleaved (real, imaginary)
//! pairs, computed in F32.
//!
//! Pair `i` of a head of width `D` turns by `θ_i · t` at position `t`, with
//! `θ_i = exp(−i · 2 ln(P) / D)` and `P` the maximum period — the reference's
//! `apply_rope`. The pairs are adjacent elements, not the two halves of the
//! head.

use candle::{DType, Device, Result, Tensor};
use candle_nn::rotary_emb::rope_i_slow;

/// The rotation tables for one head width.
#[derive(Debug, Clone)]
pub struct Rope {
    head_dim: usize,
    max_period: f64,
}

impl Rope {
    pub fn new(head_dim: usize, max_period: f64) -> Self {
        Self {
            head_dim,
            max_period,
        }
    }

    /// `(cos, sin)`, each `[len, head_dim / 2]` in F32, for positions
    /// `offset .. offset + len`.
    pub fn tables(&self, offset: usize, len: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
        let half = self.head_dim / 2;
        let step = -self.max_period.ln() * 2.0 / self.head_dim as f64;
        let mut cos = Vec::with_capacity(len * half);
        let mut sin = Vec::with_capacity(len * half);
        for t in offset..offset + len {
            for i in 0..half {
                let theta = ((i as f32) * step as f32).exp();
                let angle = theta * t as f32;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        Ok((
            Tensor::from_vec(cos, (len, half), dev)?,
            Tensor::from_vec(sin, (len, half), dev)?,
        ))
    }

    /// Rotate `x`, `[b, heads, len, head_dim]`, whose first position is
    /// `offset`.
    pub fn apply(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let dtype = x.dtype();
        let len = x.dim(2)?;
        let (cos, sin) = self.tables(offset, len, x.device())?;
        let x = x.to_dtype(DType::F32)?.contiguous()?;
        rope_i_slow(&x, &cos, &sin)?.to_dtype(dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A head of width 4 at position 1: pair 0 turns by 1 radian, pair 1 by
    /// `exp(−2 ln(10000) / 4) = 0.01` radians. Adjacent elements are the pair.
    #[test]
    fn adjacent_pairs_turn_by_their_frequency() -> Result<()> {
        let dev = Device::Cpu;
        let rope = Rope::new(4, 10_000.0);
        let x = Tensor::new(&[[[[1.0f32, 0.0, 1.0, 0.0]]]], &dev)?;
        let y = rope.apply(&x, 1)?.flatten_all()?.to_vec1::<f32>()?;
        let (c0, s0) = (1.0f32.cos(), 1.0f32.sin());
        let theta1 = (-(10_000f64.ln()) * 2.0 / 4.0) as f32;
        let (c1, s1) = (theta1.exp().cos(), theta1.exp().sin());
        assert_eq!(y, vec![c0, s0, c1, s1]);
        // Position 0 does not turn.
        let y0 = rope.apply(&x, 0)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(y0, vec![1.0, 0.0, 1.0, 0.0]);
        Ok(())
    }
}
