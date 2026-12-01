//! The temporal transformer's rotary embedding: interleaved (real, imaginary)
//! pairs, each batch row at its own position.
//!
//! Pair `i` of a head of width `D` turns by `θ_i · t` at position `t`, with
//! `θ_i = exp(−i · 2 ln(P) / D)` and `P` the maximum period — the reference's
//! `apply_rope`. The pairs are adjacent elements, not the two halves of the
//! head, which is `rope_i`'s layout. The angles are taken in F32, as the
//! reference takes them, and the tables are built in the activations' type so
//! the rotation converts nothing.

use candle::{DType, Device, Result, Tensor};
use candle_nn::rotary_emb::rope_i;

/// The rotation for one head width.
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

    /// `(cos, sin)`, each `[starts.len(), len, head_dim / 2]` in `dtype`: row
    /// `b` for positions `starts[b] .. starts[b] + len`.
    pub fn tables(
        &self,
        starts: &[usize],
        len: usize,
        dtype: DType,
        dev: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let half = self.head_dim / 2;
        let step = -self.max_period.ln() * 2.0 / self.head_dim as f64;
        let n = starts.len() * len * half;
        let mut cos = Vec::with_capacity(n);
        let mut sin = Vec::with_capacity(n);
        for &start in starts {
            for t in start..start + len {
                for i in 0..half {
                    let theta = ((i as f32) * step as f32).exp();
                    let angle = theta * t as f32;
                    cos.push(angle.cos());
                    sin.push(angle.sin());
                }
            }
        }
        let shape = (starts.len(), len, half);
        Ok((
            Tensor::from_vec(cos, shape, dev)?.to_dtype(dtype)?,
            Tensor::from_vec(sin, shape, dev)?.to_dtype(dtype)?,
        ))
    }

    /// Rotate `x`, `[b, heads, len, head_dim]` and contiguous, row `b`'s first
    /// position being `starts[b]`.
    pub fn apply(&self, x: &Tensor, starts: &[usize]) -> Result<Tensor> {
        let tables = self.tables(starts, x.dim(2)?, x.dtype(), x.device())?;
        rotate(x, &tables)
    }
}

/// Rotate `x`, `[b, heads, len, head_dim]` and contiguous, by `(cos, sin)`
/// from [`Rope::tables`] — one step's tables, built once and read by every
/// layer.
pub fn rotate(x: &Tensor, (cos, sin): &(Tensor, Tensor)) -> Result<Tensor> {
    rope_i(x, cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A head of width 4: pair 0 turns by 1 radian a position, pair 1 by
    /// `exp(−2 ln(10000) / 4) = 0.01`. Adjacent elements are the pair, and two
    /// batch rows at positions 1 and 0 turn by their own position.
    #[test]
    fn adjacent_pairs_turn_by_their_frequency_and_row() -> Result<()> {
        let dev = Device::Cpu;
        let rope = Rope::new(4, 10_000.0);
        let x = Tensor::new(
            &[[[[1.0f32, 0.0, 1.0, 0.0]]], [[[1.0, 0.0, 1.0, 0.0]]]],
            &dev,
        )?;
        let y = rope.apply(&x, &[1, 0])?.flatten_all()?.to_vec1::<f32>()?;
        let (c0, s0) = (1.0f32.cos(), 1.0f32.sin());
        let theta1 = ((-(10_000f64.ln()) * 2.0 / 4.0) as f32).exp();
        let (c1, s1) = (theta1.cos(), theta1.sin());
        assert_eq!(y, vec![c0, s0, c1, s1, 1.0, 0.0, 1.0, 0.0]);
        Ok(())
    }
}
