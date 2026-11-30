//! The gated feed-forward: `linear_out(silu(gate) · up)`, where `linear_in`
//! gives `[gate ‖ up]`.

use candle::{Result, Tensor, D};
use candle_nn::VarBuilder;

/// One gated FFN: `linear_in` `[2h, d]`, `linear_out` `[d, h]`.
#[derive(Debug, Clone)]
pub struct Gating {
    linear_in: Tensor,
    linear_out: Tensor,
    hidden: usize,
}

impl Gating {
    pub fn load(d: usize, hidden: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            linear_in: vb.get((2 * hidden, d), "linear_in.weight")?,
            linear_out: vb.get((d, hidden), "linear_out.weight")?,
            hidden,
        })
    }

    pub fn from_weights(linear_in: Tensor, linear_out: Tensor) -> Result<Self> {
        let hidden = linear_out.dim(1)?;
        Ok(Self {
            linear_in,
            linear_out,
            hidden,
        })
    }

    /// `x` is `[.., d]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = x.broadcast_matmul(&self.linear_in.t()?)?;
        let gate = h.narrow(D::Minus1, 0, self.hidden)?;
        let up = h.narrow(D::Minus1, self.hidden, self.hidden)?;
        let a = (candle_nn::ops::silu(&gate)? * up)?;
        a.broadcast_matmul(&self.linear_out.t()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::Device;

    /// `d = 1`, `h = 1`: `linear_in = [2, 3]` gives gate `2x`, up `3x`; the
    /// output is `5 · silu(2x) · 3x`.
    #[test]
    fn the_gate_is_the_first_half() -> Result<()> {
        let dev = Device::Cpu;
        let g = Gating::from_weights(
            Tensor::new(&[[2.0f32], [3.0]], &dev)?,
            Tensor::new(&[[5.0f32]], &dev)?,
        )?;
        let y = g
            .forward(&Tensor::new(&[[1.0f32]], &dev)?)?
            .to_vec2::<f32>()?[0][0];
        // SiLU rounds one way or another in its last bit: the structure is the
        // assertion, not the activation's rounding.
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let want = 5.0 * silu(2.0) * 3.0;
        assert!((y - want).abs() <= want * 1e-6, "{y} against {want}");
        // The halves the other way round would give 5 · silu(3) · 2.
        assert!((y - 5.0 * silu(3.0) * 2.0).abs() > 1.0);
        Ok(())
    }
}
