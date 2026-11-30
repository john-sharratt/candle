//! The front end's RMS norm, computed in F32 whatever the activations' type.
//!
//! `y = x · α / √(mean(x²) + ε)`, with `x` and `α` taken to F32 and the result
//! taken back to `x`'s type — the reference's `rms_norm_f32`, ε = 1e-8.

use candle::{DType, Result, Tensor, D};
use candle_nn::VarBuilder;

/// One RMS norm: its scale, `[d]`, held in F32.
#[derive(Debug, Clone)]
pub struct RmsNormF32 {
    alpha: Tensor,
    eps: f64,
}

impl RmsNormF32 {
    /// Load `{vb}.alpha`, stored `[1, 1, d]`.
    pub fn load(d: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let alpha = vb
            .get((1, 1, d), "alpha")?
            .flatten_all()?
            .to_dtype(DType::F32)?;
        Ok(Self { alpha, eps })
    }

    pub fn from_alpha(alpha: Tensor, eps: f64) -> Result<Self> {
        Ok(Self {
            alpha: alpha.to_dtype(DType::F32)?,
            eps,
        })
    }

    /// Normalize over the last dimension.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let x = x.to_dtype(DType::F32)?;
        let var = (x.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?;
        let y = x.broadcast_div(&var.sqrt()?)?.broadcast_mul(&self.alpha)?;
        y.to_dtype(dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::Device;

    /// `[3, 4]` has mean square 12.5: each element over √12.5, times α.
    #[test]
    fn the_norm_is_the_reference_formula() -> Result<()> {
        let dev = Device::Cpu;
        let norm = RmsNormF32::from_alpha(Tensor::new(&[1.0f32, 2.0], &dev)?, 0.0)?;
        let y = norm.forward(&Tensor::new(&[[[3.0f32, 4.0]]], &dev)?)?;
        let got = y.flatten_all()?.to_vec1::<f32>()?;
        let s = 12.5f32.sqrt();
        assert_eq!(got, vec![3.0 / s, 2.0 * 4.0 / s]);
        Ok(())
    }
}
