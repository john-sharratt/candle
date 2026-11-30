//! One transformer layer, pre-norm: `x + attn(norm1(x))`, then
//! `x + ffn(norm2(x))`.
//!
//! A layer with weights per step has one FFN a position, chosen by the
//! position, as its attention's projections are.

use candle::{Result, Tensor};
use candle_nn::VarBuilder;

use super::attention::{Attention, KvCache};
use super::config::TransformerShape;
use super::gating::Gating;
use super::norm::RmsNormF32;
use super::rope::Rope;

#[derive(Debug, Clone)]
pub struct Layer {
    norm1: RmsNormF32,
    attn: Attention,
    norm2: RmsNormF32,
    /// One FFN, or one a position.
    ffn: Vec<Gating>,
}

impl Layer {
    /// Load `{vb}`: `norm1`, `self_attn`, `norm2`, and `gating` — or
    /// `gating.{step}` for each of `steps` positions when `steps > 1`.
    pub fn load(
        shape: &TransformerShape,
        steps: usize,
        eps: f64,
        rope: Option<Rope>,
        vb: VarBuilder,
    ) -> Result<Self> {
        let d = shape.d_model;
        let attn = Attention::load(
            d,
            shape.num_heads,
            steps,
            shape.context,
            rope,
            vb.pp("self_attn"),
        )?;
        let ffn = if steps == 1 {
            vec![Gating::load(d, shape.ffn_hidden, vb.pp("gating"))?]
        } else {
            (0..steps)
                .map(|s| Gating::load(d, shape.ffn_hidden, vb.pp("gating").pp(s)))
                .collect::<Result<_>>()?
        };
        Ok(Self {
            norm1: RmsNormF32::load(d, eps, vb.pp("norm1"))?,
            attn,
            norm2: RmsNormF32::load(d, eps, vb.pp("norm2"))?,
            ffn,
        })
    }

    /// `x` is `[b, t, d]`, its first position the cache's next.
    pub fn forward(&self, x: &Tensor, cache: &mut KvCache) -> Result<Tensor> {
        let offset = cache.offset();
        let x = (x + self.attn.forward(&self.norm1.forward(x)?, cache)?)?;
        let h = self.norm2.forward(&x)?;
        let update = if self.ffn.len() == 1 {
            self.ffn[0].forward(&h)?
        } else {
            let t = h.dim(1)?;
            let mut parts = Vec::with_capacity(t);
            for i in 0..t {
                let Some(ffn) = self.ffn.get(offset + i) else {
                    candle::bail!("position {} has no FFN", offset + i);
                };
                parts.push(ffn.forward(&h.narrow(1, i, 1)?)?);
            }
            Tensor::cat(&parts, 1)?
        };
        x + update
    }
}
