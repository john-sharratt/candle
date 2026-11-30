//! One transformer layer, pre-norm: `x + attn(norm1(x))`, then
//! `x + ffn(norm2(x))`.
//!
//! The FFN is the tree's gated one (`QuantizedMlp`): the checkpoint's
//! `linear_in` is already `[gate ‖ up]`, the fused form, and `linear_out` the
//! down projection. A layer with weights per step has one FFN a step, chosen by
//! the step, as its attention's projections are.

use candle::quantized::Int8Mode;
use candle::{Module, Result, Tensor};
use candle_nn::kv_cache::{IndicesAndMask, ScatteredKvCache};

use super::attention::Attention;
use super::config::TransformerShape;
use super::rope::Rope;
use super::weights::{norm, proj};
use crate::models::quantized_mlp::QuantizedMlp;
use crate::quantized_nn::RmsNorm;
use crate::quantized_var_builder::VarBuilder;

#[derive(Debug, Clone)]
pub struct Layer {
    norm1: RmsNorm,
    attn: Attention,
    norm2: RmsNorm,
    /// One FFN, or one a step.
    ffn: Vec<QuantizedMlp>,
}

/// `{vb}.linear_in.weight` and `{vb}.linear_out.weight` as the tree's gated
/// FFN.
fn gating(vb: &VarBuilder, shape: &TransformerShape, mode: Int8Mode) -> Result<QuantizedMlp> {
    let (d, h) = (shape.d_model, shape.ffn_hidden);
    QuantizedMlp::from_repacked(
        Some(proj(vb, "linear_in.weight", 2 * h, d, mode)?),
        None,
        None,
        proj(vb, "linear_out.weight", d, h, mode)?,
    )
}

impl Layer {
    /// `{vb}`: `norm1`, `self_attn`, `norm2`, and `gating` — or `gating.{s}`
    /// for each of `steps` when `steps > 1`.
    pub fn load(
        vb: &VarBuilder,
        shape: &TransformerShape,
        steps: usize,
        eps: f64,
        rope: Option<Rope>,
        mode: Int8Mode,
    ) -> Result<Self> {
        let d = shape.d_model;
        let ffn = if steps == 1 {
            vec![gating(&vb.pp("gating"), shape, mode)?]
        } else {
            (0..steps)
                .map(|s| gating(&vb.pp("gating").pp(s), shape, mode))
                .collect::<Result<_>>()?
        };
        Ok(Self {
            norm1: norm(&vb.pp("norm1"), d, eps)?,
            attn: Attention::load(&vb.pp("self_attn"), d, shape.num_heads, steps, rope, mode)?,
            norm2: norm(&vb.pp("norm2"), d, eps)?,
            ffn,
        })
    }

    /// `x` is `[b, t, d]`; see [`Attention::forward`].
    pub fn forward(
        &self,
        x: &Tensor,
        step: usize,
        starts: &[usize],
        cache: &mut ScatteredKvCache,
        iam: &IndicesAndMask,
    ) -> Result<Tensor> {
        let x = (x + self
            .attn
            .forward(&self.norm1.forward(x)?, step, starts, cache, iam)?)?;
        let ffn = match self.ffn.as_slice() {
            [one] => one,
            per_step => per_step.get(step).ok_or_else(|| {
                candle::Error::Msg(format!("step {step} has no FFN: {} steps", per_step.len()))
            })?,
        };
        let update = ffn.forward(&self.norm2.forward(&x)?)?;
        x + update
    }
}
