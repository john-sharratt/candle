//! Causal multi-head attention over a window, through a scattered cache.
//!
//! One projection gives `q`, `k` and `v`, laid out `(part, head, dim)`: every
//! query head, then every key head, then every value head. A query reads the
//! last `context` positions written, itself included — the window and the
//! causal order are the scattered cache's mask (`ScatteredCacheBuilder`), one
//! row per batch row, so each call slot runs at its own position.
//!
//! The temporal transformer shares one set of weights across positions and
//! turns `q` and `k` by RoPE; the depth transformer has a set per step and no
//! positional embedding — its step *is* which weights it reads, and it steps
//! one position at a time.

use candle::quantized::Int8Mode;
use candle::{Module, Result, Tensor};
use candle_nn::kv_cache::{IndicesAndMask, ScatteredKvCache};
use candle_nn::ops::softmax_last_dim;

use super::rope::Rope;
use super::weights::proj;
use crate::models::quantized_matmul::QMatMul;
use crate::quantized_var_builder::VarBuilder;

/// One attention.
#[derive(Debug, Clone)]
pub struct Attention {
    /// `in_projs.{s}`, `[3d, d]`: one, or one a step.
    in_projs: Vec<QMatMul>,
    /// `out_projs.{s}`, `[d, d]`.
    out_projs: Vec<QMatMul>,
    d: usize,
    heads: usize,
    rope: Option<Rope>,
}

impl Attention {
    /// `{vb}.in_projs.{s}` and `{vb}.out_projs.{s}` for each of `steps`.
    pub fn load(
        vb: &VarBuilder,
        d: usize,
        heads: usize,
        steps: usize,
        rope: Option<Rope>,
        mode: Int8Mode,
    ) -> Result<Self> {
        let set = |name: &str, rows: usize| -> Result<Vec<QMatMul>> {
            (0..steps)
                .map(|s| proj(&vb.pp(name).pp(s), "weight", rows, d, mode))
                .collect()
        };
        Ok(Self {
            in_projs: set("in_projs", 3 * d)?,
            out_projs: set("out_projs", d)?,
            d,
            heads,
            rope,
        })
    }

    /// From weights already built: one pair, shared by every position.
    pub fn from_weights(
        in_proj: QMatMul,
        out_proj: QMatMul,
        d: usize,
        heads: usize,
        rope: Option<Rope>,
    ) -> Self {
        Self {
            in_projs: vec![in_proj],
            out_projs: vec![out_proj],
            d,
            heads,
            rope,
        }
    }

    /// The weights `step` reads: the shared pair, or the step's own.
    fn weights(&self, step: usize, t: usize) -> Result<(&QMatMul, &QMatMul)> {
        if self.in_projs.len() == 1 {
            return Ok((&self.in_projs[0], &self.out_projs[0]));
        }
        if t != 1 {
            candle::bail!(
                "an attention with weights per step takes one position at a time, got {t}"
            );
        }
        match (self.in_projs.get(step), self.out_projs.get(step)) {
            (Some(i), Some(o)) => Ok((i, o)),
            _ => candle::bail!(
                "step {step} has no weights: this attention has {}",
                self.in_projs.len()
            ),
        }
    }

    /// Attend `x`, `[b, t, d]`, whose row `b` starts at position `starts[b]`
    /// and is the depth transformer's step `step`, writing its keys and values
    /// where `iam` says.
    pub fn forward(
        &self,
        x: &Tensor,
        step: usize,
        starts: &[usize],
        cache: &mut ScatteredKvCache,
        iam: &IndicesAndMask,
    ) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let (in_proj, out_proj) = self.weights(step, t)?;
        let head_dim = self.d / self.heads;
        let qkv = in_proj
            .forward(x)?
            .reshape((b, t, 3, self.heads, head_dim))?
            .permute((2, 0, 3, 1, 4))?;
        let mut q = qkv.get(0)?.contiguous()?;
        let mut k = qkv.get(1)?.contiguous()?;
        let v = qkv.get(2)?.contiguous()?;
        if let Some(rope) = &self.rope {
            q = rope.apply(&q, starts)?;
            k = rope.apply(&k, starts)?;
        }
        let (k, v) = cache.append(&k, &v, iam)?;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let scores = (q.matmul(&k.t()?)? * scale)?.broadcast_add(iam.mask())?;
        let out = softmax_last_dim(&scores)?
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((b, t, self.d))?;
        out_proj.forward(&out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::quantized::{GgmlDType, QTensor};
    use candle::{DType, Device};
    use candle_nn::kv_cache::ScatteredCacheBuilder;
    use std::sync::Arc;

    /// A `[rows.len(), 1]` weight: one input, each output its row's factor.
    fn weight(rows: &[f32]) -> Result<QMatMul> {
        let t = Tensor::from_vec(rows.to_vec(), (rows.len(), 1), &Device::Cpu)?;
        QMatMul::from_weights(Arc::new(QTensor::quantize(&t, GgmlDType::F32)?))
    }

    /// One head of width 1, identity projections: the output at a position is
    /// the softmax-weighted mean of the values it can see.
    fn identity_attention() -> Result<Attention> {
        Ok(Attention::from_weights(
            weight(&[1.0, 1.0, 1.0])?,
            weight(&[1.0])?,
            1,
            1,
            None,
        ))
    }

    fn softmax(xs: &[f32]) -> Vec<f32> {
        let m = xs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = xs.iter().map(|x| (x - m).exp()).collect();
        let s: f32 = e.iter().sum();
        e.iter().map(|x| x / s).collect()
    }

    /// Stepped one position at a time, a window of two reads the current and
    /// the previous position only.
    #[test]
    fn a_query_reads_its_window_and_no_further() -> Result<()> {
        let dev = Device::Cpu;
        let attn = identity_attention()?;
        let mut builder = ScatteredCacheBuilder::new(1, 2, DType::F32, &dev)?;
        let mut cache = builder.make_cache(1, 1)?;
        let mut got = Vec::new();
        for x in [1.0f32, 2.0, 3.0] {
            let starts = builder.positions().to_vec();
            let iam = builder.indices_and_mask(1, &[true])?;
            let y = attn.forward(&Tensor::new(&[[[x]]], &dev)?, 0, &starts, &mut cache, &iam)?;
            got.push(y.flatten_all()?.to_vec1::<f32>()?[0]);
        }
        // Position 2 sees positions 1 and 2: scores 3·2 and 3·3.
        let p = softmax(&[6.0, 9.0]);
        let want2 = p[0] * 2.0 + p[1] * 3.0;
        assert!((got[2] - want2).abs() < 1e-6, "{} against {want2}", got[2]);
        assert_eq!(builder.positions(), [3]);
        Ok(())
    }

    /// Two call slots step side by side and never read each other: a slot
    /// reset to position 0 sees only its own new value, the other its whole
    /// window.
    #[test]
    fn slots_are_apart_and_reset_alone() -> Result<()> {
        let dev = Device::Cpu;
        let attn = identity_attention()?;
        let mut builder = ScatteredCacheBuilder::new(2, 4, DType::F32, &dev)?;
        let mut cache = builder.make_cache(1, 1)?;
        let mut step = |builder: &mut ScatteredCacheBuilder, xs: [f32; 2]| -> Result<Vec<f32>> {
            let starts = builder.positions().to_vec();
            let iam = builder.indices_and_mask(1, &[true, true])?;
            let x = Tensor::new(&[[[xs[0]]], [[xs[1]]]], &dev)?;
            attn.forward(&x, 0, &starts, &mut cache, &iam)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        step(&mut builder, [1.0, 5.0])?;
        builder.reset_batch_index(1);
        let y = step(&mut builder, [2.0, 7.0])?;
        let p = softmax(&[2.0, 4.0]);
        assert!((y[0] - (p[0] + p[1] * 2.0)).abs() < 1e-6, "{y:?}");
        assert!((y[1] - 7.0).abs() < 1e-6, "{y:?}");
        assert_eq!(builder.positions(), [2, 1]);
        Ok(())
    }

    /// The depth transformer's weights are its step's: step 1 reads the
    /// second pair, and two positions at once are refused.
    #[test]
    fn per_step_weights_are_the_steps_own() -> Result<()> {
        let dev = Device::Cpu;
        let attn = Attention {
            in_projs: vec![weight(&[1.0, 1.0, 1.0])?, weight(&[1.0, 1.0, 1.0])?],
            out_projs: vec![weight(&[1.0])?, weight(&[10.0])?],
            d: 1,
            heads: 1,
            rope: None,
        };
        let mut builder = ScatteredCacheBuilder::new(1, 2, DType::F32, &dev)?;
        let mut cache = builder.make_cache(1, 1)?;
        let iam = builder.indices_and_mask(1, &[true])?;
        let y = attn.forward(
            &Tensor::new(&[[[2.0f32]]], &dev)?,
            1,
            &[0],
            &mut cache,
            &iam,
        )?;
        assert_eq!(y.flatten_all()?.to_vec1::<f32>()?, [20.0]);
        let iam = builder.indices_and_mask(2, &[true])?;
        let two = Tensor::new(&[[[1.0f32], [2.0]]], &dev)?;
        assert!(attn.forward(&two, 0, &[1], &mut cache, &iam).is_err());
        Ok(())
    }
}
