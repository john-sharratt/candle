//! The depth transformer: one frame's codebooks, one step each.
//!
//! Step `k` reads the temporal state through its own projection
//! (`depformer_in.{k}`) plus the token before it — the frame's text token at
//! step 0, codebook `k − 1`'s after — and its head (`linears.{k}`) gives
//! codebook `k`'s logits. The steps are positions of a short transformer with a
//! set of weights each and no positional embedding, and its cache starts empty
//! every frame.

use candle::quantized::Int8Mode;
use candle::{DType, Device, IndexOp, Module, Result, Tensor};

use super::config::Config;
use super::embed::Embedding;
use super::transformer::{Transformer, TransformerCache};
use super::weights::proj;
use crate::generation::LogitsProcessor;
use crate::models::quantized_matmul::QMatMul;
use crate::quantized_var_builder::VarBuilder;

#[derive(Debug, Clone)]
pub struct Depth {
    /// `depformer_in.{k}`, `[d_depth, d_temporal]`.
    ins: Vec<QMatMul>,
    text_emb: Embedding,
    /// `depformer_emb.{k}`: codebook `k`'s token, read by step `k + 1`.
    audio_embs: Vec<Embedding>,
    transformer: Transformer,
    /// `linears.{k}`, `[audio_card, d_depth]`.
    heads: Vec<QMatMul>,
    dtype: DType,
}

impl Depth {
    /// `depformer_in`, `depformer_text_emb`, `depformer_emb`, `depformer` and
    /// `linears` under `vb`, the activations in `dtype`.
    pub fn load(cfg: &Config, vb: &VarBuilder, mode: Int8Mode, dtype: DType) -> Result<Self> {
        let d = cfg.depth.d_model;
        let steps = cfg.depth_steps;
        let per_step = |name: &str, rows: usize, cols: usize| -> Result<Vec<QMatMul>> {
            (0..steps)
                .map(|k| proj(&vb.pp(name).pp(k), "weight", rows, cols, mode))
                .collect()
        };
        Ok(Self {
            ins: per_step("depformer_in", d, cfg.temporal.d_model)?,
            text_emb: Embedding::load(
                vb,
                "depformer_text_emb.weight",
                cfg.text_card + 1,
                d,
                dtype,
            )?,
            audio_embs: (0..steps - 1)
                .map(|k| {
                    Embedding::load(
                        &vb.pp("depformer_emb").pp(k),
                        "weight",
                        cfg.audio_card + 1,
                        d,
                        dtype,
                    )
                })
                .collect::<Result<_>>()?,
            transformer: Transformer::load(
                &vb.pp("depformer"),
                &cfg.depth,
                steps,
                cfg.norm_eps,
                None,
                mode,
            )?,
            heads: per_step("linears", cfg.audio_card, d)?,
            dtype,
        })
    }

    pub fn steps(&self) -> usize {
        self.heads.len()
    }

    /// A cache for `slots` call slots, reused frame after frame.
    pub fn new_cache(&self, slots: usize, dev: &Device) -> Result<TransformerCache> {
        self.transformer.new_cache(slots, self.dtype, dev)
    }

    /// The first `steps` codebooks of one frame in every slot, each sampled by
    /// its slot's `samplers[s]` and fed to the next step: step 0 reads the
    /// frame's text `text[s]`, step `k` the code step `k − 1` chose. `hidden`
    /// is the temporal state, `[slots, 1, d_temporal]`; the result is
    /// `codes[s][k]`.
    pub fn generate(
        &self,
        hidden: &Tensor,
        text: &[u32],
        steps: usize,
        samplers: &mut [LogitsProcessor],
        cache: &mut TransformerCache,
    ) -> Result<Vec<Vec<u32>>> {
        if steps > self.steps() {
            candle::bail!(
                "the depth transformer has {} steps, {steps} asked",
                self.steps()
            );
        }
        cache.reset();
        let mut codes: Vec<Vec<u32>> = vec![Vec::with_capacity(steps); text.len()];
        let mut prev: Vec<u32> = text.to_vec();
        for k in 0..steps {
            let tokens: Vec<Option<u32>> = prev.iter().map(|&t| Some(t)).collect();
            let emb = if k == 0 {
                self.text_emb.rows(&tokens)?
            } else {
                self.audio_embs[k - 1].rows(&tokens)?
            };
            let x = self.ins[k]
                .forward(hidden)?
                .broadcast_add(&emb.unsqueeze(1)?)?;
            let y = self.transformer.forward(&x, k, cache)?;
            let logits = self.heads[k].forward(&y)?.squeeze(1)?;
            for (s, sampler) in samplers.iter_mut().enumerate() {
                let code = sampler.sample(&logits.i(s)?)?;
                codes[s].push(code);
                prev[s] = code;
            }
        }
        Ok(codes)
    }

    /// Every codebook's logits for one frame in every slot, each step fed the
    /// token given for the one before it: `prev[s][0]` (the frame's text) at
    /// step 0, `prev[s][k]` (codebook `k − 1`'s) at step `k`. `hidden` is the
    /// temporal state, `[slots, 1, d_temporal]`; each result is
    /// `[slots, audio_card]`.
    pub fn forced(
        &self,
        hidden: &Tensor,
        prev: &[Vec<u32>],
        cache: &mut TransformerCache,
    ) -> Result<Vec<Tensor>> {
        cache.reset();
        let mut out = Vec::with_capacity(self.steps());
        for k in 0..self.steps() {
            let tokens: Vec<Option<u32>> = prev.iter().map(|p| Some(p[k])).collect();
            let emb = if k == 0 {
                self.text_emb.rows(&tokens)?
            } else {
                self.audio_embs[k - 1].rows(&tokens)?
            };
            let x = self.ins[k]
                .forward(hidden)?
                .broadcast_add(&emb.unsqueeze(1)?)?;
            let y = self.transformer.forward(&x, k, cache)?;
            out.push(self.heads[k].forward(&y)?.squeeze(1)?);
        }
        Ok(out)
    }
}
