//! The temporal transformer: one position a frame, reading every stream's token
//! and writing the frame's text logits and the state the depth transformer
//! starts from.

use candle::quantized::Int8Mode;
use candle::{DType, Device, Module, Result, Tensor};

use super::config::Config;
use super::embed::Embedding;
use super::rope::Rope;
use super::transformer::{Transformer, TransformerCache};
use super::weights::{norm, proj};
use crate::models::quantized_matmul::QMatMul;
use crate::quantized_nn::RmsNorm;
use crate::quantized_var_builder::VarBuilder;

#[derive(Debug, Clone)]
pub struct Temporal {
    text_emb: Embedding,
    audio_embs: Vec<Embedding>,
    transformer: Transformer,
    out_norm: RmsNorm,
    /// `[text_card, d]`.
    text_linear: QMatMul,
    dtype: DType,
}

impl Temporal {
    /// `text_emb`, `emb.{k}`, `transformer`, `out_norm` and `text_linear`
    /// under `vb`, the activations in `dtype`.
    pub fn load(cfg: &Config, vb: &VarBuilder, mode: Int8Mode, dtype: DType) -> Result<Self> {
        let shape = &cfg.temporal;
        let d = shape.d_model;
        let rope = Rope::new(shape.head_dim(), cfg.rope_max_period);
        Ok(Self {
            text_emb: Embedding::load(vb, "text_emb.weight", cfg.text_card + 1, d, dtype)?,
            audio_embs: (0..cfg.audio_codebooks)
                .map(|k| {
                    Embedding::load(&vb.pp("emb").pp(k), "weight", cfg.audio_card + 1, d, dtype)
                })
                .collect::<Result<_>>()?,
            transformer: Transformer::load(
                &vb.pp("transformer"),
                shape,
                1,
                cfg.norm_eps,
                Some(rope),
                mode,
            )?,
            out_norm: norm(&vb.pp("out_norm"), d, cfg.norm_eps)?,
            text_linear: proj(vb, "text_linear.weight", cfg.text_card, d, mode)?,
            dtype,
        })
    }

    pub fn new_cache(&self, slots: usize, dev: &Device) -> Result<TransformerCache> {
        self.transformer.new_cache(slots, self.dtype, dev)
    }

    /// The sum of each slot's frame embeddings, `[slots, 1, d]`: each row of
    /// `frames` is one slot's tokens, text first, then each audio codebook.
    pub fn embed(&self, frames: &[Vec<Option<u32>>]) -> Result<Tensor> {
        let streams = 1 + self.audio_embs.len();
        if let Some(f) = frames.iter().find(|f| f.len() != streams) {
            candle::bail!("a frame is {streams} tokens, got {}", f.len());
        }
        let column = |s: usize| frames.iter().map(|f| f[s]).collect::<Vec<_>>();
        let mut emb = self.text_emb.rows(&column(0))?;
        for (k, table) in self.audio_embs.iter().enumerate() {
            emb = (emb + table.rows(&column(1 + k))?)?;
        }
        emb.unsqueeze(1)
    }

    /// Step one frame in every slot: `(hidden, text_logits)`, `[slots, 1, d]`
    /// and `[slots, text_card]`.
    pub fn step(
        &self,
        frames: &[Vec<Option<u32>>],
        cache: &mut TransformerCache,
    ) -> Result<(Tensor, Tensor)> {
        let x = self.transformer.forward(&self.embed(frames)?, 0, cache)?;
        let hidden = self.out_norm.forward(&x)?;
        let logits = self.text_linear.forward(&hidden)?.squeeze(1)?;
        Ok((hidden, logits))
    }
}
