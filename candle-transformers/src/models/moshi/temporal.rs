//! The temporal transformer: one position a frame, reading every stream's token
//! and writing the frame's text logits and the state the depth transformer
//! starts from.

use candle::{Result, Tensor};
use candle_nn::VarBuilder;

use super::config::Config;
use super::embed::Embedding;
use super::norm::RmsNormF32;
use super::rope::Rope;
use super::transformer::{Transformer, TransformerCache};

#[derive(Debug, Clone)]
pub struct Temporal {
    text_emb: Embedding,
    audio_embs: Vec<Embedding>,
    transformer: Transformer,
    out_norm: RmsNormF32,
    /// `[text_card, d]`.
    text_linear: Tensor,
}

impl Temporal {
    /// Load `text_emb`, `emb.{k}`, `transformer`, `out_norm` and `text_linear`.
    pub fn load(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let shape = &cfg.temporal;
        let d = shape.d_model;
        let rope = Rope::new(shape.head_dim(), cfg.rope_max_period);
        Ok(Self {
            text_emb: Embedding::load(cfg.text_card + 1, d, vb.pp("text_emb"))?,
            audio_embs: (0..cfg.audio_codebooks)
                .map(|k| Embedding::load(cfg.audio_card + 1, d, vb.pp("emb").pp(k)))
                .collect::<Result<_>>()?,
            transformer: Transformer::load(
                shape,
                1,
                cfg.norm_eps,
                Some(rope),
                vb.pp("transformer"),
            )?,
            out_norm: RmsNormF32::load(d, cfg.norm_eps, vb.pp("out_norm"))?,
            text_linear: vb.get((cfg.text_card, d), "text_linear.weight")?,
        })
    }

    pub fn new_cache(&self) -> TransformerCache {
        self.transformer.new_cache()
    }

    /// The sum of a frame's embeddings, `[1, 1, d]`: text first in `tokens`,
    /// then each audio codebook.
    pub fn embed(&self, tokens: &[Option<u32>]) -> Result<Tensor> {
        if tokens.len() != 1 + self.audio_embs.len() {
            candle::bail!(
                "a frame is {} tokens, got {}",
                1 + self.audio_embs.len(),
                tokens.len()
            );
        }
        let mut emb = self.text_emb.row(tokens[0])?;
        for (table, &token) in self.audio_embs.iter().zip(&tokens[1..]) {
            emb = (emb + table.row(token)?)?;
        }
        emb.unsqueeze(0)
    }

    /// Step one frame: `(hidden, text_logits)`, `[1, 1, d]` and `[text_card]`.
    pub fn step(
        &self,
        tokens: &[Option<u32>],
        cache: &mut TransformerCache,
    ) -> Result<(Tensor, Tensor)> {
        let x = self.transformer.forward(&self.embed(tokens)?, cache)?;
        let hidden = self.out_norm.forward(&x)?;
        let logits = hidden
            .broadcast_matmul(&self.text_linear.t()?)?
            .flatten_all()?;
        Ok((hidden, logits))
    }
}
