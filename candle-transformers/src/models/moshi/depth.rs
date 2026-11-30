//! The depth transformer: one frame's codebooks, one step each.
//!
//! Step `k` reads the temporal state through its own projection
//! (`depformer_in.{k}`) plus the token before it — the frame's text token at
//! step 0, codebook `k − 1`'s after — and its head (`linears.{k}`) gives
//! codebook `k`'s logits. The steps are positions of a short transformer with a
//! set of weights each and no positional embedding, and its cache starts empty
//! every frame.

use candle::{Result, Tensor};
use candle_nn::VarBuilder;

use super::config::Config;
use super::embed::Embedding;
use super::transformer::Transformer;

#[derive(Debug, Clone)]
pub struct Depth {
    /// `depformer_in.{k}`, `[d_depth, d_temporal]`.
    ins: Vec<Tensor>,
    text_emb: Embedding,
    /// `depformer_emb.{k}`: codebook `k`'s token, read by step `k + 1`.
    audio_embs: Vec<Embedding>,
    transformer: Transformer,
    /// `linears.{k}`, `[audio_card, d_depth]`.
    heads: Vec<Tensor>,
}

impl Depth {
    /// Load `depformer_in`, `depformer_text_emb`, `depformer_emb`, `depformer`
    /// and `linears`.
    pub fn load(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let d = cfg.depth.d_model;
        let steps = cfg.depth_steps;
        Ok(Self {
            ins: (0..steps)
                .map(|k| {
                    vb.pp("depformer_in")
                        .pp(k)
                        .get((d, cfg.temporal.d_model), "weight")
                })
                .collect::<Result<_>>()?,
            text_emb: Embedding::load(cfg.text_card + 1, d, vb.pp("depformer_text_emb"))?,
            audio_embs: (0..steps - 1)
                .map(|k| Embedding::load(cfg.audio_card + 1, d, vb.pp("depformer_emb").pp(k)))
                .collect::<Result<_>>()?,
            transformer: Transformer::load(
                &cfg.depth,
                steps,
                cfg.norm_eps,
                None,
                vb.pp("depformer"),
            )?,
            heads: (0..steps)
                .map(|k| vb.pp("linears").pp(k).get((cfg.audio_card, d), "weight"))
                .collect::<Result<_>>()?,
        })
    }

    pub fn steps(&self) -> usize {
        self.heads.len()
    }

    /// Every codebook's logits for one frame, each step fed the token given
    /// for the one before it: `text` at step 0, `audio[k − 1]` at step `k`.
    /// `hidden` is the temporal state, `[1, 1, d_temporal]`.
    pub fn forced(&self, hidden: &Tensor, text: u32, audio: &[u32]) -> Result<Vec<Tensor>> {
        let mut cache = self.transformer.new_cache();
        let mut out = Vec::with_capacity(self.steps());
        for k in 0..self.steps() {
            let prev = if k == 0 {
                self.text_emb.row(Some(text))?
            } else {
                self.audio_embs[k - 1].row(Some(audio[k - 1]))?
            };
            let x = hidden
                .broadcast_matmul(&self.ins[k].t()?)?
                .broadcast_add(&prev)?;
            let y = self.transformer.forward(&x, &mut cache)?;
            out.push(y.broadcast_matmul(&self.heads[k].t()?)?.flatten_all()?);
        }
        Ok(out)
    }
}
