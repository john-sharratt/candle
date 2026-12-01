//! The transcriber's model: the temporal transformer and the four extra heads
//! that read its output.
//!
//! Each step reads, per call slot, the previous word piece and one frame of
//! the person's 32 codebooks, and gives the next word piece's logits and each
//! extra head's probabilities. The heads are Kyutai's end-of-turn predictors:
//! six classes each, softmaxed, of which the decoding loop keeps the first.

use candle::quantized::Int8Mode;
use candle::{DType, Device, Module, Result, Tensor};
use candle_nn::ops::softmax_last_dim;

use crate::models::moshi::temporal::Temporal;
use crate::models::moshi::transformer::TransformerCache;
use crate::models::moshi::weights::proj;
use crate::models::moshi::Config;
use crate::models::quantized_matmul::QMatMul;
use crate::quantized_var_builder::VarBuilder;

/// Extra heads, and the classes each predicts.
const EXTRA_HEADS: usize = 4;
const EXTRA_CLASSES: usize = 6;

#[derive(Debug, Clone)]
pub struct Stt {
    cfg: Config,
    temporal: Temporal,
    /// `extra_heads.{i}`, `[6, d]`.
    extra_heads: Vec<QMatMul>,
}

/// One step's outputs in every slot.
#[derive(Debug, Clone)]
pub struct SttStep {
    /// `[slots, text_card]`.
    pub text: Tensor,
    /// Per extra head, `[slots, 6]` probabilities.
    pub extra: Vec<Tensor>,
}

impl Stt {
    /// The transcriber from `vb`, a pack's tensors.
    pub fn load(vb: &VarBuilder, mode: Int8Mode, dtype: DType) -> Result<Self> {
        let cfg = Config::kyutai_stt_1b();
        let vb = vb.pp("lm");
        let temporal = Temporal::load(&cfg, &vb, mode, dtype)?;
        let extra_heads = (0..EXTRA_HEADS)
            .map(|i| {
                proj(
                    &vb.pp("extra_heads").pp(i),
                    "weight",
                    EXTRA_CLASSES,
                    cfg.temporal.d_model,
                    mode,
                )
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            cfg,
            temporal,
            extra_heads,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn new_cache(&self, slots: usize, dev: &Device) -> Result<TransformerCache> {
        self.temporal.new_cache(slots, dev)
    }

    /// One step: `frames[s]` is slot `s`'s previous word piece then its 32
    /// codes.
    pub fn step(
        &self,
        frames: &[Vec<Option<u32>>],
        cache: &mut TransformerCache,
    ) -> Result<SttStep> {
        let (hidden, text) = self.temporal.step(frames, cache)?;
        let extra = self
            .extra_heads
            .iter()
            .map(|h| softmax_last_dim(&h.forward(&hidden)?.squeeze(1)?))
            .collect::<Result<_>>()?;
        Ok(SttStep { text, extra })
    }
}
