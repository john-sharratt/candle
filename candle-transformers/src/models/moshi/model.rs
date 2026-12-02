//! The front end whole: the temporal transformer and the depth transformer it
//! feeds, read from PersonaPlex's pack (`source::PERSONAPLEX`), over the call
//! slots' streams of frames.

use candle::quantized::Int8Mode;
use candle::{DType, Device, Result, Tensor};

use super::config::Config;
use super::depth::Depth;
use super::temporal::Temporal;
use super::transformer::TransformerCache;
use crate::generation::LogitsProcessor;
use crate::quantized_var_builder::VarBuilder;

#[derive(Debug, Clone)]
pub struct Moshi {
    cfg: Config,
    temporal: Temporal,
    depth: Depth,
}

/// The slots' caches: the temporal transformer's, kept across frames, and the
/// depth transformer's, started afresh each frame.
#[derive(Debug, Clone)]
pub struct MoshiCache {
    pub temporal: TransformerCache,
    depth: TransformerCache,
}

/// One frame's outputs in every slot: the temporal state, its text logits and
/// every codebook's.
#[derive(Debug, Clone)]
pub struct FrameLogits {
    /// The temporal transformer's output, `[slots, 1, d]`, which the depth
    /// transformer read.
    pub hidden: Tensor,
    /// `[slots, text_card]`.
    pub text: Tensor,
    /// `depth_steps` of `[slots, audio_card]`.
    pub audio: Vec<Tensor>,
}

impl Moshi {
    /// The front end from `vb`, a pack's tensors, its matmuls at `mode` and
    /// its activations in `dtype`.
    pub fn load(cfg: Config, vb: &VarBuilder, mode: Int8Mode, dtype: DType) -> Result<Self> {
        let vb = vb.pp("lm");
        let temporal = Temporal::load(&cfg, &vb, mode, dtype)?;
        let depth = Depth::load(&cfg, &vb, mode, dtype)?;
        Ok(Self {
            cfg,
            temporal,
            depth,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn new_cache(&self, slots: usize, dev: &Device) -> Result<MoshiCache> {
        Ok(MoshiCache {
            temporal: self.temporal.new_cache(slots, dev)?,
            depth: self.depth.new_cache(slots, dev)?,
        })
    }

    /// Step one frame in every slot with every token given: the temporal
    /// transformer reads `inputs[s]` (the frame's tokens, text first), and the
    /// depth transformer is fed `targets[s]` (the tokens the frame produces,
    /// text first) as each step's previous token — the reference's
    /// teacher-forced scoring.
    pub fn step_forced(
        &self,
        inputs: &[Vec<Option<u32>>],
        targets: &[Vec<u32>],
        cache: &mut MoshiCache,
    ) -> Result<FrameLogits> {
        let (hidden, text) = self.temporal.step(inputs, &mut cache.temporal)?;
        let audio = self.depth.forced(&hidden, targets, &mut cache.depth)?;
        Ok(FrameLogits {
            hidden,
            text,
            audio,
        })
    }

    /// The temporal transformer's step alone: `(hidden, text_logits)`,
    /// `[slots, 1, d]` and `[slots, text_card]`.
    pub(super) fn temporal_forward(
        &self,
        inputs: &[Vec<Option<u32>>],
        cache: &mut MoshiCache,
    ) -> Result<(Tensor, Tensor)> {
        self.temporal.step(inputs, &mut cache.temporal)
    }

    /// The depth transformer's first `steps` codebooks, sampled
    /// ([`Depth::generate`]).
    pub(super) fn depth_generate(
        &self,
        hidden: &Tensor,
        text: &[u32],
        steps: usize,
        samplers: &mut [LogitsProcessor],
        cache: &mut MoshiCache,
    ) -> Result<Vec<Vec<u32>>> {
        self.depth
            .generate(hidden, text, steps, samplers, &mut cache.depth)
    }
}
