//! The front end whole: the temporal transformer and the depth transformer it
//! feeds, over one stream of frames.

use candle::{Result, Tensor};
use candle_nn::VarBuilder;

use super::config::Config;
use super::depth::Depth;
use super::temporal::Temporal;
use super::transformer::TransformerCache;

#[derive(Debug, Clone)]
pub struct Moshi {
    cfg: Config,
    temporal: Temporal,
    depth: Depth,
}

/// One frame's outputs: its text logits and every codebook's.
#[derive(Debug, Clone)]
pub struct FrameLogits {
    /// `[text_card]`.
    pub text: Tensor,
    /// `depth_steps` of `[audio_card]`.
    pub audio: Vec<Tensor>,
}

impl Moshi {
    pub fn load(cfg: Config, vb: VarBuilder) -> Result<Self> {
        let temporal = Temporal::load(&cfg, vb.clone())?;
        let depth = Depth::load(&cfg, vb)?;
        Ok(Self {
            cfg,
            temporal,
            depth,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn new_cache(&self) -> TransformerCache {
        self.temporal.new_cache()
    }

    /// Step one frame with every token given: the temporal transformer reads
    /// `input` (the frame's tokens, text first), and the depth transformer is
    /// fed `targets` (the tokens the frame produces, text first) as each step's
    /// previous token — the reference's teacher-forced scoring.
    pub fn step_forced(
        &self,
        input: &[Option<u32>],
        targets: &[u32],
        cache: &mut TransformerCache,
    ) -> Result<FrameLogits> {
        let (hidden, text) = self.temporal.step(input, cache)?;
        let audio = self.depth.forced(&hidden, targets[0], &targets[1..])?;
        Ok(FrameLogits { text, audio })
    }

    /// The temporal transformer's output for one frame, for locating a
    /// divergence: `[1, 1, d]`.
    pub fn temporal_step(
        &self,
        input: &[Option<u32>],
        cache: &mut TransformerCache,
    ) -> Result<Tensor> {
        Ok(self.temporal.step(input, cache)?.0)
    }
}
