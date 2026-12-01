//! What the parasite's thread steps: a call's slots, as a trait, so the
//! thread's ordering — lockstep with the transport, parking, waking — is
//! tested without a model, as the guest drain is behind `EngineRoom`.

use candle::Result;
use candle_transformers::models::moshi::forcing::TextForcing;
use candle_transformers::models::voice::{VoiceCall, VoiceFrame};

/// Call slots stepped together.
pub trait CallStep: Send + 'static {
    fn slots(&self) -> usize;
    /// Take `slot` for a new call.
    fn reset_slot(&mut self, slot: usize) -> Result<()>;
    /// Step every slot one frame: `audio[s]` is slot `s`'s frame.
    fn step(&mut self, audio: &[Vec<f32>]) -> Result<Vec<VoiceFrame>>;
    /// The forcing state of `slot`.
    fn forcing(&mut self, slot: usize) -> &mut TextForcing;
}

impl CallStep for VoiceCall {
    fn slots(&self) -> usize {
        VoiceCall::slots(self)
    }

    fn reset_slot(&mut self, slot: usize) -> Result<()> {
        VoiceCall::reset_slot(self, slot)
    }

    fn step(&mut self, audio: &[Vec<f32>]) -> Result<Vec<VoiceFrame>> {
        VoiceCall::step(self, audio)
    }

    fn forcing(&mut self, slot: usize) -> &mut TextForcing {
        VoiceCall::forcing(self, slot)
    }
}
