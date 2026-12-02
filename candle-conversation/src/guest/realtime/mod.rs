//! The realtime voice parasite (`docs/npcd_discord_voice.md` §6.2,
//! `docs/parasite_model.md` §9.5): the front end, the transcriber and the
//! codec stepping every 80 ms on a thread of their own, beside the engine's
//! waves.
//!
//! | File | Concern |
//! |---|---|
//! | [`host`] | the thread, its call slots, and the frames handed in and out |
//! | [`step`] | what the thread steps: a call's slots, as a trait |
//! | [`tokens`] | the two vocabularies a call's transport reads and writes |
//! | [`window`] | the step times its duty is read from |

pub mod host;
pub mod step;
#[cfg(test)]
mod tests_host;
// The vocabularies resolve through the hub, as a vision tower's pack does.
#[cfg(feature = "hub")]
pub mod tokens;
pub mod window;

pub use host::{VoiceHost, FRAME};
pub use step::CallStep;
#[cfg(feature = "hub")]
pub use tokens::VoiceTokens;

/// The models and the call a host steps, and a frame's measure, for the
/// transports that hand it frames.
pub use candle_transformers::models::voice::{
    VoiceCall, VoiceFrame, VoiceModels, FRAME_SAMPLES, SAMPLE_RATE,
};
