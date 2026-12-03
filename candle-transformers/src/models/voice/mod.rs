//! A voice call's 80 ms step: the person's audio in, the front end's audio
//! and words out, and what the person said heard (`docs/npcd_discord_voice.md`
//! §6).
//!
//! Each step, for every call slot:
//! 1. the person's 1920 samples (80 ms at 24 kHz) are encoded by the codec,
//!    streaming, to 32 codebooks;
//! 2. the front end (`moshi`) reads the leading eight with its own previous
//!    frame, chooses its text through the slot's forcing state and its eight
//!    codes, and the codec decodes its frame made whole at this step;
//! 3. the transcriber (`kyutai_stt`) reads all 32 and writes its next word
//!    piece and its end-of-turn probability.
//!
//! One encode, two readers. The models step every slot together, each at its
//! own position; a slot is taken and reset alone.
//!
//! | File | Concern |
//! |---|---|
//! | [`models`] | the three models |
//! | `load` | the three read from their pinned packs |
//! | [`call`] | the slots and their step |

pub mod call;
#[cfg(all(feature = "cuda", any(test, feature = "hub")))]
mod load;
pub mod models;
#[cfg(all(test, feature = "cuda"))]
mod tests_speech;

pub use call::{VoiceCall, VoiceFrame, FRAME_SAMPLES, SAMPLE_RATE};
pub use models::VoiceModels;
