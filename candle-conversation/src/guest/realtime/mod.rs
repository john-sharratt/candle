//! The realtime voice parasite (`docs/npcd_discord_voice.md` §6.2,
//! `docs/parasite_model.md` §9.5): the front end, the transcriber and the
//! codec stepping every 80 ms on a thread of their own, beside the engine's
//! waves.
//!
//! | File | Concern |
//! |---|---|
//! | [`host`] | the thread, its call slots, and the frames handed in and out |
//! | [`step`] | what the thread steps: a call's slots, as a trait |
//! | [`window`] | the step times its duty is read from |

pub mod host;
pub mod step;
#[cfg(test)]
mod tests_host;
pub mod window;

pub use host::{VoiceHost, FRAME};
pub use step::CallStep;
