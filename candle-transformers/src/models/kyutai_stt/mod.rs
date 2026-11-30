//! The voice parasite's transcriber: Kyutai STT 1B (`kyutai/stt-1b-en_fr`),
//! `docs/npcd_discord_voice.md` §6.1.
//!
//! A delayed-streams model on Mimi's codes: each 80 ms frame it reads the
//! person's 32 codebooks and its own previous word piece, and writes the next
//! — the words about half a second behind the speech, with word boundaries
//! and an end-of-turn signal from four small extra heads. Its transformer is
//! the front end's temporal one (`moshi::temporal`), smaller; nothing of it is
//! written again here.
//!
//! | File | Concern |
//! |---|---|
//! | [`source`] | the pinned pack and its 8k vocabulary |
//! | [`model`] | the transformer and its extra heads, one frame a step |
//! | [`transcribe`] | Kyutai's decoding loop: codes in, word pieces out |
//! | [`score`] | a transcript against what was said: the word error rate |

pub mod model;
pub mod score;
pub mod source;
#[cfg(all(test, feature = "cuda"))]
pub(crate) mod tests_speech;
pub mod transcribe;

pub use model::{Stt, SttStep};
pub use source::KYUTAI_STT;
pub use transcribe::{Transcript, END_OF_TURN_HEAD};
