//! Selection learned from conversations (`docs/conversation_experience.md`):
//! which conversations teach, and whose lessons each one draws on.
//!
//! - [`sets`]: a calibration set's conversations, marked as they begin, their
//!   windows kept whole; and a conversation held to one set's lessons.
//! - [`drawing`]: the rule — a conversation draws on one set, or on what the
//!   person it works for may open.

pub mod drawing;
pub mod sets;

pub use drawing::{Drawing, Lessons, Rule, Source};
pub use sets::{set_name, ExperienceAsk, DRAWS_KEY, ENDED_KEY, SET_KEY};
