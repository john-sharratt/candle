//! What stored conversations teach selection (`docs/conversation_experience.md`).
//!
//! - [`reading`]: where a slot's reasoning stands — the sections it reads
//!   hardest, which a record keeps.
//! - [`steps`]: every recorded window of the conversations that teach, and the
//!   walk through them that finds candidates phase 1 misses.

pub mod reading;
pub mod steps;

pub use reading::{reading_of, READING};
pub use steps::{Drawn, Learned, StoredSteps, FOUND, WALK};
