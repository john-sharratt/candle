//! Calibration as experience (`docs/calibration_experience.md`): each
//! section's best questions run as ordinary conversations, one round a turn,
//! and what their reasoning found and used is kept as experience records on
//! their turns' decode-end events.
//!
//! - [`run_mode`]: what a run changes of a live turn — the lead section, the
//!   round cap, the decode ended where the answer begins.
//! - [`placement`]: a run's read of a knowledge-base file, answered by placing
//!   its sections instead of writing its text.

pub mod placement;
pub mod run_mode;

pub use placement::{placed_read, PlacedRead};
pub use run_mode::RunMode;
