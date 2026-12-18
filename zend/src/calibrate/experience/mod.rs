//! Calibration as experience (`docs/calibration_experience.md`): each
//! section's best questions run as ordinary conversations, one round a turn,
//! and what their reasoning found and used is kept as experience records on
//! their turns' decode-end events.
//!
//! - [`run_mode`]: what a run changes of a live turn — the lead section, the
//!   round cap, the decode ended where the answer begins — and its stored
//!   form, so a run cut off is resumed as a run.
//! - [`placement`]: a run's read of a knowledge-base file, answered by placing
//!   its sections instead of writing its text.
//! - [`owed`]: which runs are owed — each ranked, grounded section's best
//!   question, under a run marker naming its cap and its calibration.
//! - [`conv`]: a run's conversation id, found from its marker.
//! - [`run_wake`]: what wakes the runs — a section ranked.
//! - [`phase`]: when the runs go — once the ingest has drained, and the phase
//!   is closed.
//! - [`progress`]: how far they have got, for the status and its bar.

pub mod conv;
pub mod owed;
pub mod phase;
pub mod placement;
pub mod progress;
pub mod run_mode;
pub mod run_wake;

pub use conv::{is_run, run_conv_id, run_conv_stem};
pub use owed::{lead_from, owed_runs, OwedRun, RUN_KEY};
pub use placement::{placed_read, PlacedRead};
pub use run_mode::{RunMode, RUN_MODE_KEY};
