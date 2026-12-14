//! What a calibration run changes of a live turn
//! (`docs/calibration_experience.md` §2). Everything else of the turn —
//! projection, reprojection, reasoning windows, tools — runs as it does live.

use candle_conversation::files::Lead;

/// A turn's calibration run: the section its question was drafted from, which
/// leads the question's first reading, and the rounds the run is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunMode {
    /// Placed first at the question's first reading, held beside the question
    /// through the start of the reasoning (`candle_conversation::files::lead`).
    pub lead: Lead,
    /// The rounds the run is given: its question's prompt's `rounds:`
    /// (`calibrate::spec::CalibrateSpec::rounds_for`). A run that has not
    /// begun its answer by then stops.
    pub rounds: usize,
}
