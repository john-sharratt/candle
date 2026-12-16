//! The band the knowledge base is built at: its files' and folders' sections
//! sealed, and the calibration that asks what each section answers.
//!
//! **One band for both.** Calibration asks its questions of sections the ingest
//! sealed, so an ingest below it waits behind work that waits on it. Sealed at
//! `Low` beside calibration at `Normal`, the ingest of every file changed on
//! BlackWorld and WhiteWorld (2026-12-16) queued behind dozens of calibration
//! prefills of the files before it, while those prefills calibrated what was
//! already there.
//!
//! **`Normal`**: above the background, below a person — `High` and `Urgent`
//! are the bands of someone waiting on a turn.

use crate::projection::DecodePriority;

/// The band of all knowledge-base work: the ingest's seals and the
/// calibration of what they sealed.
pub const KNOWLEDGE_BAND: DecodePriority = DecodePriority::Normal;

#[cfg(test)]
mod tests {
    use super::*;

    /// The knowledge base is built at `Normal`: above the background, below a
    /// person.
    #[test]
    fn the_knowledge_base_is_built_at_normal() {
        assert_eq!(KNOWLEDGE_BAND, DecodePriority::Normal);
    }
}
