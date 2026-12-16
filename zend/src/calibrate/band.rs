//! The band every part of a calibration decodes and prefills at: its drafts,
//! its questions' thinking, its seals and its runs alike.
//!
//! **Not `Urgent`.** That is the band of a person waiting on a turn, and
//! beside it every background prefill is throttled to one layer a window.
//! The runs once took it by default, as dialogue-layer conversations: on
//! WhiteWorld (2026-12-15) ~18 of them decoded `Urgent` with ~390k-token
//! projections, and every calibration draft behind them crawled until its
//! wait gave it up.
//!
//! **Not `Low`.** A calibration's parts wait on one another — a file's draft,
//! then its thinking, then its seal — so one part starved by the band beside
//! it holds the rest of the file, and the drafts at `Low` held their stores
//! and the arena frontier while they crawled.
//!
//! One band for all of it, so no part of a calibration outranks another —
//! and the knowledge base's own (`KNOWLEDGE_BAND`), so calibration never
//! outranks the ingest that seals what it calibrates.

use candle_conversation::files::KNOWLEDGE_BAND;
use candle_conversation::projection::DecodePriority;

/// The band of all calibration work: the knowledge base's.
pub const CALIBRATION_BAND: DecodePriority = KNOWLEDGE_BAND;

/// Whether a run's conversation must be told its band: its recorded band,
/// `recorded`, is not [`CALIBRATION_BAND`]'s name. A run begun before its band
/// was recorded, or recorded at another, is told before its next round.
pub fn needs_band(recorded: Option<&str>) -> bool {
    recorded != Some(CALIBRATION_BAND.name())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Calibration is `Normal`: above the background and below a person.
    #[test]
    fn calibration_decodes_at_normal() {
        assert_eq!(CALIBRATION_BAND, DecodePriority::Normal);
        assert_eq!(CALIBRATION_BAND.name(), "normal");
    }

    /// A run with no band, or the dialogue's `urgent`, is told; one already at
    /// `normal` is not written again.
    #[test]
    fn a_run_is_told_its_band_only_when_it_differs() {
        assert!(needs_band(None));
        assert!(needs_band(Some("urgent")));
        assert!(needs_band(Some("low")));
        assert!(!needs_band(Some("normal")));
    }
}
