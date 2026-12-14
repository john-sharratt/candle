//! What a calibration run changes of a live turn
//! (`docs/calibration_experience.md` §2). Everything else of the turn —
//! projection, reprojection, reasoning windows, tools — runs as it does live.
//!
//! A run's mode is kept on its conversation ([`RUN_MODE_KEY`]) with its
//! question's resume entry, so a run a restart or a leaving member cut off is
//! resumed as a run — capped, ending where its answer begins — and not as a
//! chat turn.

use candle_conversation::files::{FileKey, Lead, SectionKey};
use candle_conversation::projection::GroupId;

/// Metadata key a run's conversation carries: its [`RunMode`], as
/// [`RunMode::value`] writes it.
pub const RUN_MODE_KEY: &str = "experience_mode";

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

impl RunMode {
    /// The value [`RUN_MODE_KEY`] keeps: the lead's section, file and kind,
    /// then the round cap.
    pub fn value(&self) -> String {
        format!(
            "{} {} {} {}",
            self.lead.section.0,
            self.lead.file.0,
            self.lead.kind.raw(),
            self.rounds
        )
    }

    /// The mode a [`RUN_MODE_KEY`] value holds; `None` for one that is not a
    /// mode, the retracted empty value among them.
    pub fn of_value(value: &str) -> Option<Self> {
        let mut parts = value.split(' ');
        let section = SectionKey(parts.next()?.parse().ok()?);
        let file = FileKey(parts.next()?.parse().ok()?);
        let kind = GroupId::from_raw(parts.next()?.parse().ok()?)?;
        let rounds = parts.next()?.parse().ok()?;
        if parts.next().is_some() {
            return None;
        }
        Some(RunMode {
            lead: Lead {
                section,
                file,
                kind,
            },
            rounds,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A run's mode reads back from its value as it was written**; a value
    /// that is not one — empty, short, long, a zero kind — reads as none.
    #[test]
    fn a_runs_mode_reads_back_from_its_value() {
        let mode = RunMode {
            lead: Lead {
                section: SectionKey(9_007_199_254_740_993),
                file: FileKey(42),
                kind: GroupId::from_raw(7).unwrap(),
            },
            rounds: 10,
        };
        assert_eq!(mode.value(), "9007199254740993 42 7 10");
        assert_eq!(RunMode::of_value(&mode.value()), Some(mode));
        assert_eq!(RunMode::of_value(""), None);
        assert_eq!(RunMode::of_value("1 2 3"), None);
        assert_eq!(RunMode::of_value("1 2 3 4 5"), None);
        assert_eq!(RunMode::of_value("1 2 0 4"), None);
    }
}
