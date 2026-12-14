//! A calibration run's lead section (`docs/calibration_experience.md` §2): the
//! section the run's question was drafted from, forced in at the top of the
//! knowledge base's range at the question's first reading and held there,
//! locked beside the question, through the start of the reasoning — then an
//! ordinary section, reordered, unlocked and evicted as any other is.
//!
//! It is neither a pin nor a mandatory file: a pin keeps its sections for good
//! (`FilesPin::Only`), and a mandatory section cannot be pushed out of a full
//! range. The lead is only where the range starts.

use std::iter::once;

use super::key::{FileKey, SectionKey};
use crate::projection::GroupId;

/// The decoded tokens of a turn the lead is held through: past them it is
/// released to the range's ordinary order (`docs/calibration_experience.md`
/// §2). The early reasoning window (`reasoning_widen::EARLY_REASONING`, 64)
/// falls inside the hold.
pub const LEAD_HOLD_TOKENS: usize = 128;

/// The section a run leads with: its section, its file and the kind it is
/// placed through. A files set holds one while it is held
/// ([`super::FilesSet::lead`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lead {
    pub section: SectionKey,
    pub file: FileKey,
    pub kind: GroupId,
}

impl Lead {
    /// The first reading's choice with the lead first: `chosen`, best first,
    /// led by the lead's section, which the choice keeps no second place for.
    pub fn ahead_of(
        &self,
        chosen: &[(SectionKey, FileKey, GroupId)],
    ) -> Vec<(SectionKey, FileKey, GroupId)> {
        once((self.section, self.file, self.kind))
            .chain(
                chosen
                    .iter()
                    .copied()
                    .filter(|&(s, _, _)| s != self.section),
            )
            .collect()
    }
}

/// The hit momentum that seats the lead beside the question: above the highest
/// the first reading rated, by one, so the opening's order puts it at the top
/// whatever the index read of it; the band's middle when nothing was rated.
pub fn seat_score(highest: Option<f32>) -> f32 {
    highest.map_or(500.0, |h| h + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind() -> GroupId {
        GroupId::from_raw(1).unwrap()
    }

    /// **The lead goes first, once**: ahead of the choice, its own place in
    /// the choice dropped; a choice without it keeps its order behind it.
    #[test]
    fn the_lead_goes_first_once() {
        let lead = Lead {
            section: SectionKey(5),
            file: FileKey(50),
            kind: kind(),
        };
        let chosen = vec![
            (SectionKey(1), FileKey(10), kind()),
            (SectionKey(5), FileKey(50), kind()),
            (SectionKey(2), FileKey(20), kind()),
        ];
        let keys: Vec<u64> = lead.ahead_of(&chosen).iter().map(|(s, _, _)| s.0).collect();
        assert_eq!(keys, vec![5, 1, 2]);
        let keys: Vec<u64> = lead
            .ahead_of(&chosen[..1])
            .iter()
            .map(|(s, _, _)| s.0)
            .collect();
        assert_eq!(keys, vec![5, 1]);
        assert_eq!(lead.ahead_of(&[]).len(), 1);
    }

    /// **Seated one above the highest rated**, the band's middle when nothing
    /// was rated.
    #[test]
    fn the_lead_is_seated_above_the_highest() {
        assert_eq!(seat_score(Some(812.0)), 813.0);
        assert_eq!(seat_score(None), 500.0);
    }
}
