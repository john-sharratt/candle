//! Where a slot's reasoning stands: the sections it reads hardest, which an
//! experience record keeps as its `reading` and a reprojection looks up the
//! experience table by (`docs/calibration_experience.md` §2.1, §4).

use super::super::set::FilesSet;
use super::super::SectionKey;

/// The sections a reading names.
pub const READING: usize = 4;

/// The sections `set` reads hardest now, hardest first: a held lead, which
/// stands beside the question, then the placed sections by hit momentum. At
/// a question's first reading nothing has been read yet, and a run's lead is
/// its whole reading.
pub fn reading_of(set: &FilesSet) -> Vec<SectionKey> {
    let mut out: Vec<SectionKey> = set.held_lead().into_iter().collect();
    let mut placed = set.placed_momenta();
    placed.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    for (section, _) in placed {
        if out.len() >= READING {
            break;
        }
        if !out.contains(&section) {
            out.push(section);
        }
    }
    out
}

/// [`reading_of`] with each section's share of the reading: its hit momentum
/// over the reading's, a held lead standing at the reading's top.
pub fn weighted_reading(set: &FilesSet) -> Vec<(SectionKey, f32)> {
    let reading = reading_of(set);
    let momenta: Vec<f32> = reading
        .iter()
        .map(|&s| set.order_score(s).unwrap_or(0.0).max(0.0))
        .collect();
    let total: f32 = momenta.iter().sum();
    if total <= 0.0 {
        let even = 1.0 / reading.len().max(1) as f32;
        return reading.into_iter().map(|s| (s, even)).collect();
    }
    reading
        .into_iter()
        .zip(momenta)
        .map(|(s, m)| (s, m / total))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::files::lead::Lead;
    use crate::files::scope::{Candidate, RangeScope};
    use crate::files::FileKey;
    use crate::projection::GroupId;

    fn kind() -> GroupId {
        GroupId::from_raw(1).unwrap()
    }

    fn placed(keys: &[u64]) -> FilesSet {
        let mut scope = RangeScope::new(1000);
        for &k in keys {
            scope.enter(Candidate::alone(SectionKey(k), 10), false);
        }
        let mut set = FilesSet::default();
        set.set_scope(scope);
        set
    }

    /// **The reading is the hardest-read placed sections, hardest first, at
    /// most four**; nothing read reads as nothing.
    #[test]
    fn the_reading_is_the_hardest_read() {
        let mut set = placed(&[1, 2, 3, 4, 5, 6]);
        assert!(reading_of(&set).is_empty());
        set.observe_hits(&HashMap::from([
            (SectionKey(1), 10.0),
            (SectionKey(2), 90.0),
            (SectionKey(3), 50.0),
            (SectionKey(4), 70.0),
            (SectionKey(5), 20.0),
        ]));
        assert_eq!(
            reading_of(&set),
            vec![SectionKey(2), SectionKey(4), SectionKey(3), SectionKey(5)]
        );
        let shares = weighted_reading(&set);
        assert_eq!(shares.len(), 4);
        assert_eq!(shares[0], (SectionKey(2), 90.0 / 230.0));
    }

    /// **A held lead is the reading's first**, and alone at the first reading.
    #[test]
    fn a_held_lead_reads_first() {
        let mut set = placed(&[1, 2]);
        set.set_lead(Lead {
            section: SectionKey(9),
            file: FileKey(9),
            kind: kind(),
        });
        assert_eq!(reading_of(&set), vec![SectionKey(9)]);
        assert_eq!(weighted_reading(&set), vec![(SectionKey(9), 1.0)]);
        set.observe_hits(&HashMap::from([(SectionKey(2), 40.0)]));
        assert_eq!(reading_of(&set), vec![SectionKey(9), SectionKey(2)]);
    }
}
