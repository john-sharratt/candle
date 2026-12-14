//! The experience table (`docs/calibration_experience.md` §4): from each
//! section a record's reasoning stood on, to the sections that same reasoning
//! went on to use, counted over every record folded in.
//!
//! A reprojection looks the table up by the sections its slot reads hardest
//! now and proposes what reasoning standing there used next. Each target's
//! weight is its count damped by how many records point to it, so a section
//! every reasoning ends up at — a shared header, a central type — does not
//! crowd out the one this reasoning needs, as the ranking sinks a page every
//! file's questions hit (`calibration_ranking.md` §3.3).
//!
//! Built on persistent maps, so a snapshot is a pointer copy: each wave of
//! calibration runs reads the table the waves before it built (§3).

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use super::super::{FileKey, SectionKey};
use super::cases::RecordCases;
use crate::projection::{ExperienceRecord, GroupId};
use crate::substrate::pcoll::{PMap, PSet};

/// The most sections a lookup proposes.
pub const PROPOSED: usize = 16;

/// What a proposed section is placed as, and the path its reader is asked
/// about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    pub file: FileKey,
    pub kind: GroupId,
    pub path: Arc<str>,
}

/// The table: edges `from → to`, each a count of records, and the stored
/// reasoning windows a live window is matched against ([`RecordCases`]).
#[derive(Debug, Clone, Default)]
pub struct ExperienceTable {
    pub(crate) cases: Arc<RecordCases>,
    edges: PMap<SectionKey, PMap<SectionKey, u32>>,
    /// Records pointing to each target.
    pointers: PMap<SectionKey, u32>,
    /// Each target as the knowledge base held it when it was folded in.
    targets: PMap<SectionKey, Target>,
    /// The turns whose records are folded in, by their stream.
    folded: PSet<u64>,
    records: u64,
}

impl ExperienceTable {
    /// Records folded in.
    pub fn records(&self) -> u64 {
        self.records
    }

    /// Records pointing to `section`.
    pub fn pointers(&self, section: SectionKey) -> u32 {
        self.pointers.get(&section).copied().unwrap_or(0)
    }

    /// `section` as the knowledge base held it when a record pointed to it.
    pub fn target(&self, section: SectionKey) -> Option<&Target> {
        self.targets.get(&section)
    }

    /// The stored reasoning windows a live window is matched against.
    pub fn cases(&self) -> &RecordCases {
        &self.cases
    }

    /// Whether the turn of `stream` is folded in.
    pub fn has_folded(&self, stream: u64) -> bool {
        self.folded.contains(&stream)
    }

    /// The turn of `stream` is folded in, its records or none.
    pub fn mark_folded(&mut self, stream: u64) {
        self.folded.insert(stream);
    }

    /// Fold `record` in: from each section of its reading to each hit it used
    /// that its reading did not hold, every target resolved by `target_of`. A
    /// record that stood nowhere, used nothing new, or used only sections the
    /// knowledge base no longer holds teaches nothing.
    pub fn fold(
        &mut self,
        record: &ExperienceRecord,
        target_of: impl Fn(SectionKey) -> Option<Target>,
    ) {
        let reading: Vec<SectionKey> = record.reading.iter().map(|&k| SectionKey(k)).collect();
        if reading.is_empty() {
            return;
        }
        let mut used: Vec<(SectionKey, Target)> = Vec::new();
        for hit in record.hits.iter().filter(|h| h.used) {
            let to = SectionKey(hit.section);
            if reading.contains(&to) || used.iter().any(|(s, _)| *s == to) {
                continue;
            }
            if let Some(target) = target_of(to) {
                used.push((to, target));
            }
        }
        if used.is_empty() {
            return;
        }
        for (to, target) in &used {
            *self.pointers.entry(*to).or_insert(0) += 1;
            self.targets.insert(*to, target.clone());
        }
        for from in &reading {
            let row = self.edges.entry(*from).or_default();
            for (to, _) in &used {
                *row.entry(*to).or_insert(0) += 1;
            }
        }
        self.records += 1;
    }

    /// What reasoning standing on `reading` — each section with its share —
    /// went on to use, best first, at most `cap`, skipping every section
    /// `holds` says is held already. Each target scores the sum over the
    /// reading of its share times its count, over the square root of the
    /// records pointing to it.
    pub fn propose(
        &self,
        reading: &[(SectionKey, f32)],
        holds: impl Fn(SectionKey) -> bool,
        cap: usize,
    ) -> Vec<(SectionKey, Target, f32)> {
        let mut scores: HashMap<SectionKey, f32> = HashMap::new();
        for &(from, share) in reading {
            let Some(row) = self.edges.get(&from) else {
                continue;
            };
            for (&to, &count) in row {
                if holds(to) {
                    continue;
                }
                let pointers = self.pointers.get(&to).copied().unwrap_or(count).max(1);
                *scores.entry(to).or_insert(0.0) += share * count as f32 / (pointers as f32).sqrt();
            }
        }
        let mut ranked: Vec<(SectionKey, f32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        ranked
            .into_iter()
            .filter_map(|(to, score)| Some((to, self.targets.get(&to)?.clone(), score)))
            .take(cap)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{ExperienceHit, ExperienceKind, SpanPart, WindowSpan};

    fn target(k: SectionKey) -> Option<Target> {
        Some(Target {
            file: FileKey(k.0 * 10),
            kind: GroupId::from_raw(1).unwrap(),
            path: Arc::from(format!("f{}.rs", k.0)),
        })
    }

    fn record(reading: &[u64], hits: &[(u64, bool)]) -> ExperienceRecord {
        ExperienceRecord {
            kind: ExperienceKind::Thinking,
            window: WindowSpan {
                part: SpanPart::Decoded,
                start: 0,
                end: 64,
            },
            reading: reading.to_vec(),
            hits: hits
                .iter()
                .map(|&(section, used)| ExperienceHit {
                    section,
                    score: 0.5,
                    used,
                })
                .collect(),
        }
    }

    fn keys(p: &[(SectionKey, Target, f32)]) -> Vec<u64> {
        p.iter().map(|(s, _, _)| s.0).collect()
    }

    /// **A record goes from where it stood to what it used next**: unused
    /// hits, hits its reading held and targets no longer held teach nothing,
    /// and a record that stood nowhere is not counted.
    #[test]
    fn a_record_goes_from_its_reading_to_what_it_used() {
        let mut t = ExperienceTable::default();
        t.fold(
            &record(&[1], &[(2, true), (3, false), (1, true), (9, true)]),
            |k| (k != SectionKey(9)).then(|| target(k)).flatten(),
        );
        t.fold(&record(&[], &[(4, true)]), target);
        t.fold(&record(&[1], &[(5, false)]), target);
        assert_eq!(t.records(), 1);
        let p = t.propose(&[(SectionKey(1), 1.0)], |_| false, PROPOSED);
        assert_eq!(keys(&p), vec![2]);
        assert_eq!(p[0].1, target(SectionKey(2)).unwrap());
        assert_eq!(p[0].2, 1.0);
    }

    /// **A section every reasoning reaches is damped**: two records from 1 to
    /// the shared 2 and one to 3 rank 2 first by its count, but 2's
    /// fifty-fold use from elsewhere sinks it below 3.
    #[test]
    fn a_section_every_reasoning_reaches_is_damped() {
        let mut t = ExperienceTable::default();
        t.fold(&record(&[1], &[(2, true)]), target);
        t.fold(&record(&[1], &[(2, true)]), target);
        t.fold(&record(&[1], &[(3, true)]), target);
        let reading = [(SectionKey(1), 1.0)];
        assert_eq!(keys(&t.propose(&reading, |_| false, PROPOSED)), vec![2, 3]);
        for _ in 0..50 {
            t.fold(&record(&[7], &[(2, true)]), target);
        }
        assert_eq!(keys(&t.propose(&reading, |_| false, PROPOSED)), vec![3, 2]);
    }

    /// **A lookup sums over its reading by share, skips what is held, and is
    /// capped.**
    #[test]
    fn a_lookup_sums_by_share_skips_the_held_and_is_capped() {
        let mut t = ExperienceTable::default();
        t.fold(&record(&[1], &[(10, true)]), target);
        t.fold(&record(&[2], &[(11, true)]), target);
        t.fold(&record(&[2], &[(12, true)]), target);
        let reading = [(SectionKey(1), 0.25), (SectionKey(2), 0.75)];
        assert_eq!(
            keys(&t.propose(&reading, |_| false, PROPOSED)),
            vec![11, 12, 10]
        );
        assert_eq!(
            keys(&t.propose(&reading, |s| s == SectionKey(11), PROPOSED)),
            vec![12, 10]
        );
        assert_eq!(keys(&t.propose(&reading, |_| false, 1)), vec![11]);
        assert!(t
            .propose(&[(SectionKey(99), 1.0)], |_| false, PROPOSED)
            .is_empty());
    }

    /// **A snapshot is unchanged by what is folded after it.**
    #[test]
    fn a_snapshot_stands_while_the_table_grows() {
        let mut t = ExperienceTable::default();
        t.fold(&record(&[1], &[(2, true)]), target);
        t.mark_folded(77);
        let snapshot = t.clone();
        t.fold(&record(&[1], &[(3, true)]), target);
        t.mark_folded(78);
        assert_eq!(snapshot.records(), 1);
        assert!(snapshot.has_folded(77) && !snapshot.has_folded(78));
        assert_eq!(
            keys(&snapshot.propose(&[(SectionKey(1), 1.0)], |_| false, PROPOSED)),
            vec![2]
        );
        assert_eq!(t.records(), 2);
    }
}
