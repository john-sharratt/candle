//! What a question's placement hands the knowledge base's working set
//! (`docs/provenance_selection_v2.md` §8, §9.10): every section of each placed
//! file, in the order the files were placed, each with its file and the kind
//! that holds it.
//!
//! A path the knowledge base holds in several versions is the version most
//! branches hold, as the mandatory files are read
//! ([`mandatory_records`]); a path it no longer holds, or that no kind holds,
//! hands nothing.
//!
//! [`Conversation::choose_files`] is the live first reading's choice: the
//! question through the three phases at the production [`Dials`], over the
//! knowledge base's content alone — no calibration question is locked beside
//! it (`docs/calibration_ranking.md` §8: they cost phase 1 more than half its
//! top-10 hits) — and the placed files' sections handed to the target's files
//! set.

use std::borrow::Borrow;
use std::time::Instant;

use super::dials::Dials;
use super::run::{Asked, CalibrationEntries, Captured, PhaseLaunches, SelectionTimings};
use crate::files::{mandatory_records, FileKey, FileRecord, SectionKey};
use crate::projection::files_kinds::kind_records;
use crate::projection::{Conversation, GroupId, GroupSchema, Schema, TimelineId};
use crate::provenance::sig_v2::lock_score::THETA;
use crate::provenance::sig_v2::lock_weights::LOCK_BETA;
use crate::provenance::sig_v2::SigParams;

/// What a first reading chose: the files placed, in placing order, the
/// sections handed to the set, and what the phases cost.
#[derive(Debug, Clone, Default)]
pub struct FilesChoice {
    pub files: Vec<String>,
    pub sections: usize,
    pub timings: SelectionTimings,
}

impl Conversation {
    /// Choose `target`'s knowledge base for the question `question` captured:
    /// the three phases over every file section, launched through
    /// `launches`, and the placed files' sections made the target's files
    /// set ([`crate::files::FilesSet::choose`]). A schema with no
    /// working-set kind, or a knowledge base with no signed section, chooses
    /// nothing.
    pub fn choose_files(
        &self,
        schema: &Schema,
        target: TimelineId,
        question: Captured,
        params: &SigParams,
        launches: &dyn PhaseLaunches,
    ) -> crate::Result<FilesChoice> {
        let kinds: Vec<&GroupSchema> = schema
            .layers
            .iter()
            .flat_map(|l| l.groups.iter())
            .filter(|g| g.is_working_set())
            .collect();
        let mut timings = SelectionTimings::default();
        let t = Instant::now();
        let pool = self.kb_pool(None);
        timings.pool_ms = t.elapsed().as_secs_f64() * 1e3;
        let files = match (kinds.is_empty(), pool.turns.is_empty()) {
            (false, false) => {
                let (dump, placements) = self.three_phases(
                    std::slice::from_ref(&question),
                    &[Asked {
                        id: "live".into(),
                        answers: Vec::new(),
                    }],
                    &pool,
                    &CalibrationEntries::default(),
                    &Dials::production(),
                    THETA,
                    LOCK_BETA,
                    params,
                    launches,
                    &mut timings,
                )?;
                placements
                    .first()
                    .map(|p| {
                        p.placed
                            .iter()
                            .map(|&f| dump.files[f as usize].clone())
                            .collect()
                    })
                    .unwrap_or_default()
            }
            _ => Vec::new(),
        };
        let records = self.files_records();
        let kind_of = |r: &FileRecord| {
            kinds
                .iter()
                .find(|k| !kind_records(k, &kinds, std::slice::from_ref(r)).is_empty())
                .map(|k| k.id)
        };
        let sections = chosen_sections(&files, &records, kind_of);
        self.update(|s| s.files_choose(target, &sections));
        Ok(FilesChoice {
            files,
            sections: sections.len(),
            timings,
        })
    }
}

/// One chosen section: its key, its file and the kind that holds it.
pub type ChosenSection = (SectionKey, FileKey, GroupId);

/// The sections of `placed`, files in placing order and each file's sections
/// in line order, read off `records`; `kind_of` names the kind a record is
/// held by.
pub fn chosen_sections<R: Borrow<FileRecord>>(
    placed: &[String],
    records: &[R],
    kind_of: impl Fn(&FileRecord) -> Option<GroupId>,
) -> Vec<ChosenSection> {
    let mut out = Vec::new();
    for path in placed {
        for record in mandatory_records(records, std::slice::from_ref(path)) {
            let Some(kind) = kind_of(record) else {
                continue;
            };
            let file = record.key();
            out.extend(record.section_keys().into_iter().map(|s| (s, file, kind)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::{ChunkRecord, FileUnit, LineSpan, MemberRef};
    use crate::persistence::content_hash::ContentHash;
    use crate::persistence::streams::ContentAddress;

    fn record(path: &str, blob: &str, branches: &[&str], sections: u32) -> FileRecord {
        FileRecord {
            content_key: format!("v1:{path}@{blob}"),
            path: path.into(),
            blob: blob.into(),
            unit: FileUnit::File,
            lines: sections * 10,
            lang: "rs".into(),
            branches: branches.iter().map(|b| b.to_string()).collect(),
            chunks: (0..sections)
                .map(|i| ChunkRecord {
                    lines: LineSpan {
                        first: i * 10 + 1,
                        last: i * 10 + 10,
                    },
                    member: MemberRef {
                        address: ContentAddress {
                            prefix_hash: ContentHash::ZERO,
                            section_hash: ContentHash::ZERO,
                        },
                        tokens: 100,
                    },
                })
                .collect(),
        }
    }

    /// **Placed files hand their sections in placing order**: b's two
    /// sections, then a's one; the version of a most branches hold; a path
    /// the base does not hold and a file no kind holds hand nothing.
    #[test]
    fn placed_files_hand_their_sections_in_order() {
        let a_old = record("candle/a.rs", "01", &["old"], 1);
        let a = record("candle/a.rs", "02", &["main", "dev"], 1);
        let b = record("candle/b.rs", "03", &["main"], 2);
        let doc = record("candle/c.md", "04", &["main"], 1);
        let records = vec![a_old, a.clone(), b.clone(), doc];
        let code = GroupId::from_raw(7).unwrap();
        let kind_of = |r: &FileRecord| r.path.ends_with(".rs").then_some(code);
        let placed: Vec<String> = [
            "candle/b.rs",
            "candle/gone.rs",
            "candle/a.rs",
            "candle/c.md",
        ]
        .map(String::from)
        .to_vec();
        assert_eq!(
            chosen_sections(&placed, &records, kind_of),
            vec![
                (b.section_key(0), b.key(), code),
                (b.section_key(1), b.key(), code),
                (a.section_key(0), a.key(), code),
            ]
        );
    }
}
