//! What a question's placement hands the knowledge base's working set
//! (`docs/provenance_selection_v2.md` §8, §9.10): the placed sections of each
//! placed file — every one of a file placed whole, the best that fit of one
//! placed in part — files in the order they were placed and each file's
//! sections in line order, each with its file and the kind that holds it.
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
//! set. Only the files the target's reader reads are pooled
//! (`files::reader`): the memory's journals are their groups' and people's, and
//! a target no reader was installed for is chosen nothing.
//!
//! [`Conversation::widen_files`] runs a window of the question's reasoning the
//! same way and joins what it places to the set beside the first reading's
//! choice (`docs/provenance_selection_v2.md` §3.1).

use std::borrow::Borrow;
use std::collections::{BTreeSet, HashSet};
use std::time::Instant;

use super::dials::Dials;
use super::place::file_sections;
use super::run::{Asked, CalibrationEntries, Captured, PhaseLaunches, Reshape, SelectionTimings};
use crate::files::names::chunk_name;
use crate::files::{mandatory_records, FileKey, FileRecord, FilesReader, SectionKey};
use crate::projection::files_kinds::kind_records;
use crate::projection::{Conversation, GroupId, GroupSchema, Schema, TimelineId};
use crate::provenance::sig_v2::lock_score::THETA;
use crate::provenance::sig_v2::lock_weights::LOCK_BETA;
use crate::provenance::sig_v2::SigParams;

/// The most ranked sections a choice reports: what a calibration run's
/// record keeps as its hits (`docs/calibration_experience.md` §2.1).
pub const RANKED_HITS: usize = 16;

/// What a first reading chose: the files placed, in placing order, the
/// sections handed to the set, and what the phases cost.
#[derive(Debug, Clone, Default)]
pub struct FilesChoice {
    pub files: Vec<String>,
    pub sections: usize,
    pub timings: SelectionTimings,
    /// The [`RANKED_HITS`] best sections phase 3 scored, with their forward
    /// scores: placed files first, in placing order, each file's best first.
    pub ranked: Vec<(SectionKey, f32)>,
    /// The placed sections of the files stored conversations found
    /// (`docs/conversation_experience.md` §8).
    pub found: Vec<SectionKey>,
}

/// What a reasoning window chose: [`FilesChoice`] and the sections of it
/// that joined the files set, which held none of them before.
#[derive(Debug, Clone, Default)]
pub struct FilesWidening {
    pub choice: FilesChoice,
    pub joined: Vec<SectionKey>,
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
        let (choice, sections) =
            self.three_phase_choice(schema, target, question, params, launches)?;
        self.update(|s| {
            s.files_choose(target, &sections);
            s.files_note_experience(target, &choice.found);
        });
        Ok(choice)
    }

    /// Widen `target`'s knowledge base by a window of its question's
    /// reasoning (`docs/provenance_selection_v2.md` §3.1): `window` —
    /// [`Captured::reasoning`] — through the three phases as
    /// [`Self::choose_files`] runs its question, and the placed files'
    /// sections the set does not hold joined to it
    /// ([`crate::files::FilesSet::widen`]).
    pub fn widen_files(
        &self,
        schema: &Schema,
        target: TimelineId,
        window: Captured,
        params: &SigParams,
        launches: &dyn PhaseLaunches,
    ) -> crate::Result<FilesWidening> {
        let (choice, sections) =
            self.three_phase_choice(schema, target, window, params, launches)?;
        let mut joined = Vec::new();
        self.update(|s| {
            joined = s.files_widen(target, &sections);
            s.files_note_experience(target, &choice.found);
        });
        Ok(FilesWidening { choice, joined })
    }

    /// The files `target`'s range holds a section of.
    fn standing_files(&self, target: TimelineId) -> HashSet<String> {
        let keys: HashSet<SectionKey> = self
            .read()
            .files_set_of(target)
            .map(|set| set.standing().into_iter().map(|(k, _)| k).collect())
            .unwrap_or_default();
        if keys.is_empty() {
            return HashSet::new();
        }
        self.files_records()
            .iter()
            .filter(|r| r.section_keys().iter().any(|k| keys.contains(k)))
            .map(|r| r.path.clone())
            .collect()
    }

    /// The three phases over every file section `target`'s reader reads, for
    /// `question`: what was placed, and the placed files' sections.
    fn three_phase_choice(
        &self,
        schema: &Schema,
        target: TimelineId,
        question: Captured,
        params: &SigParams,
        launches: &dyn PhaseLaunches,
    ) -> crate::Result<(FilesChoice, Vec<ChosenSection>)> {
        let kinds = working_set_kinds(schema);
        let mut timings = SelectionTimings::default();
        let t = Instant::now();
        let mut pool = self.kb_pool(None);
        let reader = self.read().files_reader(target);
        if reader.is_none() {
            tracing::warn!(
                target: "candle_conversation::files",
                target_timeline = target.raw(),
                "no reader was installed for this conversation: its knowledge base is chosen empty"
            );
        }
        pool.retain_files(|path| readable(reader.as_deref(), path));
        timings.pool_ms = t.elapsed().as_secs_f64() * 1e3;
        // The conversations it may draw on, and what stands in its range already.
        let steps = self.stored_steps();
        let drawn = steps
            .drawn(|source| reader.as_deref().is_some_and(|r| r.draws_on(source)))
            .map(|d| d.beside(self.standing_files(target)));
        let mut found_files: BTreeSet<String> = BTreeSet::new();
        // The best sections phase 3 scored, by path and member name, with
        // their scores: a run's record's hits.
        let mut ranked_named: Vec<(String, String, f32)> = Vec::new();
        let files = match (kinds.is_empty(), pool.turns.is_empty()) {
            (false, false) => {
                let (dump, placements) = self.three_phases(
                    std::slice::from_ref(&question),
                    &[Asked {
                        id: "live".into(),
                        ..Asked::default()
                    }],
                    &pool,
                    &CalibrationEntries::default(),
                    &Dials::production(),
                    THETA,
                    LOCK_BETA,
                    params,
                    launches,
                    drawn.as_ref().map(|d| d as &dyn Reshape),
                    &mut timings,
                )?;
                let pool_sections = file_sections(&dump);
                found_files.extend(
                    placements
                        .iter()
                        .flat_map(|p| &p.spared)
                        .map(|&f| dump.files[f as usize].clone()),
                );
                if let Some(p) = placements.first() {
                    ranked_named = p
                        .ranked
                        .iter()
                        .take(RANKED_HITS)
                        .map(|&(s, score)| {
                            let file = dump.sections[s as usize].file as usize;
                            (
                                dump.files[file].clone(),
                                pool.names[s as usize].clone(),
                                score,
                            )
                        })
                        .collect();
                }
                placements
                    .first()
                    .map(|p| {
                        p.placed
                            .iter()
                            .zip(&p.sections)
                            .map(|(&f, placed)| {
                                let part = if placed.len() == pool_sections[f as usize].len() {
                                    Part::Whole
                                } else {
                                    Part::Sections(
                                        placed
                                            .iter()
                                            .map(|&s| pool.names[s as usize].clone())
                                            .collect(),
                                    )
                                };
                                (dump.files[f as usize].clone(), part)
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            }
            _ => Vec::new(),
        };
        let records = self.files_records();
        let sections = chosen_sections(&files, &records, |r| holding_kind(&kinds, r));
        let found_keys: BTreeSet<FileKey> = records
            .iter()
            .filter(|r| found_files.contains(&r.path))
            .map(|r| r.key())
            .collect();
        Ok((
            FilesChoice {
                files: files.into_iter().map(|(path, _)| path).collect(),
                sections: sections.len(),
                timings,
                ranked: ranked_keys(&ranked_named, &records),
                found: sections
                    .iter()
                    .filter(|(_, file, _)| found_keys.contains(file))
                    .map(|&(section, _, _)| section)
                    .collect(),
            },
            sections,
        ))
    }
}

/// `ranked`'s sections — each a path, a member name ([`chunk_name`]) and a
/// score — as section keys, read off `records` as [`chosen_sections`] reads
/// them; a section `records` no longer holds is left out.
pub fn ranked_keys<R: Borrow<FileRecord>>(
    ranked: &[(String, String, f32)],
    records: &[R],
) -> Vec<(SectionKey, f32)> {
    ranked
        .iter()
        .filter_map(|(path, name, score)| {
            mandatory_records(records, std::slice::from_ref(path))
                .into_iter()
                .find_map(|record| {
                    (0..record.chunks.len())
                        .find(|&i| {
                            chunk_name(&record.path, &record.blob, record.chunks[i].lines) == *name
                        })
                        .map(|i| (record.section_key(i), *score))
                })
        })
        .collect()
}

/// The working-set kinds of `schema`: the groups the knowledge base's files
/// are placed through.
pub(crate) fn working_set_kinds(schema: &Schema) -> Vec<&GroupSchema> {
    schema
        .layers
        .iter()
        .flat_map(|l| l.groups.iter())
        .filter(|g| g.is_working_set())
        .collect()
}

/// The kind of `kinds` that holds `record`, if any.
pub(crate) fn holding_kind(kinds: &[&GroupSchema], record: &FileRecord) -> Option<GroupId> {
    kinds
        .iter()
        .find(|k| !kind_records(k, kinds, std::slice::from_ref(record)).is_empty())
        .map(|k| k.id)
}

/// Whether a conversation whose reader is `reader` may be shown the file at
/// `path`: never when no reader was installed, so a reader left out fails
/// closed (`files::reader`).
pub fn readable(reader: Option<&dyn FilesReader>, path: &str) -> bool {
    reader.is_some_and(|r| r.reads(path))
}

/// One chosen section: its key, its file and the kind that holds it.
pub type ChosenSection = (SectionKey, FileKey, GroupId);

/// What of a placed file is placed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part {
    /// Every section.
    Whole,
    /// The sections of these member names ([`chunk_name`]).
    Sections(BTreeSet<String>),
}

/// The placed sections of `placed`, files in placing order and each file's
/// sections in line order, read off `records`; `kind_of` names the kind a
/// record is held by.
pub fn chosen_sections<R: Borrow<FileRecord>>(
    placed: &[(String, Part)],
    records: &[R],
    kind_of: impl Fn(&FileRecord) -> Option<GroupId>,
) -> Vec<ChosenSection> {
    let mut out = Vec::new();
    for (path, part) in placed {
        for record in mandatory_records(records, std::slice::from_ref(path)) {
            let Some(kind) = kind_of(record) else {
                continue;
            };
            let file = record.key();
            out.extend(
                (0..record.chunks.len())
                    .filter(|&i| match part {
                        Part::Whole => true,
                        Part::Sections(names) => names.contains(&chunk_name(
                            &record.path,
                            &record.blob,
                            record.chunks[i].lines,
                        )),
                    })
                    .map(|i| (record.section_key(i), file, kind)),
            );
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
            sealed_by: 0,
            groups: None,
            headers: None,
        }
    }

    /// Reads every path but those under `journals/`.
    #[derive(Debug)]
    struct NoJournals;

    impl FilesReader for NoJournals {
        fn reads(&self, path: &str) -> bool {
            !path.starts_with("journals/")
        }

        fn draws_on(&self, _: TimelineId) -> bool {
            false
        }
    }

    /// **A conversation is shown only what its reader reads, and nothing
    /// without one.**
    #[test]
    fn a_conversation_is_shown_only_what_its_reader_reads() {
        let r = NoJournals;
        assert!(readable(Some(&r), "candle/zend/src/lib.rs"));
        assert!(!readable(Some(&r), "journals/imports/claude-ai/a.md"));
        assert!(!readable(None, "candle/zend/src/lib.rs"));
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
        let placed: Vec<(String, Part)> = [
            "candle/b.rs",
            "candle/gone.rs",
            "candle/a.rs",
            "candle/c.md",
        ]
        .map(|p| (p.to_string(), Part::Whole))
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

    /// **Ranked sections come back as keys in rank order, with their
    /// scores**: b's second before a's first, as ranked; a section of a path
    /// the base no longer holds, or a name no section of the file has, is left
    /// out.
    #[test]
    fn ranked_sections_come_back_as_keys_in_rank_order() {
        let a = record("candle/a.rs", "02", &["main"], 1);
        let b = record("candle/b.rs", "03", &["main"], 2);
        let records = vec![a.clone(), b.clone()];
        let name = |r: &FileRecord, i: usize| chunk_name(&r.path, &r.blob, r.chunks[i].lines);
        let ranked = vec![
            ("candle/b.rs".to_string(), name(&b, 1), 0.9),
            ("candle/gone.rs".to_string(), "x".to_string(), 0.8),
            ("candle/a.rs".to_string(), name(&a, 0), 0.5),
            (
                "candle/a.rs".to_string(),
                "no-such-section".to_string(),
                0.4,
            ),
        ];
        assert_eq!(
            ranked_keys(&ranked, &records),
            vec![(b.section_key(1), 0.9), (a.section_key(0), 0.5)]
        );
    }

    /// **A file placed in part hands only its placed sections, in line
    /// order**: of c's three, the third and first are placed, by their
    /// member names, and come back first then third; a name of another
    /// version of the file matches nothing.
    #[test]
    fn a_file_placed_in_part_hands_its_placed_sections() {
        let c = record("candle/c.rs", "05", &["main"], 3);
        let code = GroupId::from_raw(7).unwrap();
        let name = |i: usize| chunk_name(&c.path, &c.blob, c.chunks[i].lines);
        let names: BTreeSet<String> = [
            name(2),
            name(0),
            chunk_name(&c.path, "99", c.chunks[1].lines),
        ]
        .into_iter()
        .collect();
        assert_eq!(
            chosen_sections(
                &[("candle/c.rs".to_string(), Part::Sections(names))],
                std::slice::from_ref(&c),
                |_| Some(code),
            ),
            vec![
                (c.section_key(0), c.key(), code),
                (c.section_key(2), c.key(), code),
            ]
        );
    }
}
