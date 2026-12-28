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
//! [`Conversation::choose_files`] is the live first readings' choice: every
//! question waiting through the three phases together at the production
//! [`Dials`], over the knowledge base's content alone — no calibration question is locked beside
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
use super::dump::Dump;
use super::place::{file_sections, Placement};
use super::run::{
    Asked, CalibrationEntries, Captured, KbPool, PhaseLaunches, Reshape, SelectionTimings,
};
use crate::error::ConversationError;
use crate::files::experience_table::Drawn;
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

/// One conversation's question, as [`Conversation::choose_files`] is asked it.
pub struct Question<'a> {
    pub schema: &'a Schema,
    pub target: TimelineId,
    pub captured: Captured,
}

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
    /// Choose the knowledge base of each of `questions`' targets: the three
    /// phases over every file section, launched through `launches`, and the
    /// placed files' sections made the target's files set
    /// ([`crate::files::FilesSet::choose`]). A schema with no working-set
    /// kind, or a knowledge base with no signed section, chooses nothing.
    ///
    /// **Together, at about the cost of one**: the pool is walked once and the
    /// questions share their launches, each answered as it is alone
    /// ([`Self::three_phases`]).
    pub fn choose_files(
        &self,
        questions: &[Question<'_>],
        params: &SigParams,
        launches: &dyn PhaseLaunches,
    ) -> Vec<crate::Result<FilesChoice>> {
        self.three_phase_choices(questions, params, launches)
            .into_iter()
            .zip(questions)
            .map(|(chosen, q)| {
                let (choice, sections) = chosen?;
                self.update(|s| {
                    s.files_choose(q.target, &sections);
                    s.files_note_experience(q.target, &choice.found);
                });
                Ok(choice)
            })
            .collect()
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
        let question = Question {
            schema,
            target,
            captured: window,
        };
        let (choice, sections) = self
            .three_phase_choices(std::slice::from_ref(&question), params, launches)
            .pop()
            .expect("one question is answered once")?;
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

    /// The three phases for each of `questions`, over every file section its
    /// target's reader reads: what was placed, and the placed files' sections.
    /// The questions whose readers read the same files run together; a run that
    /// fails is each of its questions' error.
    fn three_phase_choices(
        &self,
        questions: &[Question<'_>],
        params: &SigParams,
        launches: &dyn PhaseLaunches,
    ) -> Vec<crate::Result<Chosen>> {
        let t = Instant::now();
        let pool = self.kb_pool(None);
        let read: Vec<Vec<bool>> = questions
            .iter()
            .map(|q| {
                let reader = self.read().files_reader(q.target);
                if reader.is_none() {
                    tracing::warn!(
                        target: "candle_conversation::files",
                        target_timeline = q.target.raw(),
                        "no reader was installed for this conversation: its knowledge base is \
                         chosen empty"
                    );
                }
                // No kind holds a file for it: it reads none.
                let kinds = !working_set_kinds(q.schema).is_empty();
                pool.read_by(|path| kinds && readable(reader.as_deref(), path))
            })
            .collect();
        let pool_ms = t.elapsed().as_secs_f64() * 1e3;
        let mut out: Vec<Option<crate::Result<Chosen>>> = questions.iter().map(|_| None).collect();
        for members in alike(&read) {
            let own = pool.of(&read[members[0]]);
            let group: Vec<&Question<'_>> = members.iter().map(|&i| &questions[i]).collect();
            let mut timings = SelectionTimings {
                pool_ms,
                ..SelectionTimings::default()
            };
            match self.choices_over(&own, &group, params, launches, &mut timings) {
                Ok(chosen) => {
                    for (i, c) in members.into_iter().zip(chosen) {
                        out[i] = Some(Ok(c));
                    }
                }
                Err(e) => {
                    for i in members {
                        out[i] = Some(Err(ConversationError::Other(format!("{e}"))));
                    }
                }
            }
        }
        out.into_iter()
            .map(|c| c.expect("every question is in one group"))
            .collect()
    }

    /// [`Self::three_phase_choices`] for questions that read all of `pool`.
    fn choices_over(
        &self,
        pool: &KbPool,
        questions: &[&Question<'_>],
        params: &SigParams,
        launches: &dyn PhaseLaunches,
        timings: &mut SelectionTimings,
    ) -> crate::Result<Vec<Chosen>> {
        if pool.turns.is_empty() {
            return Ok(questions
                .iter()
                .map(|_| {
                    let choice = FilesChoice {
                        timings: timings.clone(),
                        ..FilesChoice::default()
                    };
                    (choice, Vec::new())
                })
                .collect());
        }
        // The conversations each may draw on, and what stands in its range
        // already.
        let steps = self.stored_steps();
        let drawn: Vec<Option<Drawn<'_>>> = questions
            .iter()
            .map(|q| {
                let reader = self.read().files_reader(q.target);
                steps
                    .drawn(|source| reader.as_deref().is_some_and(|r| r.draws_on(source)))
                    .map(|d| d.beside(self.standing_files(q.target)))
            })
            .collect();
        let draws: Vec<Option<&dyn Reshape>> = drawn
            .iter()
            .map(|d| d.as_ref().map(|d| d as &dyn Reshape))
            .collect();
        let caps: Vec<Captured> = questions.iter().map(|q| q.captured.clone()).collect();
        let asked: Vec<Asked> = questions
            .iter()
            .map(|_| Asked {
                id: "live".into(),
                ..Asked::default()
            })
            .collect();
        let (dump, placements) = self.three_phases(
            &caps,
            &asked,
            pool,
            &CalibrationEntries::default(),
            &Dials::production(),
            THETA,
            LOCK_BETA,
            params,
            launches,
            &draws,
            timings,
        )?;
        let pool_sections = file_sections(&dump);
        let records = self.files_records();
        Ok(questions
            .iter()
            .zip(&placements)
            .map(|(q, p)| {
                let kinds = working_set_kinds(q.schema);
                chosen_of(p, &dump, pool, &pool_sections, &records, &kinds, timings)
            })
            .collect())
    }
}

/// What a question chose, and the sections it hands its target's set.
type Chosen = (FilesChoice, Vec<ChosenSection>);

/// The questions that read the same files, by the pool sections each reads:
/// groups in the order of their first, each in order.
fn alike(read: &[Vec<bool>]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, own) in read.iter().enumerate() {
        match groups.iter_mut().find(|g| read[g[0]] == *own) {
            Some(g) => g.push(i),
            None => groups.push(vec![i]),
        }
    }
    groups
}

/// What the placement `p` of one of `dump`'s questions over `pool` chose:
/// `pool_sections` are each file's sections, `records` the files' records and
/// `kinds` the kinds its schema places them through.
fn chosen_of<R: Borrow<FileRecord>>(
    p: &Placement,
    dump: &Dump,
    pool: &KbPool,
    pool_sections: &[Vec<u32>],
    records: &[R],
    kinds: &[&GroupSchema],
    timings: &SelectionTimings,
) -> Chosen {
    let file = |f: u32| dump.files[f as usize].clone();
    let name = |s: u32| pool.names[s as usize].clone();
    let files: Vec<(String, Part)> = p
        .placed
        .iter()
        .zip(&p.sections)
        .map(|(&f, placed)| {
            let part = if placed.len() == pool_sections[f as usize].len() {
                Part::Whole
            } else {
                Part::Sections(placed.iter().map(|&s| name(s)).collect())
            };
            (file(f), part)
        })
        .collect();
    // The best sections phase 3 scored, by path and member name, with their
    // scores: a run's record's hits.
    let ranked: Vec<(String, String, f32)> = p
        .ranked
        .iter()
        .take(RANKED_HITS)
        .map(|&(s, score)| (file(dump.sections[s as usize].file), name(s), score))
        .collect();
    let found_files: BTreeSet<String> = p.spared.iter().map(|&f| file(f)).collect();
    let sections = chosen_sections(&files, records, |r| holding_kind(kinds, r));
    let found_keys: BTreeSet<FileKey> = records
        .iter()
        .map(Borrow::borrow)
        .filter(|r: &&FileRecord| found_files.contains(&r.path))
        .map(FileRecord::key)
        .collect();
    let choice = FilesChoice {
        files: files.into_iter().map(|(path, _)| path).collect(),
        sections: sections.len(),
        timings: timings.clone(),
        ranked: ranked_keys(&ranked, records),
        found: sections
            .iter()
            .filter(|(_, file, _)| found_keys.contains(file))
            .map(|&(section, _, _)| section)
            .collect(),
    };
    (choice, sections)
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

    /// **Questions that read the same files run together**, in their order; one
    /// that reads other files, or none, is a run of its own.
    #[test]
    fn questions_that_read_the_same_files_run_together() {
        let (all, some, none) = (vec![true; 3], vec![true, false, true], vec![false; 3]);
        let read = [all.clone(), some.clone(), all.clone(), none, some, all];
        assert_eq!(alike(&read), vec![vec![0, 2, 5], vec![1, 4], vec![3]]);
        assert!(alike(&[]).is_empty());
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
