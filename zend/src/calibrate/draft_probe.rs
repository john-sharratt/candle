//! One section's draft asked under a [`Framing`] and read back — its questions
//! and how many of their names its section and file hold — sealing nothing.
//!
//! The draft is production's (`run::draft`): the same fork, selection,
//! grammar and prompts, the section's own question counts. Only what it is
//! shown and how it is asked differ, so a framing that grounds a section
//! production's left `invented` is the fix to make, measured before it is
//! made (`docs/results/calibration_review_2026-12-04/`).

use std::time::Instant;

use candle_conversation::files::{FileRecord, FileUnit};
use candle_conversation::{ConversationEngine, Sequence};
use serde::Serialize;

use super::definitions;
use super::framing::Framing;
use super::grounding::{grounding, Grounding};
use super::run::{counts_for, definitions_for, draft};
use super::spec::CalibrateSpec;
use crate::files::{records, unit_sections};

/// One section's draft under one framing.
#[derive(Debug, Clone, Serialize)]
pub struct DraftProbe {
    pub path: String,
    pub section: usize,
    pub first: u32,
    pub last: u32,
    pub framing: Framing,
    pub wanted: usize,
    pub questions: Vec<String>,
    /// The required parts it left without a question.
    pub empty: Vec<String>,
    /// Its questions' names against the section's and the file's sealed text;
    /// `None` where this process holds no text of the section.
    pub grounding: Option<Grounding>,
    pub draft_ms: u64,
    /// The answer as decoded, when it kept no question.
    pub answer: Option<String>,
}

/// The file record of `path` the knowledge base holds.
fn file_record(engine: &ConversationEngine, path: &str) -> anyhow::Result<FileRecord> {
    records::of_path(&engine.conversation(), path)
        .into_iter()
        .find(|r| r.unit == FileUnit::File)
        .ok_or_else(|| anyhow::anyhow!("the knowledge base holds no file {path}"))
}

/// Draft section `i` of the file at `path` under `framing`, on `base` as
/// `spec` asks it, and ground what it wrote.
pub fn probe(
    engine: &ConversationEngine,
    spec: &CalibrateSpec,
    base: &Sequence,
    path: &str,
    i: usize,
    framing: &Framing,
) -> anyhow::Result<DraftProbe> {
    let record = file_record(engine, path)?;
    let lines = record
        .chunks
        .get(i)
        .ok_or_else(|| anyhow::anyhow!("{path} has {} sections", record.chunks.len()))?
        .lines;
    let asks = spec.asks_for(path);
    let held = definitions_for(asks, &record, i, &|record, i| {
        definitions::of_section(engine, record, i)
    });
    let counts = counts_for(asks, &record, i, held);
    let started = Instant::now();
    let drafted = draft(engine, spec, base, &record, i, framing, &counts)?;
    let draft_ms = started.elapsed().as_millis() as u64;
    let tokenizer = engine.tokenizer();
    let decode = |tokens: &[u32]| tokenizer.decode(tokens, false).unwrap_or_default();
    let grounded = unit_sections::sections(&engine.conversation(), path, &record.blob, &decode)
        .and_then(|sections| {
            let file: String = sections.iter().filter_map(|s| s.text.as_deref()).collect();
            let section = sections.get(i)?.text.as_deref()?;
            Some(grounding(&drafted.questions, section, &file))
        });
    Ok(DraftProbe {
        path: path.to_string(),
        section: i,
        first: lines.first,
        last: lines.last,
        framing: *framing,
        wanted: drafted.wanted,
        answer: drafted
            .questions
            .is_empty()
            .then(|| drafted.last_answer.clone()),
        questions: drafted.questions,
        empty: drafted.empty,
        grounding: grounded,
        draft_ms,
    })
}
