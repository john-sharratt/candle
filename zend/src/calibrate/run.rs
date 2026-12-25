//! Calibrating the knowledge base's sections (`docs/provenance_system_collection.md`
//! §7 step 3, §7.1, §12 D11–D13; `docs/placed_section_layout.md` §3.5d): find
//! each sealed section without a calibration of its current version, ask for
//! its questions, and seal them as its calibration.
//!
//! A section is asked in a **draft** — a fork of the dialogue's base, projected
//! as a dialogue's first turn is, the seed dial off and the knowledge base
//! pinned ([`FilesPin::Only`]) to what the section was sealed behind and the
//! section: its file's listings and its sections up to this one
//! ([`super::framing::CALIBRATION`]) — so the model writes its questions with
//! the section in front of it as its K/V was computed, in the notation a
//! dialogue reads it in, told which lines to ask about. Its profile's prompts
//! are asked by the section's tokens; a prompt asked of the file as a whole
//! (`per: file`) is asked once, in the first section's draft, by the file's
//! tokens. The draft is tombstoned once its answer is read: only the questions
//! are kept.
//!
//! Each question is then asked again, **once, behind the empty knowledge
//! base** — `files_open` with the range empty, the frame a live query is in
//! before it has found the section, which is what provenance must match to
//! pull it in — in a fork of the same base, the seed dial off, thinking on;
//! what the model reasons, up to the layer's `think` budget, is kept
//! ([`super::thinking`]). A section's questions are asked at once, so they
//! decode in one wave.
//!
//! The questions are then prefilled behind that frame, in ONE turn group of a
//! fork pinned the same way, each masked to itself and sealed one turn apiece,
//! its answer its thinking. The calibration carries
//! [`Substrate::CALIBRATES_KEY`] — the section's scan id
//! (`SectionKey::scan_id`) — so its questions vote for the section wherever it
//! is scored; it is then archived — the commit — and distilled
//! provenance-only: its K/V is dropped and its signatures stay. No frame holds
//! the seed or another file, so nothing bleeds in and a seed change
//! recalibrates nothing.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use candle_conversation::files::names::chunk_name;
use candle_conversation::files::{files_owner, FileRecord, FileUnit, FilesPin};
use candle_conversation::projection::{
    Conversation, OptionalState, ReprojectionMode, SelectionState, TimelineId, NO_THINK_SELECTOR,
    TOOLS_ENABLED_SELECTOR,
};
use candle_conversation::stencil::{ToolCallEnvelope, TriggerRegistry, TurnGrammar};
use candle_conversation::substrate::{calibration_questions_value, Substrate};
use candle_conversation::{ConversationEngine, FinishOrder, Sequence, SequenceConfig, TurnOptions};

use super::ask::{Ask, AskScope};
use super::band::CALIBRATION_BAND;
use super::definitions;
use super::draft_sight::members_held;
use super::failures;
use super::framing::{pinned, Framing, CALIBRATION};
use super::grounding::GROUNDING_KEY;
use super::owed;
use super::permits::{Permit, Permits};
use super::plan::{plan, Prior, Unit};
use super::questions::questions;
use super::rank_wake;
use super::retire_replies::retire_reply_records;
use super::seal::seal_framed;
use super::seal_grounding::seal_grounding;
use super::section_drafts::SectionDrafts;
use super::sections::{compose, grammar, split};
use super::spec::CalibrateSpec;
use super::stage::{self, Stage};
use super::thinking::{exemplar, thinking_of};
use super::thinking_opener::{ThinkingOpener, THINK_OPEN};
use super::tuning::{DRAFT_WIDTH, FILES_IN_FLIGHT, THINKING_WIDTH};
use crate::files::records;
use crate::ingest_backlog::{self, Work};
use crate::ingest_holdoff;
use crate::ingest_lease::{self, Share};
use crate::layers::keys::SUBJECT_KEY;
use crate::layers::run::{answer_of, CUT_SHORT};

/// The calibration marker a calibration carries ([`CalibrateSpec::marker`]).
pub const MARKER_KEY: &str = "calibration";

/// The layer a draft asks for — set on every draft, so a draft a crash left
/// is found and retired.
pub const DRAFT_KEY: &str = "calibration_draft";

/// The tag every calibration turn carries: it keeps the questions out of
/// every gather that reads untagged turns as dialogue.
pub const TAG: &str = "calibration";

/// Decode budget for a draft's answer: room for the questions, which are
/// asked for without reasoning — up to [`super::spec::MAX_QUESTIONS`] of them,
/// a developer's question naming what it asks about running to ~40 tokens.
const DRAFT_MAX_TOKENS: usize = 4096;

/// Passes whose draft may write no question before the file is left
/// uncalibrated. Four units answered every draft the same way and were asked
/// again every pass on both members (2026-10-31). A new version is a new
/// marker, and is tried afresh.
pub(crate) const MAX_FAILURES: u32 = 3;

/// How a calibration that failed for want of a question says so.
const NO_QUESTION: &str = "the draft wrote no question";

/// Why a draft that holds none of its file is not asked: its questions would
/// be the file's name, guessed at (`draft_sight`).
const BLIND_DRAFT: &str = "the draft holds none of its file";

/// How a calibration whose draft stopped short says so.
const SHORT_DRAFT: &str = "the draft left a part with no question";

/// The required parts of a draft that kept no question — `(name, min, kept)`
/// for each part asked — in the order asked.
///
/// **A draft that stops early leaves its later parts empty.** Sealed as it
/// stood it counted as calibrated: `zend/src/held_values.rs` kept 1 question
/// and `npc-map/src/lift.rs` 16, their `uses` and `purpose` parts empty, and
/// the sweep never came back to either (BlackWorld, 2026-11-15, 11 units in
/// 283). Judged instead by how many it kept against its count, a file with
/// fewer names than its budget — told to write fewer rather than ask about a
/// name twice — would be sent back for doing as it was told. An optional part
/// (`min` 0) may rightly write none.
fn empty_parts<'a>(parts: &[(&'a str, usize, usize)]) -> Vec<&'a str> {
    parts
        .iter()
        .filter(|&&(_, min, kept)| min > 0 && kept == 0)
        .map(|&(name, _, _)| name)
        .collect()
}

/// Whether `error` is the file's own failure — its draft wrote nothing,
/// stopped short, or spent its whole budget without finishing — which counts
/// against it, rather than a decode lost to a full card, which says nothing
/// about the file.
///
/// **A draft cut off at its budget is the file's.** Every member decodes it
/// the same way, so read as the card's it held the member off for the
/// cooldown and was never counted: `reply_wait.rs` (54 lines) spent all
/// 4,096 tokens of its draft on BlackWorld (2026-12-16), paused that member's
/// ingest for ten minutes, and stayed owed to every pass on every member.
/// Counted, it is given up after [`MAX_FAILURES`] like any draft that fails.
fn units_own_failure(error: &str) -> bool {
    error.starts_with(NO_QUESTION) || error.starts_with(SHORT_DRAFT) || error.starts_with(CUT_SHORT)
}

/// How many times `marker` has failed, as its failure record holds it in
/// `recorded` ([`failures`]).
fn failures_of(recorded: Option<&str>, marker: &str) -> u32 {
    recorded
        .and_then(|r| r.rsplit_once(' '))
        .filter(|(m, _)| *m == marker)
        .and_then(|(_, n)| n.parse().ok())
        .unwrap_or(0)
}

/// The places every file's questions share while they think ([`thoughts`]),
/// at [`THINKING_WIDTH`].
static THINKING: Permits = Permits::new(&THINKING_WIDTH);

/// What one layer's pass did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Units already calibrated.
    pub done: usize,
    /// Units calibrated by this pass.
    pub sealed: usize,
    /// Units that failed, calibrated again by a later pass.
    pub failed: usize,
    /// Units whose draft a shutdown or an ingest cancel stopped — no failure
    /// of theirs, and calibrated again by a later pass. Counted apart, or every
    /// restart reads as one in-flight unit per worker failing.
    pub cancelled: usize,
    /// Units another member had calibrated by the time this one held its
    /// lease ([`ingest_lease::share_calibration`]). Their calibrations arrived
    /// with replication, and each paid off its unit's debt.
    pub elsewhere: usize,
    /// Units whose lease this member did not get — another member held it,
    /// the vote was not won, or this one was reserved or held off. **Still
    /// owed**: nothing is known to have calibrated them, so a later pass, here
    /// or on the member holding them, finds them owed or calibrated.
    pub left: usize,
    /// Units neither calibrated nor ready, calibrated by a later pass once
    /// they are.
    pub waiting: usize,
    /// Calibrations retired, and drafts a crash left.
    pub retired: usize,
    /// Reply records this pass ended ([`retire_reply_records`]).
    pub replies: usize,
}

/// The files layer to calibrate: its spec, and the base its drafts, thinking
/// and calibrations fork from — the dialogue's, so each projects as a live
/// query's first turn does.
pub struct Layer<'a> {
    pub spec: &'a CalibrateSpec,
    pub base: &'a Sequence,
}

/// Where a calibration runs: the system prompt every conversation opens with,
/// dialect-formatted — what a use-exemplar is prefilled under
/// (`crate::guidance`) — the sequence config, and the steering a question's
/// thinking decodes under: a live dialogue turn's at the default effort, so
/// its reasoning block opens and closes as one does.
pub struct Frame<'a> {
    pub system_prompt: &'a str,
    pub config: &'a SequenceConfig,
    pub thinking: Arc<TriggerRegistry>,
}

/// Calibrate every section of the knowledge base's files that is sealed here
/// and has no calibration carrying its current marker, and retire every
/// calibration of a section no longer there.
pub fn calibrate_layer(
    engine: &ConversationEngine,
    layer: &Layer<'_>,
    frame: &Frame<'_>,
) -> Report {
    let spec = layer.spec;
    let mut report = Report::default();
    let todo = {
        let e = engine;
        for (tl, of) in e.conversations_with_metadata_key(DRAFT_KEY) {
            if of == spec.layer && e.tombstone_timeline(tl).is_ok() {
                report.retired += 1;
            }
        }
        let units = units_of(&e.conversation(), spec, &|record, i| {
            definitions::of_section(e, record, i)
        });
        let priors: Vec<(TimelineId, String, bool)> = e
            .conversations_with_metadata_key(MARKER_KEY)
            .into_iter()
            .filter(|(_, m)| spec.owns(m))
            .map(|(tl, m)| (tl, m, e.is_conversation_archived(tl)))
            .collect();
        let priors: Vec<Prior<'_>> = priors
            .iter()
            .map(|(tl, m, archived)| Prior {
                timeline: *tl,
                marker: m,
                unit: CalibrateSpec::unit_of(m).unwrap_or(m),
                archived: *archived,
            })
            .collect();
        let todo = plan(units, &priors);
        for &tl in &todo.retire {
            if e.tombstone_timeline(tl).is_ok() {
                report.retired += 1;
            }
        }
        todo
    };
    report.done = todo.done;
    report.waiting = todo.waiting;
    owed::global().planned(&spec.layer, todo.run.len(), todo.waiting);
    let files = by_file(&todo.run);
    tracing::info!(
        target: "zend::calibrate",
        layer = %spec.layer,
        calibrated = todo.done,
        to_calibrate = todo.run.len(),
        files = files.len(),
        waiting = report.waiting,
        retired = report.retired,
        "calibrating the knowledge base's files",
    );
    // **The sweep is backlog the bar shows**, each file counted until it is
    // sealed, failed or found to be another member's, as `<path> (calibrated)`.
    ingest_backlog::add_pending(Work::Calibrating, files.len() as u64);
    let finished = AtomicUsize::new(0);
    let cursor = AtomicUsize::new(0);
    let sealed = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let cancelled = AtomicUsize::new(0);
    let elsewhere = AtomicUsize::new(0);
    let left = AtomicUsize::new(0);
    let drafts = Permits::new(&DRAFT_WIDTH);
    // **The files in flight are a gate, not a thread count**, so the width is
    // set while the pass runs: the pass holds as many workers as the width can
    // reach, and each takes its next file only once the gate lets it in.
    let in_flight = Permits::new(&FILES_IN_FLIGHT);
    let done = |subject: &str| {
        finished.fetch_add(1, Ordering::Relaxed);
        ingest_backlog::item_done(Work::Calibrating, &format!("{subject} (calibrated)"));
    };
    let conversation = engine.conversation();
    std::thread::scope(|s| {
        for _ in 0..(FILES_IN_FLIGHT.max() as usize).min(files.len()).max(1) {
            // Only a shutdown stops it.
            s.spawn(|| loop {
                if crate::ingest_cancel::cancelled() {
                    return;
                }
                // Held for the file this worker takes, handed back as the
                // loop comes round.
                stage::at(Stage::File, "");
                let _file = in_flight.acquire();
                let Some(units) = files.get(cursor.fetch_add(1, Ordering::Relaxed)) else {
                    return;
                };
                let subject = units[0].subject.as_str();
                // **A file is leased only once it can start.** Its draft's
                // permit first, then its lease: a member holds no more files
                // than it is working on, and the files it has not reached stay
                // unleased for whichever member reaches them first.
                stage::at(Stage::Permit, subject);
                let t_permit = Instant::now();
                let permit = drafts.acquire();
                let permit_wait_ms = t_permit.elapsed().as_millis() as u64;
                if crate::ingest_cancel::cancelled() {
                    return;
                }
                // **A failure's cooldown is waited out, not counted as another
                // member's.** The lease refuses every unit while it runs, so
                // the rest of the pass read as calibrated elsewhere and was
                // committed: on a member with no other, 25,226 of 25,270 units
                // were counted done and the node settled with none of them
                // calibrated. Waited out here, each unit stays owed until this
                // member, or one that took its lease, calibrates it.
                stage::at(Stage::Cooldown, subject);
                if !ingest_holdoff::wait_out_cooldown() {
                    return;
                }
                // **One member calibrates a file.** Every member's pass plans
                // the same files from the same replicated substrate; the one
                // the vote names asks for them, and a calibration handed back
                // is looked for again before it is asked for twice.
                stage::at(Stage::Lease, subject);
                // **A lease not got pays no debt.** A vote that cannot finish
                // — the member's cluster socket dropped, as every gateway
                // restart drops it — reads as another member's hold, and on a
                // member with no other every unit of the file was counted
                // committed with none calibrated: 1,669 and 787 units in two
                // passes on BlackWorld (2026-12-19), the owed count falling
                // faster than drafts sealed. Left, they stay owed for the next
                // pass, which finds them calibrated by whoever held them, or
                // runs them.
                let _lease = match ingest_lease::share_calibration(&units[0].content_key) {
                    Share::Left(_) => {
                        left.fetch_add(units.len(), Ordering::Relaxed);
                        done(subject);
                        continue;
                    }
                    Share::Mine(lease) => lease,
                };
                let owed_here: Vec<Unit> = units
                    .iter()
                    .filter(|u| !calibrated(engine, &u.marker))
                    .cloned()
                    .collect();
                if owed_here.is_empty() {
                    elsewhere.fetch_add(units.len(), Ordering::Relaxed);
                    for _ in units.iter() {
                        owed::global().committed(&spec.layer);
                    }
                    done(subject);
                    continue;
                }
                let outcome = calibrate_file(
                    engine,
                    spec,
                    layer.base,
                    frame,
                    SectionDrafts::new(&drafts, (permit, permit_wait_ms)),
                    &owed_here,
                );
                done(subject);
                match outcome {
                    Ok(()) => {
                        sealed.fetch_add(owed_here.len(), Ordering::Relaxed);
                        for _ in &owed_here {
                            owed::global().committed(&spec.layer);
                        }
                    }
                    // A draft a shutdown stopped is no failure of the file's.
                    Err(_) if crate::ingest_cancel::cancelled() => {
                        cancelled.fetch_add(owed_here.len(), Ordering::Relaxed);
                    }
                    Err(e) => {
                        failed.fetch_add(owed_here.len(), Ordering::Relaxed);
                        // Only the file's own failure counts against it: a
                        // decode lost to a full card says nothing about the
                        // file, and is simply tried again. The other way
                        // round for the member: a file's own failure says
                        // nothing about the card, so only the card's holds
                        // this member off the next file.
                        let own = units_own_failure(&format!("{e:#}"));
                        if own {
                            for unit in &owed_here {
                                let tries =
                                    failures_of(unit.prior_failures.as_deref(), &unit.marker)
                                        .saturating_add(1);
                                if let Err(err) =
                                    failures::record(&conversation, &unit.key, &unit.marker, tries)
                                {
                                    tracing::warn!(
                                        target: "zend::calibrate",
                                        subject,
                                        "a failed calibration could not be counted: {err:#}",
                                    );
                                }
                            }
                        }
                        tracing::warn!(
                            target: "zend::calibrate",
                            layer = %spec.layer,
                            subject,
                            "calibration failed: {e:#}",
                        );
                        if !own {
                            ingest_holdoff::cool_down(subject, &format!("{e:#}"));
                        }
                    }
                }
            });
        }
    });
    // Every worker has ended: none stands anywhere.
    stage::clear();
    // A shutdown stops the sweep between files: what it never started is
    // handed back, so the bar still reaches zero.
    ingest_backlog::drop_pending(
        Work::Calibrating,
        files.len().saturating_sub(finished.into_inner()) as u64,
    );
    report.sealed = sealed.into_inner();
    report.failed = failed.into_inner();
    report.cancelled = cancelled.into_inner();
    report.elsewhere = elsewhere.into_inner();
    report.left = left.into_inner();
    report.replies = retire_reply_records(engine);
    tracing::info!(
        target: "zend::calibrate",
        layer = %spec.layer,
        calibrated = report.done,
        sealed = report.sealed,
        failed = report.failed,
        cancelled = report.cancelled,
        elsewhere = report.elsewhere,
        left = report.left,
        waiting = report.waiting,
        retired = report.retired,
        replies_ended = report.replies,
        "the layer's calibration pass ended",
    );
    report
}

/// `units` grouped by file, in the order their files first appear: what one
/// draft calibrates.
fn by_file(units: &[Unit]) -> Vec<Vec<Unit>> {
    let mut out: Vec<Vec<Unit>> = Vec::new();
    for u in units {
        match out.iter_mut().find(|g| g[0].content_key == u.content_key) {
            Some(group) => group.push(u.clone()),
            None => out.push(vec![u.clone()]),
        }
    }
    out
}

/// Whether a calibration carrying `marker` stands — one another member sealed
/// and replication has brought here.
fn calibrated(engine: &ConversationEngine, marker: &str) -> bool {
    engine
        .conversations_with_metadata_key(MARKER_KEY)
        .into_iter()
        .any(|(_, m)| m == marker)
}

/// Every section of every file of the knowledge base that is asked anything:
/// ready when its file's members are sealed in this process — what its draft
/// places — and its own failures have not run out.
///
/// **A section asked nothing is no unit.** A file asked only as a whole — a
/// guide, under the guidance prompt — asks its later sections no question; a
/// draft of none has no part to write, and as a unit such a section failed
/// every pass and stayed owed, so the memory never settled (`mcp/src/guides/
/// image.md`, BlackWorld, 2026-12-01). A later section of a code file that
/// defines nothing is asked nothing, so is no unit either, and a calibration
/// it was sealed with before retires ([`super::definitions`]).
fn units_of(
    conversation: &Conversation,
    spec: &CalibrateSpec,
    definitions: &dyn Fn(&FileRecord, usize) -> Option<usize>,
) -> Vec<Unit> {
    let mut units = Vec::new();
    for record in records::all(conversation) {
        if record.unit != FileUnit::File {
            continue;
        }
        let placeable = records::placeable(conversation, &record);
        let asks = spec.asks_for(&record.path);
        for (i, c) in record.chunks.iter().enumerate() {
            let held = definitions_for(asks, &record, i, definitions);
            if counts_for(asks, &record, i, held).iter().all(|&n| n == 0) {
                continue;
            }
            let key = format!("{}#{}-{}", record.content_key, c.lines.first, c.lines.last);
            let marker = spec.marker(&key, &record.path);
            let prior_failures = failures::recorded(conversation, &key);
            units.push(Unit {
                timeline: record.section_key(i).scan_id(),
                subject: record.path.clone(),
                content_key: record.content_key.clone(),
                section: i,
                ready: placeable && failures_of(prior_failures.as_deref(), &marker) < MAX_FAILURES,
                key,
                marker,
                prior_failures,
            });
        }
    }
    units
}

/// What names every calibration of the unit `unit` (its scan id): its kind,
/// what it calibrates ([`Substrate::CALIBRATES_KEY`]), and its subject.
pub(crate) fn calibration_meta(unit: TimelineId, subject: &str) -> BTreeMap<String, String> {
    BTreeMap::from([
        ("kind".to_string(), TAG.to_string()),
        (
            Substrate::CALIBRATES_KEY.to_string(),
            unit.raw().to_string(),
        ),
        (SUBJECT_KEY.to_string(), subject.to_string()),
    ])
}

/// The selection a draft is asked under: no reasoning, no tool block, and
/// the seed dial off, so no mandatory file joins the pinned one (§12 D11).
///
/// **Projected at its opening only.** A draft's frame is the sections it is
/// pinned to, so a decode reprojection selects what the opening did and
/// keeps the parent — a scan and a projection every boundary for nothing. With
/// forty to sixty drafts in flight that was 28 s of every minute of the wave
/// thread, more than three times the forward's (2026-11-28).
pub(super) fn draft_selection() -> SelectionState {
    let mut selection = SelectionState::new();
    selection.select("thinking_effort", "off");
    selection.set_optional(NO_THINK_SELECTOR, OptionalState::Present);
    selection.set_optional(TOOLS_ENABLED_SELECTOR, OptionalState::Absent);
    selection.set_seeds(false);
    selection.set_reprojection_mode(ReprojectionMode::Opening);
    selection
}

/// The selection a question's thinking, and its calibration's prefill, run
/// under: a live dialogue turn's opening, every dial at its default but the
/// seed's, which is off, the tools', which are absent, and the reprojection's,
/// which selects at the opening only.
///
/// **No tool catalog.** A calibration answers what a file's section says; no
/// tool is called in it and none is ever placed, so the tools collection was
/// scanned for every question's projection for nothing — every 0.5–1 s of a
/// sweep, all 4,405 windows (2026-11-28).
///
/// **A fixed frame: projected at the opening only.** The frame is the empty
/// knowledge base a live query opens on before it has found the section
/// (`docs/provenance_system_collection.md` §12 D11), and its thinking is
/// reasoned in that frame; what is sealed is the question and the thinking
/// prefilled behind it. A decode reprojection re-selected that frame at every
/// boundary of every question's thinking — a scan and a projection each, the
/// reprojection band 18–28% of the wall clock on BlackWorld (2026-11-29) —
/// and changed only the reasoning, never the frame the calibration is sealed
/// behind. The opening is the production opening, so the frame a calibration
/// is read against is still the one a live query opens on.
pub(super) fn frame_selection() -> SelectionState {
    let mut selection = SelectionState::new();
    selection.set_seeds(false);
    selection.set_optional(TOOLS_ENABLED_SELECTOR, OptionalState::Absent);
    selection.set_reprojection_mode(ReprojectionMode::Opening);
    selection
}

/// The file `units` — one file's sections — are of, and its record.
fn record_of(engine: &ConversationEngine, units: &[Unit]) -> anyhow::Result<FileRecord> {
    let first = &units[0];
    records::of_path(&engine.conversation(), &first.subject)
        .into_iter()
        .find(|r| r.content_key == first.content_key)
        .ok_or_else(|| anyhow::anyhow!("{} has no record any more", first.subject))
}

/// The raw id of `record`'s section `i` in this process: what a draft that
/// sees the section holds.
fn member_ids(conversation: &Conversation, record: &FileRecord, i: usize) -> HashSet<u32> {
    let name = chunk_name(&record.path, &record.blob, record.chunks[i].lines);
    conversation
        .owned_section_named(files_owner(), &name)
        .map(|id| id.raw())
        .into_iter()
        .collect()
}

/// How many questions each of `asks` asks section `i` of `record`, which holds
/// `definitions` where they are counted ([`super::definitions`]): a prompt
/// asked of each section by the section's definitions or its tokens, one asked
/// of the file as a whole only of its first section, by the file's tokens.
pub(super) fn counts_for(
    asks: &[Ask],
    record: &FileRecord,
    i: usize,
    definitions: Option<usize>,
) -> Vec<usize> {
    let section = record.chunks[i].member.tokens as usize;
    let file = record.tokens() as usize;
    asks.iter()
        .map(|a| match (a.per, i) {
            (AskScope::Section, _) => a.questions.for_section(section, definitions),
            (AskScope::File, 0) => a.questions.for_tokens(file),
            (AskScope::File, _) => 0,
        })
        .collect()
}

/// The definitions section `i` of `record` holds, read only where one of
/// `asks` is counted by them: `definitions` asks the substrate.
pub(super) fn definitions_for(
    asks: &[Ask],
    record: &FileRecord,
    i: usize,
    definitions: &dyn Fn(&FileRecord, usize) -> Option<usize>,
) -> Option<usize> {
    asks.iter()
        .any(|a| a.questions.per_definitions.is_some())
        .then(|| definitions(record, i))
        .flatten()
}

/// Calibrate each of `units` — sections of one file — in turn, each section's
/// draft in a place from `drafts`. A section's failure stops the file there;
/// the sections already sealed stand, and the rest are asked again by a later
/// pass.
fn calibrate_file(
    engine: &ConversationEngine,
    spec: &CalibrateSpec,
    base: &Sequence,
    frame: &Frame<'_>,
    mut drafts: SectionDrafts<'_>,
    units: &[Unit],
) -> anyhow::Result<()> {
    let record = record_of(engine, units)?;
    for unit in units {
        calibrate_section(engine, spec, base, frame, &record, unit, &mut drafts)?;
    }
    Ok(())
}

/// Ask section `unit.section` of `record` for its questions in a draft place
/// from `drafts`, handed back as the draft returns; think about each behind
/// the empty knowledge base, and seal them as its calibration.
fn calibrate_section(
    engine: &ConversationEngine,
    spec: &CalibrateSpec,
    base: &Sequence,
    frame: &Frame<'_>,
    record: &FileRecord,
    unit: &Unit,
    drafts: &mut SectionDrafts<'_>,
) -> anyhow::Result<()> {
    let i = unit.section;
    let tokens = record.chunks[i].member.tokens as usize;
    let asks = spec.asks_for(&unit.subject);
    let held = definitions_for(asks, record, i, &|record, i| {
        definitions::of_section(engine, record, i)
    });
    let counts = counts_for(asks, record, i, held);
    // A section planned before its definitions were read, that defines
    // nothing and is asked nothing else: no unit, as the next pass finds.
    if counts.iter().all(|&n| n == 0) {
        return Ok(());
    }
    let (place, permit_wait_ms) = drafts.next(&unit.subject);
    stage::at(Stage::Draft, &unit.subject);
    let t_draft = Instant::now();
    let drafted = draft(engine, spec, base, record, i, &CALIBRATION, &counts);
    // The draft's place goes back before its thinking (`section_drafts`).
    drop(place);
    let drafted = drafted?;
    let draft_ms = t_draft.elapsed().as_millis() as u64;
    let wanted = drafted.wanted;
    let found = drafted.questions;
    if found.is_empty() {
        let last = &drafted.last_answer;
        let opening: String = last.chars().take(160).collect();
        anyhow::bail!("{NO_QUESTION} ({} chars: {opening:?})", last.len());
    }
    // **A short draft is tried again, but not forever**: on the section's
    // last try what it wrote is sealed, which is more than leaving it with
    // none.
    let last_try =
        failures_of(unit.prior_failures.as_deref(), &unit.marker).saturating_add(1) >= MAX_FAILURES;
    if !drafted.empty.is_empty() && !last_try {
        anyhow::bail!("{SHORT_DRAFT} ({})", drafted.empty.join(", "));
    }
    stage::at(Stage::Think, &unit.subject);
    let t_think = Instant::now();
    let thought = thoughts(engine, base, frame, spec, &found)?;
    let think_ms = t_think.elapsed().as_millis() as u64;
    let t_exemplars = Instant::now();
    let cases: Vec<(String, String)> = found
        .iter()
        .zip(&thought)
        .map(|(q, t)| (q.clone(), exemplar(t)))
        .collect();
    let mut meta = calibration_meta(unit.timeline, &unit.subject);
    meta.insert(MARKER_KEY.to_string(), unit.marker.clone());
    // The words it asked, in turn order: the distill drops its turns' tokens.
    meta.insert(
        Substrate::CALIBRATION_QUESTIONS_KEY.to_string(),
        calibration_questions_value(&found),
    );
    // The prompt that wrote each, in the same order: a run's round cap is
    // read by it (`docs/calibration_experience.md` §2).
    meta.insert(
        Substrate::CALIBRATION_PROMPTS_KEY.to_string(),
        calibration_questions_value(&drafted.prompts),
    );
    // Whether the set names what its section holds: a run starts only from
    // one that is not invented.
    if let Some(g) = seal_grounding(engine, record, i, &found) {
        meta.insert(GROUNDING_KEY.to_string(), g.value());
    }
    stage::at(Stage::Seal, &unit.subject);
    seal_framed(
        engine,
        base,
        &meta,
        &cases,
        FilesPin::Empty,
        frame_selection(),
    )?;
    // Its questions are owed a rank: the ranking's thread wakes to them.
    rank_wake::owed();
    tracing::debug!(
        target: "zend::calibrate",
        layer = %spec.layer,
        subject = %unit.subject,
        section = i,
        tokens,
        wanted,
        questions = found.len(),
        permit_wait_ms,
        draft_ms,
        think_ms,
        exemplars_ms = t_exemplars.elapsed().as_millis() as u64,
        "section calibrated",
    );
    Ok(())
}

/// Each of `asked_for`'s thinking, in order: each question asked alone in a
/// transient fork of `base` behind the empty knowledge base, decoded to the
/// spec's `think` budget. Each conversation is tombstoned either way. A
/// question the model did not think about fails the file, which is calibrated
/// again by a later pass.
///
/// **No more in the queue than the scheduler runs.** Every file's questions
/// share one gate ([`THINKING`]), as wide as the scheduler runs turns: a file
/// submits a question only while it holds a place, and gives the place back
/// as the question's turn ends, when it submits its next. Asked every question
/// at once, a dozen units stood ~550 turns in the queue against 24 run at a
/// time on BlackWorld (2026-11-15), and a unit none of whose turns moved for a
/// minute gave its whole calibration up ([`FinishOrder`]). A file holding no
/// place waits for one; a file holding some takes more only when one is free
/// ([`Permits::next_place`]), so it never waits on places it keeps from
/// another.
///
/// **A question gives up its conversation the moment its turn ends**, read in
/// the order the turns finish, so a finished question's recurrent store is not
/// held while the questions before it run.
fn thoughts(
    engine: &ConversationEngine,
    base: &Sequence,
    frame: &Frame<'_>,
    spec: &CalibrateSpec,
    asked_for: &[String],
) -> anyhow::Result<Vec<String>> {
    let n = asked_for.len();
    let think = engine.tokenizer().token_to_id(THINK_OPEN);
    let mut asked: Vec<Option<Sequence>> = Vec::with_capacity(n);
    let mut timelines: Vec<TimelineId> = Vec::with_capacity(n);
    let mut places: Vec<Option<Permit<'static>>> = Vec::with_capacity(n);
    let mut out: Vec<Option<String>> = vec![None; n];
    let mut finished = FinishOrder::new(Vec::new());
    let thought = (|| -> anyhow::Result<()> {
        loop {
            while asked.len() < n {
                let Some(place) = THINKING.next_place(finished.pending()) else {
                    break;
                };
                let i = asked.len();
                let question = &asked_for[i];
                let conv = framed_fork(engine, base, &spec.layer, FilesPin::Empty)?;
                let timeline = conv.timeline_id();
                asked.push(Some(conv));
                timelines.push(timeline);
                places.push(Some(place));
                // The turn opens inside its reasoning block, the tag written as
                // its prefill, so the reply keeps the tag its thinking is read
                // by however the tokenizer flags it (`thinking_opener`).
                let opener = think
                    .and_then(|id| ThinkingOpener::of(&frame.thinking, id))
                    .ok_or_else(|| {
                        anyhow::anyhow!("the thinking dial starts no tree at `<think>`")
                    })?;
                let options = TurnOptions {
                    max_tokens: Some(spec.think),
                    selection: frame_selection(),
                    assistant_prefill: Some(opener.prefill),
                    turn_grammar: Some(opener.grammar),
                    triggers: opener.triggers,
                    tags: vec![TAG.to_string()],
                    ..Default::default()
                };
                let handle = asked[i]
                    .as_mut()
                    .expect("the question's conversation was just opened")
                    .submit_turn_with_options(question.clone(), options)
                    .map_err(|e| anyhow::anyhow!("submit: {e}"))?;
                finished.push(i, handle);
            }
            let Some((i, handle, resp)) = finished
                .next_cancellable(crate::ingest_cancel::token())
                .map_err(|e| anyhow::anyhow!("decode: {e}"))?
            else {
                return Ok(());
            };
            places[i] = None;
            let q = &asked_for[i];
            let mut conv = asked[i].take().expect("a turn finishes once");
            let thought = resp
                .map_err(|e| anyhow::anyhow!("decode: {e}"))
                .and_then(|resp| {
                    conv.finish_turn(handle, &resp)
                        .map_err(|e| anyhow::anyhow!("finish: {e}"))?;
                    thinking_of(&resp.answer).ok_or_else(|| {
                        let opening: String = resp.text.chars().take(80).collect();
                        anyhow::anyhow!(
                            "the model did not think about {q:?} (finish {:?}, it wrote {opening:?})",
                            resp.stats.finish
                        )
                    })
                });
            let _ = engine.tombstone_timeline(timelines[i]);
            drop(conv);
            out[i] = Some(thought?);
        }
    })();
    // The places go back before the unfinished conversations are retired.
    drop(places);
    drop(finished);
    for (conv, timeline) in asked.iter().zip(&timelines) {
        if conv.is_some() {
            let _ = engine.tombstone_timeline(*timeline);
        }
    }
    thought.map(|()| {
        out.into_iter()
            .map(|t| t.expect("every turn finished"))
            .collect()
    })
}

/// A transient fork of `base` whose knowledge base is `pin`, named as
/// `layer`'s draft so a crash's is retired, and decoding at the calibration
/// band ([`CALIBRATION_BAND`]). The pin is set before its first turn, which
/// places it.
fn framed_fork(
    engine: &ConversationEngine,
    base: &Sequence,
    layer: &str,
    pin: FilesPin,
) -> anyhow::Result<Sequence> {
    let conv = base
        .fork_at(CALIBRATION_BAND)
        .map_err(|e| anyhow::anyhow!("calibration conversation: {e}"))?;
    let timeline = conv.timeline_id();
    engine.conversation().mark_timeline_transient(timeline);
    engine.set_timeline_summarize(timeline, false);
    engine.files_pin(timeline, pin);
    if let Err(err) = engine.set_conversation_metadata(timeline, DRAFT_KEY, layer) {
        let _ = engine.tombstone_timeline(timeline);
        anyhow::bail!("naming the calibration conversation: {err}");
    }
    Ok(conv)
}

/// What a file's draft wrote: its questions from every prompt, in the order
/// asked, how many the prompts asked for, and the last answer, which a draft
/// that wrote no question is reported by.
pub(super) struct Drafted {
    pub questions: Vec<String>,
    /// The prompt that wrote each of [`Self::questions`], in the same order;
    /// empty names for an answer that carried no headings.
    pub prompts: Vec<String>,
    pub wanted: usize,
    /// The required parts that kept no question ([`empty_parts`]); for an
    /// answer with no headings, `all` when it kept under the parts' minimums
    /// together.
    pub empty: Vec<String>,
    pub last_answer: String,
}

/// The section's answer to its layer's calibration prompts, asked together in
/// one turn of a draft whose knowledge base is pinned by `framing` — each a
/// part under its own heading ([`super::sections`]), each for its count of
/// `counts`; the draft is tombstoned either way.
///
/// **Every part in one turn, with the section in front of it.** The parts see
/// each other, so a later one can be told to ask nothing an earlier one asked;
/// a question two parts repeat word for word is kept once. An answer that
/// carries no headings is read as one list, against the parts' counts
/// together.
///
/// `framing` says what the draft is shown — in production ([`CALIBRATION`])
/// the file's listings and its sections up to `i` — and how its message names
/// the file and the section ([`Framing`]).
pub(super) fn draft(
    engine: &ConversationEngine,
    spec: &CalibrateSpec,
    base: &Sequence,
    record: &FileRecord,
    i: usize,
    framing: &Framing,
    counts: &[usize],
) -> anyhow::Result<Drafted> {
    let subject = record.path.as_str();
    let tokens = record.chunks[i].member.tokens as usize;
    let members = member_ids(&engine.conversation(), record, i);
    let pin = pinned(&engine.conversation(), record, i, framing.place);
    let mut conv = framed_fork(engine, base, &spec.layer, FilesPin::Only(pin))?;
    let timeline = conv.timeline_id();
    let out = (|| {
        // A draft has no tools, and one that opens a call anyway writes no
        // question: a file too long for its projection was asked for again
        // with `file_read`, every pass.
        let mut sampling = conv.default_sampling();
        if sampling.tool_call_open_token_id >= 0 {
            sampling
                .banned_tokens
                .push(sampling.tool_call_open_token_id);
        }
        // A part a section is asked for none of is left out of the turn.
        let (asks, wanted): (Vec<&Ask>, Vec<usize>) = spec
            .asks_for(subject)
            .iter()
            .zip(counts)
            .map(|(a, &n)| (a, n))
            .filter(|&(_, n)| n > 0)
            .unzip();
        let parts: Vec<(&str, String)> = asks
            .iter()
            .zip(&wanted)
            .map(|(a, &n)| {
                (
                    a.name.as_str(),
                    a.prompt_naming(subject, n, framing.shown(subject)),
                )
            })
            .collect();
        // Every part's heading is the grammar's, so no part is skipped, the
        // answer cannot end before the last, and the last ends the turn
        // ([`grammar`]).
        let headings: Vec<(&str, usize)> = asks
            .iter()
            .zip(&wanted)
            .map(|(a, &n)| (a.name.as_str(), n))
            .collect();
        let close = ToolCallEnvelope::turn_close(engine.dialect());
        let grammar_spec =
            grammar(&headings, &close).map_err(|e| anyhow::anyhow!("the draft's grammar: {e}"))?;
        let tree = engine
            .compile_stencil(&grammar_spec)
            .map_err(|e| anyhow::anyhow!("compiling the draft's grammar: {e}"))?;
        let options = TurnOptions {
            max_tokens: Some(DRAFT_MAX_TOKENS),
            sampling: Some(sampling),
            turn_grammar: Some(TurnGrammar::of(Arc::new(tree))),
            selection: draft_selection(),
            tags: vec![TAG.to_string()],
            ..Default::default()
        };
        // What of the section the draft is about to be asked in front of.
        let dump = conv.prompt_dump();
        let held = dump.as_ref().map(|d| members_held(d, &members));
        tracing::info!(
            target: "zend::calibrate",
            subject,
            section = tokens,
            held = ?held,
            prompt = ?dump.as_ref().map(|d| d.token_count),
            "calibration draft projected",
        );
        if held.unwrap_or(0) == 0 {
            anyhow::bail!("{BLIND_DRAFT} ({tokens} tokens)");
        }
        let message = format!(
            "{}{}",
            framing.focus_line(record, i).unwrap_or_default(),
            compose(&parts)
        );
        let handle = conv
            .submit_turn_with_options(message, options)
            .map_err(|e| anyhow::anyhow!("submit: {e}"))?;
        let resp = handle
            .wait_cancellable(crate::ingest_cancel::token())
            .map_err(|e| anyhow::anyhow!("decode: {e}"))?;
        let answer = answer_of(&resp.answer, 0, &resp.stats.finish);
        conv.finish_turn(handle, &resp)
            .map_err(|e| anyhow::anyhow!("finish: {e}"))?;
        let answer = answer.inspect_err(|_| spent(subject, &headings, &resp.answer.text()))?;
        let total: usize = wanted.iter().sum();
        let names: Vec<&str> = asks.iter().map(|a| a.name.as_str()).collect();
        let mut seen: HashSet<String> = HashSet::new();
        let mut kept: Vec<String> = Vec::new();
        let mut prompts: Vec<String> = Vec::new();
        let empty: Vec<String> = match split(&answer, &names) {
            Some(bodies) => {
                let mut parts: Vec<(&str, usize, usize)> = Vec::with_capacity(asks.len());
                for ((body, &n), ask) in bodies.iter().zip(&wanted).zip(&asks) {
                    let before = kept.len();
                    kept.extend(
                        questions(body, n)
                            .into_iter()
                            .filter(|q| seen.insert(q.to_lowercase())),
                    );
                    let got = kept.len() - before;
                    prompts.extend(std::iter::repeat_n(ask.name.clone(), got));
                    // An optional part is told to stop short rather than
                    // pad, so writing few is its answer, not a failure.
                    if ask.questions.min > 0 {
                        short_of(subject, &ask.name, n, got, body);
                    }
                    parts.push((ask.name.as_str(), ask.questions.min, got));
                }
                empty_parts(&parts)
                    .into_iter()
                    .map(str::to_string)
                    .collect()
            }
            None => {
                kept = questions(&answer, total)
                    .into_iter()
                    .filter(|q| seen.insert(q.to_lowercase()))
                    .collect();
                short_of(subject, "all", total, kept.len(), &answer);
                prompts = vec![String::new(); kept.len()];
                let least: usize = asks.iter().map(|a| a.questions.min).sum();
                if kept.len() < least {
                    vec!["all".to_string()]
                } else {
                    Vec::new()
                }
            }
        };
        Ok(Drafted {
            questions: kept,
            prompts,
            wanted: total,
            empty,
            last_answer: answer,
        })
    })();
    let _ = engine.tombstone_timeline(timeline);
    out
}

/// **A part that writes far short of its count is said so, with what it
/// wrote.** The draft is gone once read, and a file one of whose parts kept
/// nothing reads like one with a small budget.
fn short_of(subject: &str, part: &str, wanted: usize, got: usize, wrote: &str) {
    if got * 2 >= wanted {
        return;
    }
    let opening: String = wrote.chars().take(240).collect();
    tracing::warn!(
        target: "zend::calibrate",
        subject,
        part,
        wanted,
        got,
        chars = wrote.len(),
        "a calibration part wrote under half its questions: {opening:?}",
    );
}

/// How much of each end of a draft that did not answer is said
/// ([`spent`]): each end on its own line, so a reader that cuts a line at
/// 400 characters keeps both.
const SPENT_EDGE: usize = 240;

/// **A draft that did not answer is said so, with what it was asked for and
/// what it wrote.** The draft is gone once read, and its failure alone says
/// only how much it wrote — which cannot tell a count asked too high from an
/// answer that ran past its parts' budgets, or one that repeated itself.
fn spent(subject: &str, parts: &[(&str, usize)], wrote: &str) {
    let asked = asked_for(parts);
    let opening: String = wrote.chars().take(SPENT_EDGE).collect();
    tracing::warn!(
        target: "zend::calibrate",
        subject,
        asked = %asked,
        chars = wrote.len(),
        "a calibration draft did not answer; it opened: {opening:?}",
    );
    tracing::warn!(
        target: "zend::calibrate",
        subject,
        "a calibration draft did not answer; it ended: {:?}",
        closing(wrote, SPENT_EDGE),
    );
}

/// The parts a draft asked for, each `name=questions`, in order.
fn asked_for(parts: &[(&str, usize)]) -> String {
    parts
        .iter()
        .map(|(name, n)| format!("{name}={n}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The last `chars` characters of `text`, whole characters only.
fn closing(text: &str, chars: usize) -> String {
    let skip = text.chars().count().saturating_sub(chars);
    text.chars().skip(skip).collect()
}

#[cfg(test)]
mod tests {
    use super::super::ask::RawAsk;
    use super::super::count::QuestionCount;
    use super::super::profile::{Profile, RawProfile};
    use super::*;
    use candle_conversation::files::{ChunkRecord, LineSpan, MemberRef, SectionKey};
    use candle_conversation::persistence::content_hash::ContentHash;
    use candle_conversation::persistence::streams::ContentAddress;
    use candle_conversation::projection::SEED_SELECTOR;

    /// Failures count against the marker they happened under: a new version
    /// starts again.
    #[test]
    fn a_failure_counts_only_against_its_own_marker() {
        assert_eq!(failures_of(None, "m:1"), 0);
        assert_eq!(failures_of(Some("m:1 2"), "m:1"), 2);
        assert_eq!(failures_of(Some("m:1 2"), "m:2"), 0);
        assert_eq!(failures_of(Some("garbled"), "m:1"), 0);
    }

    /// **A draft that left a required part empty stopped short** — `lift.rs`
    /// with 16 definitions and no uses or purpose; a part that wrote fewer than
    /// asked, and an optional part that wrote none, did not.
    #[test]
    fn a_required_part_with_no_question_is_a_draft_stopped_short() {
        assert_eq!(
            empty_parts(&[
                ("definitions", 4, 16),
                ("uses", 2, 0),
                ("messages", 0, 0),
                ("purpose", 2, 0)
            ]),
            ["uses", "purpose"]
        );
        assert!(
            empty_parts(&[("definitions", 4, 6), ("uses", 2, 3), ("messages", 0, 0)]).is_empty()
        );
        assert!(empty_parts(&[]).is_empty());
    }

    /// A draft that did not answer says what it asked for, part by part, and
    /// how it ended, by whole characters.
    #[test]
    fn a_draft_that_did_not_answer_says_its_parts_and_its_end() {
        assert_eq!(
            asked_for(&[("definitions", 6), ("uses", 2), ("purpose", 1)]),
            "definitions=6 uses=2 purpose=1"
        );
        assert_eq!(asked_for(&[]), "");
        assert_eq!(closing("abcdef", 3), "def");
        assert_eq!(closing("ab", 3), "ab");
        assert_eq!(closing("a→b—c", 3), "b—c");
    }

    /// **Only the file's own failures count against it**: a draft that wrote
    /// nothing, stopped short or spent its budget, not a decode lost to a full
    /// card.
    #[test]
    fn only_the_units_own_failures_count_against_it() {
        assert!(units_own_failure(
            "the draft wrote no question (12 chars: \"I'll read it\")"
        ));
        assert!(units_own_failure(
            "the draft left a part with no question (uses, purpose)"
        ));
        assert!(units_own_failure(
            "the unit stopped before it answered (round 0, finish Length, 21360 chars written, thinking closed)"
        ));
        assert!(!units_own_failure(
            "decode: the turn made no progress for 60 s: it was not admitted, or was lost"
        ));
    }

    fn spec() -> CalibrateSpec {
        CalibrateSpec {
            layer: "code_reading".into(),
            think: 64,
            profiles: vec![Profile::of(RawProfile {
                name: "default".into(),
                files: Vec::new(),
                prompts: vec![RawAsk {
                    name: "definitions".into(),
                    questions: QuestionCount {
                        per_tokens: 250,
                        per_definitions: None,
                        min: 4,
                        max: 4,
                    },
                    per: AskScope::Section,
                    rounds: None,
                    prompt: "ask <<n>>".into(),
                }],
            })
            .unwrap()],
            guidance: None,
        }
    }

    fn member(tokens: u32) -> MemberRef {
        MemberRef {
            address: ContentAddress {
                prefix_hash: ContentHash { lo: 1, hi: 0 },
                section_hash: ContentHash { lo: 2, hi: 0 },
            },
            tokens,
        }
    }

    /// A record of `path` whose sections hold `tokens` each, 200 lines apiece.
    fn record_of_sections(path: &str, unit: FileUnit, tokens: &[u32]) -> FileRecord {
        FileRecord {
            content_key: format!("v7:{path}@1"),
            path: path.into(),
            blob: "1".into(),
            unit,
            lines: 200 * tokens.len() as u32,
            lang: "rs".into(),
            branches: vec!["main".into()],
            chunks: tokens
                .iter()
                .enumerate()
                .map(|(i, &t)| ChunkRecord {
                    lines: LineSpan {
                        first: 200 * i as u32 + 1,
                        last: 200 * (i as u32 + 1),
                    },
                    member: member(t),
                })
                .collect(),
            sealed_by: 0,
            groups: None,
            headers: None,
        }
    }

    fn record(path: &str, unit: FileUnit) -> FileRecord {
        record_of_sections(path, unit, &[10, 10])
    }

    /// **A file is a unit per section, named by the section's scan id; only
    /// a file sealed here is ready, and a folder is no unit.** Each section's
    /// marker is its own, and a section whose failures ran out under its
    /// marker waits alone.
    #[test]
    fn a_file_is_a_unit_per_section_ready_once_sealed_here() {
        let conv = Conversation::new();
        let spec = spec();
        let sealed = record("candle/a.rs", FileUnit::File);
        let arrived = record("candle/b.rs", FileUnit::File);
        let folder = record("candle/src/", FileUnit::Folder);
        for r in [&sealed, &arrived, &folder] {
            records::put(&conv, r).unwrap();
        }
        let id = conv.allocate_owned_section().unwrap();
        conv.register_owned_section(
            files_owner(),
            &chunk_name(&sealed.path, &sealed.blob, sealed.chunks[1].lines),
            id,
        );
        let worn = format!("{}#201-400", sealed.content_key);
        failures::record(
            &conv,
            &worn,
            &spec.marker(&worn, &sealed.path),
            MAX_FAILURES,
        )
        .unwrap();

        let units = units_of(&conv, &spec, &|_, _| None);
        let got: Vec<(&str, usize, bool)> = units
            .iter()
            .map(|u| (u.subject.as_str(), u.section, u.ready))
            .collect();
        assert_eq!(
            got,
            vec![
                ("candle/a.rs", 0, true),
                ("candle/a.rs", 1, false),
                ("candle/b.rs", 0, false),
                ("candle/b.rs", 1, false),
            ]
        );
        assert_eq!(units[0].timeline, sealed.section_key(0).scan_id());
        assert_eq!(units[0].key, format!("{}#1-200", sealed.content_key));
        assert_ne!(units[0].marker, units[1].marker);
        assert_eq!(
            CalibrateSpec::unit_of(&units[1].marker),
            Some(units[1].key.as_str())
        );
        assert_eq!(by_file(&units).len(), 2);
    }

    /// **A section asked nothing is no unit**: under a spec that asks only of
    /// the file as a whole, a file's first section is a unit and its later
    /// ones are not, so none is drafted with no part, or owed.
    #[test]
    fn a_section_asked_nothing_is_no_unit() {
        let conv = Conversation::new();
        let mut spec = spec();
        spec.profiles = vec![Profile::of(RawProfile {
            name: "default".into(),
            files: Vec::new(),
            prompts: vec![RawAsk {
                name: "purpose".into(),
                questions: QuestionCount {
                    per_tokens: 2_000,
                    per_definitions: None,
                    min: 1,
                    max: 4,
                },
                per: AskScope::File,
                rounds: None,
                prompt: "ask <<n>>".into(),
            }],
        })
        .unwrap()];
        let r = record_of_sections("candle/guide.md", FileUnit::File, &[300, 300, 300]);
        records::put(&conv, &r).unwrap();
        let units = units_of(&conv, &spec, &|_, _| None);
        assert_eq!(units.iter().map(|u| u.section).collect::<Vec<_>>(), vec![0]);
    }

    /// **A section that defines nothing is asked nothing about definitions**:
    /// a file's first section still asks its whole-file part, and a later one
    /// asked only about definitions is no unit; a section whose definitions
    /// are not counted is asked by its tokens.
    #[test]
    fn a_section_that_defines_nothing_is_asked_no_definitions() {
        let conv = Conversation::new();
        let mut spec = spec();
        let raw = |name: &str, per_definitions, per| RawAsk {
            name: name.into(),
            questions: QuestionCount {
                per_tokens: 250,
                per_definitions,
                min: 2,
                max: 12,
            },
            per,
            rounds: None,
            prompt: "ask <<n>>".into(),
        };
        spec.profiles = vec![Profile::of(RawProfile {
            name: "default".into(),
            files: Vec::new(),
            prompts: vec![
                raw("definitions", Some(1), AskScope::Section),
                raw("purpose", None, AskScope::File),
            ],
        })
        .unwrap()];
        let r = record_of_sections("candle/k/motion.cu", FileUnit::File, &[300, 300, 300]);
        records::put(&conv, &r).unwrap();
        let held = |defs: [Option<usize>; 3]| move |_: &FileRecord, i: usize| defs[i];
        let sections = |units: Vec<Unit>| units.iter().map(|u| u.section).collect::<Vec<_>>();
        assert_eq!(
            sections(units_of(&conv, &spec, &held([Some(0), Some(0), Some(3)]))),
            vec![0, 2]
        );
        assert_eq!(
            sections(units_of(&conv, &spec, &held([None, None, None]))),
            vec![0, 1, 2]
        );
        let asks = spec.asks_for(&r.path);
        assert_eq!(counts_for(asks, &r, 0, Some(0)), vec![0, 4]);
        assert_eq!(counts_for(asks, &r, 2, Some(3)), vec![3, 0]);
        assert_eq!(counts_for(asks, &r, 1, None), vec![2, 0]);
    }

    /// **A section is asked by its own tokens; a prompt of the file as a
    /// whole only of the first section, by the file's.** 3,000 and 1,000
    /// tokens: `definitions` at one a 300 asks 10 then 4 (its minimum);
    /// `purpose` at one a 2,000 asks the first section 2 and the second none.
    #[test]
    fn a_section_is_counted_by_its_tokens_and_the_file_asks_once() {
        let ask = |name: &str, per_tokens, min, max, per| {
            Ask::of(RawAsk {
                name: name.into(),
                questions: QuestionCount {
                    per_tokens,
                    per_definitions: None,
                    min,
                    max,
                },
                per,
                rounds: None,
                prompt: "x".into(),
            })
            .unwrap()
        };
        let asks = [
            ask("definitions", 300, 4, 28, AskScope::Section),
            ask("purpose", 2_000, 1, 4, AskScope::File),
        ];
        let r = record_of_sections("candle/a.rs", FileUnit::File, &[3_000, 1_000]);
        assert_eq!(counts_for(&asks, &r, 0, None), vec![10, 2]);
        assert_eq!(counts_for(&asks, &r, 1, None), vec![4, 0]);
    }

    /// **A calibration names its section's scan id.**
    #[test]
    fn a_calibration_names_its_section_key() {
        let section = SectionKey(0x473e_088d_5653_2900);
        let meta = calibration_meta(section.scan_id(), "candle/a.rs");
        assert_eq!(
            meta.get(Substrate::CALIBRATES_KEY).map(String::as_str),
            Some("5133550028380645632")
        );
        assert_eq!(
            meta.get(SUBJECT_KEY).map(String::as_str),
            Some("candle/a.rs")
        );
    }

    /// A question's thinking opens as a live dialogue turn does — thinking
    /// stays on at the dialogue's default effort — with the seed dial off, no
    /// tool catalog, and its frame fixed at the opening.
    #[test]
    fn a_question_is_thought_about_in_a_fixed_frame_without_the_seed() {
        let s = frame_selection();
        assert_eq!(s.reprojection_mode(), Some(ReprojectionMode::Opening));
        assert_eq!(
            s.optional(TOOLS_ENABLED_SELECTOR),
            Some(OptionalState::Absent)
        );
        assert_eq!(s.get("thinking_effort"), None);
        assert_eq!(s.optional(NO_THINK_SELECTOR), None);
        assert_eq!(s.optional(SEED_SELECTOR), Some(OptionalState::Absent));
    }

    /// A draft is asked without reasoning, without a tool block and without
    /// the seed, and is projected at its opening only.
    #[test]
    fn a_draft_neither_reasons_nor_sees_tools_nor_the_seed() {
        let s = draft_selection();
        assert_eq!(s.reprojection_mode(), Some(ReprojectionMode::Opening));
        assert_eq!(s.get("thinking_effort"), Some("off"));
        assert_eq!(s.optional(NO_THINK_SELECTOR), Some(OptionalState::Present));
        assert_eq!(
            s.optional(TOOLS_ENABLED_SELECTOR),
            Some(OptionalState::Absent)
        );
        assert_eq!(s.optional(SEED_SELECTOR), Some(OptionalState::Absent));
    }
}
