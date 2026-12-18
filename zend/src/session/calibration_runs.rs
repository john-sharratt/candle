//! The calibration runs (`docs/calibration_experience.md` §2): each ranked,
//! grounded section's best question asked as a live conversation, one round a
//! turn, its knowledge base led by the section, its rounds capped, its decode
//! ended where its answer begins. What its reasoning found and used rides its
//! turns' projection events as experience records.
//!
//! **Waves of rounds** (§3): a run's round ends at its boundary, its call
//! turn sealed and its tools left to its next round, so every run advances a
//! round a wave. A wave is the next round of every run begun here and the
//! first of new ones, at most [`RUN_WIDTH`] at once, and ends when all of
//! them have.
//!
//! **One task, woken by a rank** (`calibrate::experience::run_wake`): a
//! section's runs wait for its rank, so the ranking wakes the runs as it
//! ranks, and waves run while runs advance.
//!
//! **A phase behind the ingest** (`calibrate::experience::phase`): no wave
//! runs while the member's ingest still drains; a run begun waits with them.
//!
//! **One member runs a run.** A fresh run is leased by its marker
//! (`ingest_lease::share_run`); a run already begun goes on with the member
//! that wrote it, under its conversation's claim, through the same resume a
//! chat request takes, its mode read back from the conversation
//! ([`run_mode_of`]).
//!
//! **A finished run is marked, archived and distilled** `ProvenanceOnly`
//! (§3.1): its KV goes, its tokens, signatures and records stay. A run whose
//! turn failed is deleted and owed again; a run a stop or a leaving member cut
//! off is resumed.

use std::sync::atomic::AtomicUsize;

use candle_conversation::projection::DecodePriority;
use candle_conversation::Role as TurnRole;

use super::*;
use crate::calibrate::band::{needs_band, CALIBRATION_BAND};
use crate::calibrate::experience::phase::runs_may_go_now;
use crate::calibrate::experience::progress;
use crate::calibrate::experience::{
    is_run, lead_from, owed_runs, placed_read, run_conv_id, run_conv_stem, run_wake, OwedRun,
    PlacedRead, RunMode, RUN_KEY, RUN_MODE_KEY,
};
use crate::calibrate::tuning::RUN_WIDTH;
use crate::ingest_lease::{self, Guard, Share};
use candle_conversation::persistence::record::DistillMode;

/// How long the runs' task sleeps with nothing owed before it looks again: a
/// rank elsewhere in the cluster owes runs no local rank announced.
const RECHECK: Duration = Duration::from_secs(600);

/// How long a finished run waits for its turns' commit before it is marked.
const COMMIT_WAIT: Duration = Duration::from_secs(60);

/// New runs a wave takes, in widths: enough that a wave whose first new runs
/// are another member's still fills its width.
const PASS_WIDTHS: usize = 4;

/// How long a run another member began may stand still before this member
/// takes it over: far longer than any wave, so only a member gone without
/// handing its runs on leaves one that old.
const ABANDONED_AFTER: Duration = Duration::from_secs(3600);

/// Whether the runs' task has been started.
static STARTED: AtomicBool = AtomicBool::new(false);

/// The dials every run's turns run under: thinking on, the safe tools.
pub(super) fn run_dials() -> (SelectionState, ToolMode) {
    let mut selection = dial_selection(None, None, Some(true));
    apply_tools_dial(&mut selection, ToolMode::Restricted);
    (selection, ToolMode::Restricted)
}

/// Record [`CALIBRATION_BAND`] on run `conv_id`'s conversation, before the
/// round that makes its slot, which reads it. A run is a dialogue-layer
/// conversation and would otherwise decode at the dialogue's `urgent`, the
/// band of a person waiting (`calibrate::band`). Written only when it differs,
/// so a run told once is not written again each round.
fn keep_run_band(
    session: &ZendSession,
    state: &InferenceState,
    timeline: TimelineId,
    conv_id: &str,
) {
    let recorded = state
        .engine
        .conversation_metadata_value(timeline, DecodePriority::METADATA_KEY);
    if !needs_band(recorded.as_deref()) {
        return;
    }
    if let Some(Err(e)) = session.set_decode_band(conv_id, CALIBRATION_BAND) {
        tracing::warn!(
            target: "zend::calibrate",
            conv_id,
            "calibration run: its band could not be kept: {e}",
        );
    }
}

/// The run mode `timeline`'s conversation was begun under, when it is a
/// calibration run's.
pub(super) fn run_mode_of(engine: &ConversationEngine, timeline: TimelineId) -> Option<RunMode> {
    engine
        .conversation_metadata_value(timeline, RUN_MODE_KEY)
        .and_then(|v| RunMode::of_value(&v))
}

/// A run's reads of knowledge-base files among `calls`, each by its call's
/// place among them (`calibrate::experience::placement`).
pub(super) fn run_reads<'a>(
    state: &InferenceState,
    files: &RepoFiles,
    calls: impl Iterator<Item = &'a ToolCall>,
) -> Vec<(usize, PlacedRead)> {
    let conversation = state.engine.conversation();
    let schema = state.refresh_builder.schema();
    calls
        .enumerate()
        .filter_map(|(i, call)| {
            placed_read(&conversation, schema, files, &state.workspace, call).map(|r| (i, r))
        })
        .collect()
}

/// The round a run's call turn `call_turn` was, from its history's bubbles as
/// `(role, turn)`: one turn a round, so the turns answered up to it, less one.
pub(super) fn round_of(call_turn: u32, bubbles: impl Iterator<Item = (TurnRole, u32)>) -> usize {
    bubbles
        .filter(|&(role, turn)| role == TurnRole::Assistant && turn <= call_turn)
        .count()
        .saturating_sub(1)
}

impl InferenceState {
    /// Up to `limit` runs owed across every calibrated layer.
    fn owed_calibration_runs(&self, limit: usize) -> Vec<OwedRun> {
        let mut out = Vec::new();
        for (il, _) in &self.branch_layers {
            let Some(spec) = il.calibrate.as_deref() else {
                continue;
            };
            if out.len() >= limit {
                break;
            }
            out.extend(owed_runs(&self.engine, spec, limit - out.len()));
        }
        out
    }

    /// The run conversations this member holds that are not archived, by
    /// their marker's stem: a run begun and not yet marked.
    fn begun_runs(&self) -> HashMap<String, (TimelineId, String)> {
        self.engine
            .known_conversations()
            .into_iter()
            .filter(|(_, conv_id, _, archived, _)| !*archived && is_run(conv_id))
            .filter_map(|(tl, conv_id, _, _, _)| {
                let stem = conv_id.rsplit_once('-')?.0.to_string();
                Some((format!("{stem}-"), (tl, conv_id)))
            })
            .collect()
    }
}

/// A wave's runs (§3): every owed run already begun here, each to take its
/// next round, then up to `fresh` owed runs not yet begun, each to take its
/// first. Each comes with the conversation it was begun in.
pub(super) fn wave_of(
    owed: Vec<OwedRun>,
    begun: &HashMap<String, (TimelineId, String)>,
    fresh: usize,
) -> Vec<(OwedRun, Option<(TimelineId, String)>)> {
    let (going, new): (Vec<_>, Vec<_>) = owed
        .into_iter()
        .map(|run| {
            let conv = begun.get(&run_conv_stem(&run.marker)).cloned();
            (run, conv)
        })
        .partition(|(_, conv)| conv.is_some());
    going
        .into_iter()
        .chain(new.into_iter().take(fresh))
        .collect()
}

/// What one run's round came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Advance {
    /// Its round ran and it awaits its next.
    Stepped,
    /// Its last round ran and it was marked.
    Finished,
    /// Nothing ran: another member runs it, or it could not run now.
    Idle,
}

/// Start the runs' task, once, behind the load: waves while runs advance,
/// then sleep until a rank wakes it, and again.
pub(super) fn run_calibrations(session: Arc<ZendSession>, state: Arc<InferenceState>) {
    let calibrates = state
        .branch_layers
        .iter()
        .any(|(il, _)| il.calibrate.is_some());
    if !calibrates || STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    tokio::spawn(async move {
        loop {
            if crate::ingest_cancel::cancelled() || state.leaving.is_leaving() {
                return;
            }
            // The runs' phase opens behind the ingest (`experience::phase`).
            if !runs_may_go_now() {
                let _ = tokio::task::spawn_blocking(|| run_wake::wait(RECHECK)).await;
                continue;
            }
            // The table this wave's rounds read: the records the waves before
            // it, and live conversations since, stored (§3, §4).
            fold_experience(&session, &state).await;
            if !run_wave(&session, &state).await {
                let _ = tokio::task::spawn_blocking(|| run_wake::wait(RECHECK)).await;
            }
        }
    });
}

/// Whether a conversation's records teach the experience table: a run's, or a
/// live conversation's that works for a person. A service's — the battery's
/// among them — works for nobody and never does (§4).
pub(super) fn teaches(is_run: bool, has_person: bool) -> bool {
    is_run || has_person
}

/// Fold every teaching conversation's new records into the experience table
/// and publish it as the snapshot reprojections read.
async fn fold_experience(session: &Arc<ZendSession>, state: &Arc<InferenceState>) {
    let (session, state) = (Arc::clone(session), Arc::clone(state));
    let folded = tokio::task::spawn_blocking(move || {
        let ops = session.mcp().ops();
        let teaching: Vec<TimelineId> = state
            .engine
            .known_conversations()
            .into_iter()
            .filter(|(_, conv_id, _, _, _)| {
                teaches(is_run(conv_id), ops.reader_person(conv_id).is_some())
            })
            .map(|(tl, _, _, _, _)| tl)
            .collect();
        state
            .engine
            .conversation()
            .fold_experience(state.refresh_builder.schema(), &teaching)
    })
    .await;
    match folded {
        Ok(f) if f.turns > 0 => tracing::info!(
            target: "zend::calibrate",
            turns = f.turns,
            records = f.records,
            table = f.table,
            "experience folded into the table",
        ),
        Ok(_) => {}
        Err(e) => tracing::warn!(
            target: "zend::calibrate",
            "folding the experience panicked: {e}",
        ),
    }
}

/// One wave (§3): every run begun here takes its next round and new runs take
/// their first, [`RUN_WIDTH`] at once, and the wave ends when every one of its
/// rounds has. `true` when any run advanced.
async fn run_wave(session: &Arc<ZendSession>, state: &Arc<InferenceState>) -> bool {
    let width = RUN_WIDTH.count().max(1);
    let listing = Arc::clone(state);
    let Ok(wave) = tokio::task::spawn_blocking(move || {
        let owed = listing.owed_calibration_runs(usize::MAX);
        progress::global().listed(owed.len() as u64);
        wave_of(owed, &listing.begun_runs(), width * PASS_WIDTHS)
    })
    .await
    else {
        return false;
    };
    if wave.is_empty() {
        return false;
    }
    let going = wave.iter().filter(|(_, conv)| conv.is_some()).count();
    tracing::info!(
        target: "zend::calibrate",
        going,
        new = wave.len() - going,
        width,
        "calibration runs: a wave",
    );
    let stepped = AtomicUsize::new(0);
    let finished = AtomicUsize::new(0);
    futures::stream::iter(wave)
        .for_each_concurrent(width, |(run, conv)| {
            let (stepped, finished) = (&stepped, &finished);
            async move {
                if crate::ingest_cancel::cancelled() || state.leaving.is_leaving() {
                    return;
                }
                let advance = match conv {
                    Some((timeline, conv_id)) => {
                        go_on(session, state, timeline, &conv_id, &run).await
                    }
                    None => begin(session, state, &run).await,
                };
                match advance {
                    Advance::Stepped => stepped.fetch_add(1, Ordering::Relaxed),
                    Advance::Finished => finished.fetch_add(1, Ordering::Relaxed),
                    Advance::Idle => 0,
                };
            }
        })
        .await;
    let (stepped, finished) = (stepped.into_inner(), finished.into_inner());
    tracing::info!(
        target: "zend::calibrate",
        stepped,
        finished,
        "calibration runs: the wave ended",
    );
    stepped + finished > 0
}

/// Whether this member goes on with a run begun: one it wrote, or one whose
/// last turn, at `last_ms`, is [`ABANDONED_AFTER`] old at `now_ms` — its
/// member gone without handing it on.
pub(super) fn goes_on_here(ours: bool, last_ms: Option<u64>, now_ms: u64) -> bool {
    ours || last_ms
        .is_some_and(|at| now_ms.saturating_sub(at) >= ABANDONED_AFTER.as_millis() as u64)
}

/// Go on with a run already begun: its next round, resumed under its
/// conversation's claim, then marked if that was its last. A run another
/// member began is its to go on with: between rounds a run holds no claim,
/// and a run moving between members loses its knowledge base's order.
async fn go_on(
    session: &Arc<ZendSession>,
    state: &Arc<InferenceState>,
    timeline: TimelineId,
    conv_id: &str,
    run: &OwedRun,
) -> Advance {
    if session.live_turn(conv_id).is_some() {
        return Advance::Idle;
    }
    let conversation = state.engine.conversation();
    let ours = conversation
        .last_commit_oseq(timeline, conversation.node())
        .is_some();
    let last_ms = state
        .engine
        .timeline_turn_wall_ms(timeline)
        .iter()
        .map(|&(_, ms)| ms)
        .max();
    if !goes_on_here(ours, last_ms, now_ms()) {
        return Advance::Idle;
    }
    if resume::unfinished(&state.engine, timeline).is_some() {
        // A run begun before its band was recorded, or on another member, is
        // told it before this round makes its slot.
        keep_run_band(session, state, timeline, conv_id);
        if !resume_conversation(session, state, timeline, conv_id).await {
            return Advance::Idle;
        }
        if resume::unfinished(&state.engine, timeline).is_some() {
            return Advance::Stepped;
        }
    }
    finish(session, state, timeline, conv_id, &run.marker).await
}

/// The lease and the lead of a run this member begins; `None` when another
/// member runs it, it has run since it was listed, or the knowledge base no
/// longer holds its section.
fn lease_and_lead(state: &InferenceState, run: &OwedRun) -> Option<(Guard, RunMode)> {
    let guard = match ingest_lease::share_run(&run.marker) {
        Share::Mine(guard) => guard,
        Share::Left(_) => return None,
    };
    if guard.recheck()
        && state
            .engine
            .conversation_metadata_values(RUN_KEY)
            .contains(&run.marker)
    {
        return None;
    }
    // The lease is let go once a run is begun, so a run another member began
    // a moment ago is found by its conversation, not its lease.
    if state.begun_runs().contains_key(&run_conv_stem(&run.marker)) {
        return None;
    }
    let schema = state.refresh_builder.schema();
    let placed =
        state
            .engine
            .conversation()
            .read_sections(schema, &run.content_key, Some(run.lines));
    let Some(lead) = lead_from(&placed, run.section) else {
        tracing::warn!(
            target: "zend::calibrate",
            marker = %run.marker,
            "calibration run: its section is not in the knowledge base; not run",
        );
        return None;
    };
    Some((
        guard,
        RunMode {
            lead,
            rounds: run.rounds,
        },
    ))
}

/// Begin a run: its first round, its question asked as a fresh conversation
/// under its lease, then marked if that was its last.
async fn begin(session: &Arc<ZendSession>, state: &Arc<InferenceState>, run: &OwedRun) -> Advance {
    let leasing = Arc::clone(state);
    let owed = run.clone();
    let Ok(Some((lease, mode))) =
        tokio::task::spawn_blocking(move || lease_and_lead(&leasing, &owed)).await
    else {
        return Advance::Idle;
    };
    let conv_id = run_conv_id(&run.marker, now_ms());
    let timeline = timeline_for(&conv_id);
    keep_run_band(session, state, timeline, &conv_id);
    let mut stream = session
        .submit_run(run.question.clone(), conv_id.clone(), mode)
        .await;
    let mut failed: Option<String> = None;
    let mut left = false;
    while let Some(item) = stream.next().await {
        match item {
            Ok(StreamItem::Error(e)) => {
                failed.get_or_insert(e);
            }
            Ok(StreamItem::Left) => left = true,
            Ok(_) => {}
            Err(e) => {
                failed.get_or_insert(format!("{e:#}"));
            }
        }
    }
    // Begun: from here its conversation's claim keeps it this member's.
    drop(lease);
    // The member is leaving under it: the member taking the conversation
    // resumes it.
    if left {
        return Advance::Idle;
    }
    if let Some(why) = failed {
        tracing::warn!(
            target: "zend::calibrate",
            conv_id = %conv_id,
            marker = %run.marker,
            "calibration run failed; deleted, and owed again: {why}",
        );
        if let Err(e) = state.engine.tombstone_timeline(timeline) {
            tracing::warn!(
                target: "zend::calibrate",
                conv_id = %conv_id,
                "the failed calibration run could not be deleted: {e}",
            );
        }
        return Advance::Idle;
    }
    if resume::unfinished(&state.engine, timeline).is_some() {
        return Advance::Stepped;
    }
    finish(session, state, timeline, &conv_id, &run.marker).await
}

/// Mark a run whose last round is over, once its turns are committed, then
/// archive it and distill it `ProvenanceOnly`: its KV goes, its tokens,
/// signatures and experience records stay (§3.1).
async fn finish(
    session: &Arc<ZendSession>,
    state: &Arc<InferenceState>,
    timeline: TimelineId,
    conv_id: &str,
    marker: &str,
) -> Advance {
    // `None` for a run whose turns another member wrote: they arrived here
    // committed.
    let _ = session.committed_through(conv_id, COMMIT_WAIT).await;
    let finishing = Arc::clone(state);
    let marker = marker.to_string();
    let conv = conv_id.to_string();
    tokio::task::spawn_blocking(move || {
        let engine = &finishing.engine;
        let marked = engine
            .set_conversation_metadata(timeline, RUN_KEY, &marker)
            .and_then(|()| engine.set_conversation_archived(timeline, true))
            .and_then(|()| engine.distill_timeline(timeline, DistillMode::ProvenanceOnly));
        match marked {
            Ok(()) => {
                progress::global().finished();
                tracing::info!(
                    target: "zend::calibrate",
                    conv_id = %conv,
                    marker = %marker,
                    "calibration run finished",
                );
                Advance::Finished
            }
            Err(e) => {
                tracing::warn!(
                    target: "zend::calibrate",
                    conv_id = %conv,
                    marker = %marker,
                    "the finished calibration run could not be marked: {e}",
                );
                Advance::Idle
            }
        }
    })
    .await
    .unwrap_or(Advance::Idle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_conversation::files::SectionKey;
    use candle_conversation::projection::{
        OptionalState, NO_THINK_SELECTOR, TOOLS_ENABLED_SELECTOR,
    };

    fn owed(turn: u32) -> OwedRun {
        let marker = format!("experience|1|6|{turn}|code_reading|ab|v8:a.rs@01#1-40");
        OwedRun {
            calibration: TimelineId::from_raw(9).unwrap(),
            turn,
            question: format!("q{turn}"),
            section: SectionKey(4),
            content_key: "v8:a.rs@01".into(),
            lines: (1, 40),
            rounds: 6,
            marker,
        }
    }

    /// **A wave takes every run begun, then new runs up to its room**: a run
    /// begun is never left for room, and new ones come in the order owed.
    #[test]
    fn a_wave_takes_every_run_begun_then_new_ones() {
        let runs: Vec<OwedRun> = (0..5).map(owed).collect();
        let tl = TimelineId::from_raw(70).unwrap();
        let begun: HashMap<String, (TimelineId, String)> = [3, 1]
            .iter()
            .map(|&t| {
                let conv_id = run_conv_id(&runs[t].marker, 1);
                (run_conv_stem(&runs[t].marker), (tl, conv_id))
            })
            .collect();
        let wave = wave_of(runs.clone(), &begun, 2);
        let turns: Vec<(u32, bool)> = wave.iter().map(|(r, c)| (r.turn, c.is_some())).collect();
        assert_eq!(turns, vec![(1, true), (3, true), (0, false), (2, false)]);
        let none = wave_of(runs, &begun, 0);
        assert_eq!(none.len(), 2, "room for no new run still takes those begun");
    }

    /// **Runs and a person's conversations teach; a service's never does.**
    #[test]
    fn runs_and_peoples_conversations_teach() {
        assert!(teaches(true, false));
        assert!(teaches(false, true));
        assert!(!teaches(false, false));
    }

    /// **A member goes on with its own runs, and another's only once it is
    /// abandoned.**
    #[test]
    fn a_member_goes_on_with_its_own_runs() {
        let hour = 3_600_000;
        assert!(goes_on_here(true, None, 10));
        assert!(goes_on_here(true, Some(5), 10));
        assert!(!goes_on_here(false, Some(10 * hour - 1), 11 * hour - 2));
        assert!(goes_on_here(false, Some(10 * hour), 11 * hour));
        assert!(!goes_on_here(false, None, 11 * hour));
    }

    /// **A run's call turn is the round of the turns answered through it**:
    /// one turn a round, the user's bubble of each not counted, a later turn
    /// not counted.
    #[test]
    fn a_call_turns_round_is_its_turns_answered() {
        let bubbles = [
            (TurnRole::User, 0),
            (TurnRole::Assistant, 0),
            (TurnRole::User, 1),
            (TurnRole::Assistant, 1),
            (TurnRole::User, 2),
            (TurnRole::Assistant, 2),
        ];
        assert_eq!(round_of(0, bubbles.into_iter()), 0);
        assert_eq!(round_of(2, bubbles.into_iter()), 2);
        assert_eq!(round_of(1, bubbles.into_iter()), 1);
        assert_eq!(round_of(0, std::iter::empty()), 0);
    }

    /// **A run's turns run thinking on, with the safe tools.**
    #[test]
    fn a_run_thinks_with_the_safe_tools() {
        let (selection, mode) = run_dials();
        assert_eq!(mode, ToolMode::Restricted);
        assert_eq!(
            selection.optional(NO_THINK_SELECTOR),
            Some(OptionalState::Absent)
        );
        assert_eq!(
            selection.optional(TOOLS_ENABLED_SELECTOR),
            Some(OptionalState::Present)
        );
    }
}
