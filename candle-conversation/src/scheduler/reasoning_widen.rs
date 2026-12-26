//! The knowledge base widened by the turn's reasoning
//! (`docs/provenance_selection_v2.md` §3.1, §9.10).
//!
//! A question's first reading chooses the knowledge base from the question
//! alone, and that choice fills the range. The reasoning then names files the
//! question does not, so at a reprojection the decode's newest tokens are read
//! as a probe window: phase 1 locks and matches the window's own rows and
//! tokens against every file section, and phases 2 and 3 attend with the
//! question's keys and queries, held from its first reading for the turn
//! ([`Captured::reasoning`]). What that places and the files set does not hold
//! joins it ([`Conversation::widen_files`]), at the top of the set's order, so
//! the next boundary's residency (`kb_residency`) keeps it hot and has the
//! shadow scan rate it, and a decode step admits it into the range when the
//! reasoning reads it as hard as what is placed (`section_step`).
//!
//! The first window is read once the reasoning is [`EARLY_REASONING`] tokens
//! in — the early-reasoning window — and each later one [`REASONING_EVERY`]
//! tokens after the last. Each is the decode's last [`QUESTION_WINDOW`]
//! tokens, the most phase 1 reads of a question. The count is the turn's: a
//! question answered over tool rounds is a decode a round, each of a few
//! hundred tokens, and each round's windows count from its own first token.
//!
//! The phases run on a thread of their own, a turn's one at a time: only
//! their launches go to the wave thread ([`RemotePhases`]), so a widening
//! holds the decodes for its three launches and not for its pool, its exact
//! matches or its placement.
//!
//! [`Conversation::widen_files`]: crate::projection::Conversation::widen_files

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use super::remote_arena::RemoteArena;
use super::*;
use crate::files::experience_table::reading_of;
use crate::persistence::identity::now_ms;
use crate::projection::{Conversation, ExperienceRecord, SpanPart, TimelineId, WindowSpan};
use crate::provenance::sig_v2::{active_params, SigParams};
use crate::provenance::three_phase::question_window::QUESTION_WINDOW;
use crate::provenance::three_phase::run::Captured;
use crate::provenance::ProbeRows;

/// Decoded tokens before the first window is read: the early-reasoning
/// window, the reasoning's first [`QUESTION_WINDOW`].
pub(super) const EARLY_REASONING: usize = QUESTION_WINDOW;

/// Decoded tokens between one window and the next.
pub(super) const REASONING_EVERY: usize = 256;

/// Where a turn's reasoning windows stand.
#[derive(Debug, Clone, Default)]
pub(in crate::scheduler) struct Widening {
    /// The decoded tokens when the last window was read; `None` before the
    /// first.
    last: Option<usize>,
    /// A window's phases are running.
    busy: Arc<AtomicBool>,
}

impl Widening {
    /// Whether a window is due at `decoded` tokens and none is running.
    fn due(&self, decoded: usize) -> bool {
        !self.busy.load(Ordering::Acquire) && window_due(self.last, decoded)
    }

    /// A new turn's decode begins: its windows count from its own first
    /// token, so its early-reasoning window is due again at
    /// [`EARLY_REASONING`]. A window still running keeps running.
    fn new_turn(&mut self) {
        self.last = None;
    }

    /// A window is read at `decoded` tokens: the hold its phases keep while
    /// they run, which frees the next window when it is dropped.
    #[must_use]
    fn start(&mut self, decoded: usize) -> Running {
        self.last = Some(decoded);
        self.busy.store(true, Ordering::Release);
        Running(Arc::clone(&self.busy))
    }
}

/// A running window's hold on its slot's [`Widening`]. Dropping it clears the
/// flag, so the next window is due however the phases end: done, failed,
/// unwound by a panic, or never started because their thread could not be.
pub(in crate::scheduler) struct Running(Arc<AtomicBool>);

impl Drop for Running {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Whether a window is due at `decoded` tokens when the last was read at
/// `last`: the first once the reasoning is [`EARLY_REASONING`] in, each next
/// [`REASONING_EVERY`] after the one before.
pub(super) fn window_due(last: Option<usize>, decoded: usize) -> bool {
    match last {
        None => decoded >= EARLY_REASONING,
        Some(at) => decoded >= at + REASONING_EVERY,
    }
}

/// The last `n` of `rows` and of `ids`, `n` the most both hold, up to
/// `most`: a window's rows end at the slot's last forwarded token and its ids
/// at the decode's last sampled one, so the two meet at the end. Phase 1's
/// exact matches read the ids as the window's words, not row by row.
pub(super) fn window_tail<T: Clone>(rows: &[T], ids: &[u32], most: usize) -> (Vec<T>, Vec<u32>) {
    let n = rows.len().min(ids.len()).min(most);
    (
        rows[rows.len() - n..].to_vec(),
        ids[ids.len() - n..].to_vec(),
    )
}

impl Scheduler {
    /// Read a window of `view`'s reasoning, when one is due, and widen its
    /// target's knowledge base by it on a thread of its own. `slot` is the
    /// slot the view decodes on, whose state holds the turn's question;
    /// `turn_boundary`, that this is the turn's first reprojection, whose
    /// windows then count from the turn's own start. Does nothing for a turn
    /// with no question held, no decode, or no way to reach this thread's
    /// arena.
    pub(super) fn widen_by_reasoning(
        &mut self,
        view: SequenceId,
        slot: SequenceId,
        policy: &ReprojectionPolicy,
        turn_boundary: bool,
    ) {
        // Each tool round is a decode of its own, a few hundred tokens: counted
        // from an earlier turn's last window, no round would ever reach its
        // next one.
        if turn_boundary {
            if let Some(state) = self.slot_projection_state.get_mut(&slot) {
                state.widening.new_turn();
            }
        }
        let Some(decoded) = self
            .active_decodes
            .get(&view)
            .map(|d| d.generated_tokens.len())
        else {
            return;
        };
        let Some(question) = self
            .slot_projection_state
            .get(&slot)
            .filter(|s| s.widening.due(decoded))
            .and_then(|s| s.question.clone())
        else {
            return;
        };
        let (Some(tx), Some(params)) = (
            self.request_tx.as_ref().and_then(|w| w.upgrade()),
            active_params(),
        ) else {
            return;
        };
        // The window: the newest decoded tokens the slot holds, its rows read
        // off the blocks that hold them.
        let held = self.session.sequence_block_count(view.0).unwrap_or(0);
        let from = held.saturating_sub(QUESTION_WINDOW.div_ceil(self.chunk_size) + 1);
        let rows = self.gather_probe_rows(view, (from, held));
        let ids = &self.active_decodes[&view].generated_tokens;
        let whole = rows.clone();
        let (rows, ids) = window_tail(&rows, ids, QUESTION_WINDOW);
        let own = self.own_capture(view, policy, (from, held), &whole, &ids, params);
        // The window's rows, kept for experience's signature scan after its
        // phases take them.
        let probe = rows.clone();
        // The decoded tokens the window reads: its experience record's span.
        let span = WindowSpan {
            part: SpanPart::Decoded,
            start: decoded.saturating_sub(ids.len()) as u32,
            end: decoded as u32,
        };
        let window = match Captured::reasoning(&question, rows, ids) {
            Ok(w) => w,
            Err(e) => {
                tracing::debug!(view = view.0, decoded, error = %e,
                    "reasoning window: none read");
                return;
            }
        };
        let Some(state) = self.slot_projection_state.get_mut(&slot) else {
            return;
        };
        let running = state.widening.start(decoded);
        let experience = state.experience.clone();
        // The turn the window's record belongs to: dropped if the turn ends
        // before the window's phases do.
        let turn = experience.turn();
        let target = policy.target.timeline;
        let conversation = policy.substrate.clone();
        // Where the reasoning stands as the window is taken: its record's
        // reading.
        let (reading, standing) = conversation
            .read()
            .files_set_of(target)
            .map(|set| (reading_of(set), set.standing()))
            .unwrap_or_default();
        let projection = Arc::clone(&policy.projection);
        let spawned = std::thread::Builder::new()
            .name("reasoning-widen".into())
            .spawn(move || {
                // Held to the end of the window's work, and dropped with the
                // closure where the thread does not start.
                let _running = running;
                let t = Instant::now();
                let widened = conversation.widen_files(
                    projection.schema(),
                    target,
                    window,
                    params,
                    &RemotePhases(&tx),
                );
                match widened {
                    Ok(w) => {
                        // What the window ranked, pending on the slot until the
                        // turn's seal (`experience_pending`).
                        let capture = own
                            .as_ref()
                            .and_then(|own| keep_window(&conversation, target, own));
                        experience.push_in(
                            turn,
                            ExperienceRecord::pending(span, &w.choice.ranked, &reading)
                                .standing_on(&standing, capture),
                        );
                        tracing::info!(
                            target: "candle_conversation::provenance",
                            decoded,
                            files = w.choice.files.len(),
                            joined = w.joined.len(),
                            ms = t.elapsed().as_millis() as u64,
                            lock_ms = w.choice.timings.lock_ms as u64,
                            placed = %w.choice.files.join(" "),
                            "a reasoning window widened the knowledge base by the three phases"
                        )
                    }
                    Err(e) => tracing::warn!(
                        target: "candle_conversation::provenance",
                        decoded,
                        error = %e,
                        "a reasoning window could not widen the knowledge base"
                    ),
                }
                // Beside the phases: the window against the stored reasoning
                // it may resemble (`files::experience_table::by_signature`).
                let stored = !conversation.experience_table().cases().is_empty();
                if let Some(arena) = stored.then(|| RemoteArena::connect(&tx)).flatten() {
                    let t = Instant::now();
                    let by = conversation.propose_by_signature(
                        projection.schema(),
                        target,
                        &probe,
                        &arena,
                    );
                    if by.proposed > 0 {
                        tracing::info!(
                            target: "candle_conversation::provenance",
                            way = "signature",
                            decoded,
                            cases = by.cases,
                            proposed = by.proposed,
                            joined = by.joined,
                            ms = t.elapsed().as_millis() as u64,
                            "experience proposed sections",
                        );
                    }
                }
            });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "reasoning window: its thread could not start");
        }
    }
}

/// Keep `window` of `target`'s, when that conversation keeps its windows; the
/// name its record gives it. A window that cannot be written is said and lost:
/// the turn it was taken in goes on.
pub(super) fn keep_window(
    conversation: &Conversation,
    target: TimelineId,
    window: &Captured,
) -> Option<u64> {
    conversation
        .windows
        .write(target, window, now_ms())
        .unwrap_or_else(|e| {
            tracing::error!(
                target_timeline = target.raw(),
                "a window could not be kept: {e}"
            );
            None
        })
}

impl Scheduler {
    /// The window's own Q and K, `ids` the tokens it reads and `rows` its blocks'
    /// rows, for a conversation that keeps its windows: the phases attend with
    /// the question's, so nothing else reads them.
    fn own_capture(
        &self,
        view: SequenceId,
        policy: &ReprojectionPolicy,
        blocks: (usize, usize),
        rows: &[ProbeRows],
        ids: &[u32],
        params: &SigParams,
    ) -> Option<Captured> {
        if !policy.substrate.windows.keeps(policy.target.timeline) {
            return None;
        }
        let (q, k) = self.gather_probe_qk(view, blocks)?;
        let end = rows.len().min(q.tokens()).min(k.tokens());
        let tokens = end.checked_sub(ids.len())?..end;
        match Captured::of(&rows[..end], &q, &k, params, tokens, ids) {
            Ok(own) => Some(own),
            Err(e) => {
                tracing::error!(view = view.0, "a window's own Q and K were not read: {e}");
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The first window is the early reasoning's, each next 256 tokens
    /// on**: none before 64 decoded tokens, the first at 64; after one read
    /// at 70, none until 326.
    #[test]
    fn windows_fall_early_then_every_256() {
        assert!(!window_due(None, 63));
        assert!(window_due(None, 64));
        assert!(!window_due(Some(70), 325));
        assert!(window_due(Some(70), 326));
    }

    /// **A window running holds the next**: due at 64, started, not due
    /// again while busy even past 256 on; free once its hold is dropped.
    #[test]
    fn a_running_window_holds_the_next() {
        let mut w = Widening::default();
        assert!(w.due(64));
        let running = w.start(64);
        assert!(!w.due(400));
        drop(running);
        assert!(w.due(400));
        assert!(!w.due(300));
    }

    /// **A window whose phases panic frees the next.** A window that ends
    /// normally frees the next, as before: started at 64, held on its thread
    /// to the end, the next is due at 320 and not at 319. One whose thread
    /// panics while it holds does the same: the flag reads false and the
    /// window at 576 is due, where a flag cleared by the thread's last
    /// statement stays set and no later window is ever due.
    #[test]
    fn a_window_that_panics_frees_the_next() {
        let mut w = Widening::default();
        let running = w.start(64);
        assert!(!w.due(320));
        let done = std::thread::spawn(move || {
            let _running = running;
        })
        .join();
        assert!(done.is_ok());
        assert!(!w.busy.load(Ordering::Acquire));
        assert!(!w.due(319));
        assert!(w.due(320));

        let running = w.start(320);
        assert!(w.busy.load(Ordering::Acquire));
        assert!(!w.due(576));
        let panicked = std::thread::spawn(move || {
            let _running = running;
            panic!("the window's phases panic");
        })
        .join();
        assert!(panicked.is_err());
        assert!(!w.busy.load(Ordering::Acquire));
        assert!(!w.due(575));
        assert!(w.due(576));
    }

    /// **Each turn's windows count from its own start**: a tool round after a
    /// turn whose window was read at 66 decodes 200 tokens — never the 322 the
    /// last window would put the next at — and its early window is due at 64
    /// once its turn begins.
    #[test]
    fn each_turns_windows_count_from_its_own_start() {
        let mut w = Widening::default();
        let _ = w.start(66);
        w.busy.store(false, Ordering::Release);
        assert!(
            !w.due(200),
            "counted from the last turn, a round never reaches one"
        );
        w.new_turn();
        assert!(!w.due(63));
        assert!(w.due(64));
    }

    /// **A window is the tail both hold, up to the most**: five rows and
    /// three ids meet at their ends as three; four of each cut to the last
    /// two.
    #[test]
    fn a_window_is_the_tail_both_hold() {
        assert_eq!(
            window_tail(&[1, 2, 3, 4, 5], &[30, 40, 50], 64),
            (vec![3, 4, 5], vec![30, 40, 50])
        );
        assert_eq!(
            window_tail(&[1, 2, 3, 4], &[10, 20, 30, 40], 2),
            (vec![3, 4], vec![30, 40])
        );
        assert_eq!(window_tail::<u8>(&[], &[1], 64), (vec![], vec![]));
    }
}
