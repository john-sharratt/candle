//! The prefill-to-decode handoff: a checkpoint for a finished prefill the
//! decode floor cannot carry (`docs/prefill_decode_handoff.md`).
//!
//! A turn whose prefill finishes is handed to decode at once, and its K/V and
//! recurrent store go on holding device ground from that moment. When the card
//! is already below the decode floor, that turn's decode is one more the
//! floor cannot carry: it holds VRAM and gets no airtime. The handoff instead
//! checkpoints it — the turn's own K/V moves to warm memory, its recurrent
//! store is exported and parked, and its first sample waits beside them — and
//! the engine resumes it, oldest first, as soon as the floor holds with its
//! bytes back on the card. While any turn is checkpointed, no new work is
//! admitted: a prompt already paid for is finished before another is begun.
//!
//! - `park`: judging a finished prefill and checkpointing it.
//! - `auto`: the periods the engine starts, sizes and stops on its own.
//! - `phase`: background work alternating between prefill and decode phases.
//! - `resume`: bringing a checkpointed turn back and handing it to decode.
//! - `tests`: the judgment's arithmetic.

use flume::Sender;

use super::first_samples::FinishedPrefill;
use super::*;

mod auto;
mod park;
mod phase;
mod resume;
#[cfg(test)]
mod tests;

pub(in crate::scheduler) use auto::AutoPeriods;
use phase::Phase;
pub(in crate::scheduler) use phase::{is_background, PhaseClock};

/// A turn checkpointed at its prefill's end, waiting for the decode floor.
pub(in crate::scheduler) struct ParkedTurn {
    /// The turn, as its prefill finished it — its work already names the view
    /// it ran on, which is gone; resume names the view it carves.
    finished: FinishedPrefill,
    /// The first token the prefill's last wave sampled, and what it was taken
    /// with.
    sampled: FirstSampled,
    /// The view's metadata as it stood: the parent, and the block the turn's
    /// own content starts at.
    view: ViewState,
    /// The turn's own K/V from `view.turn_start_parent_blocks` on, per layer,
    /// in warm memory.
    warm: Vec<SealedSequence>,
    /// The parent's recurrent store as the turn's prefill left it, when it was
    /// parked; `None` for a model that carries none, or a store the model kept.
    recurrent: Option<(u64, Arc<[ExportedLayerState]>)>,
    /// The bytes the turn's K/V takes back on the card.
    bytes: u64,
}

impl ParkedTurn {
    /// The parent slot the turn belongs to.
    pub(in crate::scheduler) fn parent(&self) -> SequenceId {
        self.view.parent_id
    }

    /// The turn as a waiting caller knows it — the view its prefill ran on,
    /// which stays its key while it is checkpointed — and the channel that
    /// caller waits on, so the wait reporter (`prefill_wait`) can tell it it
    /// still waits.
    pub(in crate::scheduler) fn waiter(&self) -> (SequenceId, &Sender<TurnEvent>) {
        (self.finished.work.sequence_id, &self.finished.work.event_tx)
    }

    /// Its prompt's tokens.
    pub(in crate::scheduler) fn prompt_tokens(&self) -> usize {
        self.finished.work.tokens.len()
    }
}

/// Whether a finished prefill is checkpointed at the handoff rather than handed
/// to decode: it is large enough to be worth the round trip, the decode floor
/// does not hold now, and `draw` — uniform on `[0, 1)` — falls under `chance`.
pub(super) fn parks(
    prompt_tokens: usize,
    large_tokens: usize,
    chance: f64,
    floor_holds: bool,
    draw: f64,
) -> bool {
    prompt_tokens >= large_tokens && !floor_holds && draw < chance
}

/// Whether the oldest checkpointed turn resumes now: the floor holds with its
/// bytes back, the decode set has room for it under `ceiling`
/// ([`decode_ceiling`]) — or nothing decodes at all, so nothing else will ever
/// free the ground it waits for.
pub(super) fn resumes(floor_holds_after: bool, decodes: usize, ceiling: usize) -> bool {
    decodes == 0 || (floor_holds_after && decodes < ceiling)
}

/// The most background decodes resumed into the decode set: `cap`
/// (`scheduler.decode_width`), or — while the expert cache has `missed` in the
/// last window — the width this card has measured stepping the most decodes a
/// second (`best`, `step_census::WidthSteps::best_width`) and half again, at
/// least [`EXPLORE`] more, so a card on which wider pays keeps finding it.
///
/// **Past the width a missing cache can serve, a decode more is slower for
/// every decode.** The decode model prices a miss by residency alone, and
/// residency stays put as turns are added; but each turn routes its own
/// experts, and on a card that cannot hold them all the cache churns them out
/// from under one another. On WhiteWorld (2026-12-17) 19 decodes stepped in
/// 300 ms at 68% hits — 63 a second — and 40 in 850 ms at 40%, 47 a second;
/// each decode period resumed every checkpointed turn, 76 at once. A card
/// whose cache holds every expert misses nothing, and keeps `cap`.
pub(super) fn decode_ceiling(best: Option<usize>, missed: bool, cap: usize) -> usize {
    match (missed, best) {
        (true, Some(b)) => b.saturating_add((b / 2).max(EXPLORE)).min(cap),
        _ => cap,
    }
}

/// The fewest decodes [`decode_ceiling`] lets in past the best width measured.
const EXPLORE: usize = 8;

impl Scheduler {
    /// Whether a turn on `parent` is checkpointed at its handoff.
    pub(in crate::scheduler) fn parked_on(&self, parent: SequenceId) -> bool {
        self.parked_turns.iter().any(|p| p.parent() == parent)
    }

    /// Log `seq`'s per-position coverage — the tokens its QSA index can
    /// select over — against the K/V it holds, at `step` of a checkpoint or a
    /// resume: a step that leaves the two apart is the step that lost the
    /// index (`docs/prefill_decode_handoff.md` §3.1).
    fn coverage_at(&self, step: &'static str, seq: SequenceId) {
        let held = self.session.sequence_position(seq.0).unwrap_or(0);
        let coverage = self.model.positional_coverage(seq.0);
        tracing::debug!(
            target: "candle_conversation::scheduler::handoff",
            step,
            seq = seq.0,
            held,
            coverage = ?coverage,
            "prefill handoff coverage"
        );
    }
}
