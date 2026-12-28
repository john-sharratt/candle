//! The question a first reading chooses its knowledge base by
//! (`docs/provenance_selection_v2.md` §3.1, §9.10): read alone, off the view
//! the first reading prefilled, for the three phases (`first_files`).
//!
//! The question is the last [`QUESTION_WINDOW`] tokens of the turn's user half
//! ([`question_window`]), so whatever frames it — the turn's header, a standing
//! instruction ahead of it — is read only as far as the window reaches back.
//! One too short to rank by is read behind the tail of the question the slot
//! read before it ([`borrowed`]).
//! Its lock rows and raw K come off the view's R16 blocks — its admission
//! leaves it native for exactly this (`seal_first_reading_natively`) — and its
//! index queries are those the model kept of the last rows it read.
//! With no arena nothing can be scored, and there is no question to read.
//!
//! [`QUESTION_WINDOW`]: crate::provenance::three_phase::question_window::QUESTION_WINDOW

use std::ops::Range;

use super::first_files::first_reading_error;
use super::*;
use crate::provenance::sig_v2::active_params;
use crate::provenance::three_phase::question_window::{borrowed, question_window};
use crate::provenance::three_phase::run::Captured;

/// Where the question at turn tokens `window` sits in blocks of `chunk`
/// tokens: the blocks, counted from the turn's first, that hold it, and how
/// many of their leading tokens come before it.
pub(super) fn window_blocks(window: &Range<usize>, chunk: usize) -> (Range<usize>, usize) {
    let first = window.start / chunk;
    (
        first..window.end.div_ceil(chunk),
        window.start - first * chunk,
    )
}

impl Scheduler {
    /// The question of the first reading that stands on `view_id`, with the
    /// turn's policy: `None` in it when there is no question to rank by, or no
    /// arena to rank it on. `None` when no first reading waits on the view.
    #[allow(clippy::type_complexity)]
    pub(super) fn first_question(
        &self,
        view_id: SequenceId,
    ) -> Option<Result<(ReprojectionPolicy, Option<Captured>), ConversationError>> {
        let prefill = self.awaiting_opening(view_id).filter(|p| p.work.rereads)?;
        let Some(policy) = prefill.work.reprojection.clone() else {
            let why = format!("view {view_id} carries no reprojection policy");
            return Some(Err(first_reading_error(why)));
        };
        let question = self.captured_question(view_id, &prefill.work.tokens);
        Some(question.map(|q| (policy, q)))
    }

    /// The question of `view_id`'s turn, whose prefill is `turn_tokens`, as the
    /// phases read it.
    fn captured_question(
        &self,
        view_id: SequenceId,
        turn_tokens: &[u32],
    ) -> Result<Option<Captured>, ConversationError> {
        let fail = |why: String| first_reading_error(why);
        if self.gallery_arena.is_none() {
            return Ok(None);
        }
        let view = self
            .turn_views
            .get(&view_id)
            .ok_or_else(|| fail(format!("missing view state {view_id}")))?;
        let params =
            active_params().ok_or_else(|| fail("no signature parameters published".into()))?;
        let window = question_window(view.question_tokens);
        let (blocks, skip) = window_blocks(&window, self.chunk_size);
        let held = self.session.sequence_block_count(view_id.0).unwrap_or(0);
        let start = view.turn_start_parent_blocks;
        let range = (start + blocks.start, (start + blocks.end).min(held));
        let rows = self.gather_probe_rows(view_id, range);
        let (_, k) = self
            .gather_probe_qk(view_id, range)
            .ok_or_else(|| fail(format!("view {view_id}'s question holds no R16 K to read")))?;
        let end = (skip + window.len()).min(rows.len()).min(k.tokens());
        if end <= skip {
            return Ok(None);
        }
        // The question's token ids: the turn's prefill from the window's
        // first token, one for each token read.
        let ids_at = window.start..window.start + (end - skip);
        let ids = turn_tokens.get(ids_at.clone()).ok_or_else(|| {
            fail(format!(
                "the question's tokens {ids_at:?} run past the turn's {}",
                turn_tokens.len()
            ))
        })?;
        // Its index queries are the slot's newest rows less those after it.
        let after = self.tokens_from_block(view_id, range.0).saturating_sub(end);
        let queries = self.gather_index_queries(view_id, end - skip, after);
        let captured = Captured::of(&rows, &k, queries, params, skip..end, ids)
            .map_err(ConversationError::Model)?;
        // One too short to rank by is read behind the question the slot read
        // before it.
        let earlier = self
            .slot_projection_state
            .get(&view.parent_id)
            .and_then(|s| s.question.clone());
        let Some(earlier) = earlier else {
            return Ok(Some(captured));
        };
        let take = borrowed(captured.n, earlier.n);
        captured
            .behind(&earlier, take)
            .map(Some)
            .map_err(ConversationError::Model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The question's blocks and its offset in them**: a window inside one
    /// block, one across two, one starting on a block's edge.
    #[test]
    fn a_window_is_found_in_its_blocks() {
        assert_eq!(window_blocks(&(0..20), 32), (0..1, 0));
        assert_eq!(window_blocks(&(36..100), 32), (1..4, 4));
        assert_eq!(window_blocks(&(64..128), 32), (2..4, 0));
        assert_eq!(window_blocks(&(1..65), 32), (0..3, 1));
    }
}
