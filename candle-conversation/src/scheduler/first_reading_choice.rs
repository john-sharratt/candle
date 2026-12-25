//! A first reading's choice of the knowledge base
//! (`docs/provenance_selection_v2.md` §3.1, §9.10): the question read alone,
//! on the view the first reading prefilled, through the three phases.
//!
//! The question is the last [`QUESTION_WINDOW`] tokens of the turn's user half
//! ([`question_window`]), so whatever frames it — the turn's header, a standing
//! instruction ahead of it — is read only as far as the window reaches back.
//! One too short to rank by is read behind the tail of the question the slot
//! read before it ([`borrowed`]).
//! Its lock rows, raw Q and raw K come off the view's R16 blocks — its
//! admission leaves it native for exactly this (`seal_first_reading_natively`)
//! — and the phases' launches run here, on the scheduler thread, where the
//! gallery arena is. With no arena nothing can be scored, and the knowledge
//! base is chosen empty.
//!
//! [`QUESTION_WINDOW`]: crate::provenance::three_phase::question_window::QUESTION_WINDOW

use std::ops::Range;
use std::sync::Arc;

use super::*;
use crate::provenance::sig_v2::active_params;
use crate::provenance::three_phase::chosen::FilesChoice;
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
    /// Choose the knowledge base of `policy`'s target for the question of the
    /// view `view_id`'s turn, which begins at block `turn_start` with a user
    /// half of `user_half` tokens; `turn_tokens` are the turn's prefill. With
    /// the choice, the question as captured, which the turn's reasoning
    /// windows attend with (`reasoning_widen`); `None` when there was no
    /// question to read. `earlier` is the question the slot read before this
    /// one, as captured, which a short question is read behind.
    pub(super) fn choose_first_reading_files(
        &self,
        view_id: SequenceId,
        turn_start: usize,
        user_half: usize,
        turn_tokens: &[u32],
        policy: &ReprojectionPolicy,
        earlier: Option<&Captured>,
    ) -> Result<(FilesChoice, Option<Arc<Captured>>), ConversationError> {
        let fail = |m: String| ConversationError::Other(format!("first reading: {m}"));
        let schema = policy.projection.schema();
        let target = policy.target.timeline;
        let Some(arena) = self.gallery_arena.as_deref() else {
            policy.substrate.update(|s| s.files_choose(target, &[]));
            return Ok((FilesChoice::default(), None));
        };
        let params =
            active_params().ok_or_else(|| fail("no signature parameters published".into()))?;
        let window = question_window(user_half);
        let (blocks, skip) = window_blocks(&window, self.chunk_size);
        let held = self.session.sequence_block_count(view_id.0).unwrap_or(0);
        let range = (
            turn_start + blocks.start,
            (turn_start + blocks.end).min(held),
        );
        let rows = self.gather_probe_rows(view_id, range);
        let (q, k) = self.gather_probe_qk(view_id, range).ok_or_else(|| {
            fail(format!(
                "view {view_id}'s question holds no R16 Q and K to read"
            ))
        })?;
        let end = (skip + window.len())
            .min(rows.len())
            .min(q.tokens())
            .min(k.tokens());
        if end <= skip {
            policy.substrate.update(|s| s.files_choose(target, &[]));
            return Ok((FilesChoice::default(), None));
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
        let mut captured = Captured::of(&rows, &q, &k, params, skip..end, ids)
            .map_err(ConversationError::Model)?;
        if let Some(earlier) = earlier {
            let take = borrowed(captured.n, earlier.n);
            captured = captured
                .behind(earlier, take, params.n_kv_head)
                .map_err(ConversationError::Model)?;
        }
        let question = Arc::new(captured.clone());
        let choice = policy
            .substrate
            .choose_files(schema, target, captured, params, arena)?;
        Ok((choice, Some(question)))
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
