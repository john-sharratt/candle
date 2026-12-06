//! A first reading's choice of the knowledge base
//! (`docs/provenance_selection_v2.md` §3.1, §9.10): the question read alone,
//! on the view the first reading prefilled, through the three phases.
//!
//! The question window is the turn's user half, as the probe's `question`
//! rows hold it. Its raw Q and K come off the view's R16 blocks — its
//! admission leaves it native for exactly this (`seal_first_reading_natively`) — and the
//! phases' launches run here, on the scheduler thread, where the gallery arena
//! is. A question past the lock kernel's rows is read by its head. With no
//! arena nothing can be scored, and the knowledge base is chosen empty.

use super::*;
use crate::provenance::gallery_arena::LOCK_QUESTION_ROWS;
use crate::provenance::sig_v2::active_params;
use crate::provenance::three_phase::chosen::FilesChoice;
use crate::provenance::three_phase::run::Captured;

/// The question tokens the phases read of a question of `question` rows with
/// `q_tokens` and `k_tokens` captured: as many as all three hold, at most the
/// lock kernel's [`LOCK_QUESTION_ROWS`].
pub(super) fn question_tokens(question: usize, q_tokens: usize, k_tokens: usize) -> usize {
    question.min(q_tokens).min(k_tokens).min(LOCK_QUESTION_ROWS)
}

impl Scheduler {
    /// Choose the knowledge base of `policy`'s target for the question
    /// `question` holds — its rows, the view `view_id`'s blocks from
    /// `turn_start` holding its tokens.
    pub(super) fn choose_first_reading_files(
        &self,
        view_id: SequenceId,
        turn_start: usize,
        question: &[ProbeRows],
        policy: &ReprojectionPolicy,
    ) -> Result<FilesChoice, ConversationError> {
        let fail = |m: String| ConversationError::Other(format!("first reading: {m}"));
        let schema = policy.projection.schema();
        let target = policy.target.timeline;
        let Some(arena) = self.gallery_arena.as_deref() else {
            policy.substrate.update(|s| s.files_choose(target, &[]));
            return Ok(FilesChoice::default());
        };
        let params =
            active_params().ok_or_else(|| fail("no signature parameters published".into()))?;
        let q_hi = (turn_start + question.len().div_ceil(self.chunk_size))
            .min(self.session.sequence_block_count(view_id.0).unwrap_or(0));
        let (q, k) = self
            .gather_probe_qk(view_id, (turn_start, q_hi))
            .ok_or_else(|| {
                fail(format!(
                    "view {view_id}'s question holds no R16 Q and K to read"
                ))
            })?;
        let n = question_tokens(question.len(), q.tokens(), k.tokens());
        if n == 0 {
            policy.substrate.update(|s| s.files_choose(target, &[]));
            return Ok(FilesChoice::default());
        }
        let captured = Captured::of(question[..n].to_vec(), &q, &k, params, n)
            .map_err(ConversationError::Model)?;
        policy
            .substrate
            .choose_files(schema, target, captured, params, arena)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The phases read the question's head**: as many tokens as the rows,
    /// the Q and the K all hold, never past the lock kernel's rows.
    #[test]
    fn the_phases_read_what_every_capture_holds() {
        assert_eq!(question_tokens(40, 64, 64), 40);
        assert_eq!(question_tokens(40, 32, 64), 32);
        assert_eq!(question_tokens(40, 64, 30), 30);
        assert_eq!(question_tokens(500, 512, 512), LOCK_QUESTION_ROWS);
        assert_eq!(question_tokens(0, 64, 64), 0);
    }
}
