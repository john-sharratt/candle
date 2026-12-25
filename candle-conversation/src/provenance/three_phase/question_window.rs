//! The tokens of a turn the three phases read as its question
//! (`docs/provenance_selection_v2.md` §3.1, §9.10): the last
//! [`QUESTION_WINDOW`] tokens of its user half.
//!
//! A user half ends with what is asked. Whatever precedes it — the turn's own
//! header, a standing instruction, pasted context — is the same for every
//! question it frames, so the window is anchored on the half's end: a short
//! message is read whole, a long one by its tail.
//!
//! A message too short to rank by — "why?", "continue" — asks about what was
//! asked before it, so one under [`SHORT_QUESTION`] tokens is read behind the
//! tail of the question before it ([`borrowed`]).

use std::ops::Range;

use crate::provenance::gallery_arena::LOCK_QUESTION_ROWS;

/// Tokens of a user half the phases read: two 32-token blocks.
pub const QUESTION_WINDOW: usize = 64;

const _: () = assert!(QUESTION_WINDOW <= LOCK_QUESTION_ROWS);

/// The tokens a question needs to be read alone: one 32-token block.
pub const SHORT_QUESTION: usize = 32;

/// How many tokens a question of `own` tokens borrows from the end of the
/// `earlier` tokens read of the question before it: none when it can be read
/// alone, and otherwise as many as fill the [`QUESTION_WINDOW`].
pub fn borrowed(own: usize, earlier: usize) -> usize {
    if own == 0 || own >= SHORT_QUESTION {
        return 0;
    }
    earlier.min(QUESTION_WINDOW - own)
}

/// The tokens read of a user half of `user_half` tokens, counted from the
/// turn's first token: its last [`QUESTION_WINDOW`].
pub fn question_window(user_half: usize) -> Range<usize> {
    user_half.saturating_sub(QUESTION_WINDOW)..user_half
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A user half is read by its last 64 tokens**, the whole of a shorter
    /// one.
    #[test]
    fn a_user_half_is_read_by_its_tail() {
        assert_eq!(question_window(0), 0..0);
        assert_eq!(question_window(20), 0..20);
        assert_eq!(question_window(64), 0..64);
        assert_eq!(question_window(65), 1..65);
        assert_eq!(question_window(100), 36..100);
    }

    /// **A short question borrows the tail of the one before it**, up to the
    /// window; one of a block or more, and one of nothing, borrow none.
    #[test]
    fn a_short_question_borrows_from_the_one_before() {
        assert_eq!(borrowed(5, 64), 59);
        assert_eq!(borrowed(31, 64), 33);
        assert_eq!(borrowed(5, 20), 20);
        assert_eq!(borrowed(5, 0), 0);
        assert_eq!(borrowed(32, 64), 0);
        assert_eq!(borrowed(64, 64), 0);
        assert_eq!(borrowed(0, 64), 0);
    }
}
