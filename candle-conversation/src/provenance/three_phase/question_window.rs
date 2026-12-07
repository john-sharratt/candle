//! The tokens of a turn the three phases read as its question
//! (`docs/provenance_selection_v2.md` §3.1, §9.10): the last
//! [`QUESTION_WINDOW`] tokens of its user half.
//!
//! A user half ends with what is asked. Whatever precedes it — the turn's own
//! header, a standing instruction, pasted context — is the same for every
//! question it frames, so the window is anchored on the half's end: a short
//! message is read whole, a long one by its tail.

use std::ops::Range;

use crate::provenance::gallery_arena::LOCK_QUESTION_ROWS;

/// Tokens of a user half the phases read: two 32-token blocks.
pub const QUESTION_WINDOW: usize = 64;

const _: () = assert!(QUESTION_WINDOW <= LOCK_QUESTION_ROWS);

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
}
