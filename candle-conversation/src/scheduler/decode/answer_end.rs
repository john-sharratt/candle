//! Ending a turn where its answer begins (`TurnOptions::end_at_answer`,
//! `docs/calibration_experience.md` §2): a calibration run keeps its reasoning
//! and its tool calls, and never decodes the response it would end with.
//!
//! The answer has begun once the decode is [`ANSWER_PEEK`] tokens past the
//! think block's close with no tool-call grammar driving it: a call opens
//! within the whitespace after `</think>`, and its trigger arms the stencil
//! driver the moment it does, so a turn about to call a tool is never ended
//! here.

/// The tokens past the think block's close at which an undriven decode is its
/// answer: the line breaks that follow `</think>`, and the first token after.
pub(crate) const ANSWER_PEEK: usize = 3;

/// Whether a turn that has decoded `generated` tokens, its think block closed
/// at `think_close_at` (`None` while it reasons), has begun its answer —
/// `driving`, a tool-call grammar running, says it has not.
pub(crate) fn answer_begun(think_close_at: Option<u32>, generated: usize, driving: bool) -> bool {
    !driving && think_close_at.is_some_and(|c| generated >= c as usize + ANSWER_PEEK)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The answer begins three tokens past the close**, never while the
    /// model reasons or while a tool call's grammar drives the decode.
    #[test]
    fn the_answer_begins_past_the_close_undriven() {
        assert!(!answer_begun(None, 400, false), "still reasoning");
        assert!(!answer_begun(Some(100), 101, false));
        assert!(!answer_begun(Some(100), 102, false));
        assert!(answer_begun(Some(100), 103, false));
        assert!(!answer_begun(Some(100), 140, true), "a tool call drives it");
    }
}
