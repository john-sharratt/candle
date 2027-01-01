//! The note a character of a workspace writes to itself
//! (`docs/keeper_in_the_game.md` §6).
//!
//! What it thought is read for its newest turns alone, and then it would know what it
//! did and not why. So a turn that has thought for long writes down what it came to
//! before it acts ([`NOTE_AFTER`]), and may write a note at any other time. A note is
//! npcd's own to keep: it stays in its turn, and the journal is written from it.

use super::acts::{Said, CATEGORY};
use crate::engine::tools::{Availability, Example, Param, Plane, Tool};

/// How many tokens a turn may think before its first call has to be a note.
pub const NOTE_AFTER: u32 = 400;

/// What a note is answered with.
pub const NOTED: &str = "Noted.";

/// What a note is answered with that says what one of the last notes said.
pub const STANDS: &str = "That stands in your journal already. It was not written again.";

/// Note what one came to.
pub const JOURNAL_NOTE: Tool = Tool {
    name: "journal_note",
    at: &[],
    category: CATEGORY,
    plane: Plane::Internal,
    availability: Availability::Always,
    description: "Write down for yourself what you have come to, and why. Your thoughts are gone \
                  after a few turns. A note stays, and your journal is written from it.",
    params: &[Param {
        name: "text",
        ty: "string",
        required: true,
        description: "What you concluded and the reason, in a sentence or two.",
    }],
    examples: &[Example {
        situation:
            "You have worked out why the shelves are counted wrongly, and are about to mend \
                    the program.",
        call: r#"{"text": "count skips the last shelf, as it stops one too early. I mend that before I count again."}"#,
        because: "In an hour the change alone would not say what it was for.",
    }],
};

pub(super) const SAID: Said = Said {
    tool: JOURNAL_NOTE.name,
    when:
        "when you have thought for long, before you act on it, and for what you learned that you \
           will want to know tomorrow: what worked, what did not, whom to trust. Most turns need \
           none.",
    when_not: "for what the list of your jobs or your view says already, nor for what the other \
               calls of the turn say by themselves. Nor as the last call of a \
               turn while something is still to be done: after a note at its end you rest. Make \
               the call you mean to make next behind the note, in the same turn.",
    answer: NOTED,
};
