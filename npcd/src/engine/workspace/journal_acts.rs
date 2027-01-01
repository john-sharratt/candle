//! How a character of a workspace looks up what stands behind its journal
//! (`docs/keeper_in_the_game.md` §6).
//!
//! Its prompt has one line an entry. Behind each stand the turns it was written from, or
//! for a mission that ended all that was said of it ([`crate::engine::journal::text`]).
//! The journal is npcd's to keep, as a note is, so neither of these asks the world
//! anything. They read its own journal and no other, so neither names one.

use journal_core::transcript::{Hits, Miss, Page};

use super::acts::{Said, CATEGORY};
use crate::engine::beyond::answer::{cut, ANSWER_CHARS};
use crate::engine::tools::{Availability, Example, Param, Plane, Tool};

/// Find a text.
pub const JOURNAL_GREP: Tool = Tool {
    name: "journal_grep",
    at: &[],
    category: CATEGORY,
    plane: Plane::Internal,
    availability: Availability::Always,
    description: "Find a text in what stands behind your journal's lines.",
    params: &[Param {
        name: "pattern",
        ty: "string",
        required: true,
        description: "The text, as plain words.",
    }],
    examples: &[Example {
        situation: "The ninth shelf was counted days ago, and the journal's lines do not say how \
                    much stood on it.",
        call: r#"{"pattern": "ninth shelf"}"#,
        because: "What was written then is kept behind them.",
    }],
};

/// Read an entry whole.
pub const JOURNAL_READ: Tool = Tool {
    name: "journal_read",
    at: &[],
    category: CATEGORY,
    plane: Plane::Internal,
    availability: Availability::Always,
    description: "Read all that stands behind an entry of your journal.",
    params: &[
        Param {
            name: "entry",
            ty: "integer",
            required: true,
            description: "The entry's number.",
        },
        Param {
            name: "offset",
            ty: "integer",
            required: false,
            description: "The line to begin at, 1 when left out.",
        },
    ],
    examples: &[Example {
        situation: "Entry 7 says that the shelves were counted, and not how.",
        call: r#"{"entry": 7}"#,
        because: "The whole of it is kept behind its line.",
    }],
};

/// What the prompt says of each beyond its fields.
pub(super) const SAID: &[Said] = &[
    Said {
        tool: JOURNAL_GREP.name,
        when: "for what you did, learned or were told before.",
        when_not: "for what your files or your view say.",
        answer: "1 line holds it:\nEntry 7, line 12: The ninth shelf holds 31.",
    },
    Said {
        tool: JOURNAL_READ.name,
        when: "when an entry's line, or a line you found, does not say enough.",
        when_not: "for what its line says already.",
        answer: "Entry 7, lines 1 to 1 of 1:\nAll nine shelves are counted, 212 things in all.",
    },
];

/// Whether `tool` is one of these.
pub fn is_mine(tool: &str) -> bool {
    [JOURNAL_GREP.name, JOURNAL_READ.name].contains(&tool)
}

/// What a search that found `hits` is answered with.
pub fn found(hits: &Hits) -> String {
    let head = match hits.total {
        0 => return "Nothing in your journal holds it.".to_string(),
        1 => "1 line holds it:".to_string(),
        n if n == hits.hits.len() => format!("{n} lines hold it:"),
        n => format!("{n} lines hold it, the first {}:", hits.hits.len()),
    };
    let lines = hits
        .hits
        .iter()
        .map(|h| format!("Entry {}, line {}: {}", h.entry, h.line, h.text));
    let all: Vec<String> = [head].into_iter().chain(lines).collect();
    cut(&all.join("\n"))
}

/// What a read that came to `page` is answered with: as many of its lines as one answer
/// holds, and which they are, so that the next call can begin behind them.
pub fn page(page: &Page) -> String {
    let mut room = ANSWER_CHARS;
    let mut lines: Vec<&str> = Vec::new();
    for line in page.text.lines() {
        let takes = line.chars().count() + 1;
        if takes > room && !lines.is_empty() {
            break;
        }
        room = room.saturating_sub(takes);
        lines.push(line);
    }
    // A page of an entry that was folded opens with a line saying so, which is none of its
    // own.
    let own = page.to + 1 - page.from;
    let ahead = page.text.lines().count().saturating_sub(own);
    let to = (page.from + lines.len()).saturating_sub(1 + ahead);
    format!(
        "Entry {}, lines {} to {to} of {}:\n{}",
        page.entry,
        page.from,
        page.total,
        cut(&lines.join("\n"))
    )
}

/// Why there was nothing to look in.
pub fn missed(miss: &Miss) -> String {
    match miss {
        Miss::Nothing => "Nothing is kept behind your journal's lines yet.".into(),
        Miss::Entry(id) => format!("Nothing is kept behind an entry {id}."),
    }
}

#[cfg(test)]
mod tests {
    use journal_core::transcript::Hit;

    use super::*;
    use crate::engine::tests_slot_sizes::token_counter;
    use crate::engine::tools::entry;

    fn hits(shown: u64, total: usize) -> Hits {
        let hit = |entry| Hit {
            entry,
            part: 0,
            line: 2,
            text: "It holds 31.".into(),
        };
        Hits {
            hits: (1..=shown).map(hit).collect(),
            total,
        }
    }

    /// A search says how many lines hold the text, and when not all are shown.
    #[test]
    fn a_search_says_where_it_stands() {
        assert_eq!(found(&hits(0, 0)), "Nothing in your journal holds it.");
        assert_eq!(
            found(&hits(1, 1)),
            "1 line holds it:\nEntry 1, line 2: It holds 31."
        );
        assert!(found(&hits(2, 2)).starts_with("2 lines hold it:\n"));
        assert!(found(&hits(2, 9)).starts_with("9 lines hold it, the first 2:\n"));
    }

    /// **A long entry is read in whole lines, and the head says where to go on**; one line
    /// that no answer holds is cut, and is read all the same.
    #[test]
    fn a_read_says_which_lines_it_gave() {
        let of = |from: usize, text: String| Page {
            entry: 7,
            from,
            to: from + text.lines().count() - 1,
            total: 90,
            text,
        };
        assert_eq!(
            page(&of(4, "one\ntwo".into())),
            "Entry 7, lines 4 to 5 of 90:\none\ntwo"
        );
        let half = "x".repeat(ANSWER_CHARS / 2);
        let said = page(&of(4, format!("{half}\n{half}\nlast")));
        assert!(said.starts_with("Entry 7, lines 4 to 4 of 90:\nxxx"));
        assert!(said.ends_with(&half));
        let said = page(&of(9, "x".repeat(ANSWER_CHARS + 1)));
        assert!(said.starts_with("Entry 7, lines 9 to 9 of 90:\nxxx"));
        assert!(said.ends_with("is past what one answer holds)"));
        let folded = Page {
            to: 5,
            ..of(4, "Entry 2 was folded into entry 7.\none\ntwo".into())
        };
        assert!(page(&folded).starts_with("Entry 7, lines 4 to 5 of 90:\nEntry 2 was folded"));
    }

    /// **What the two add to a prompt**, counted in the model's own tokens.
    #[test]
    #[ignore = "reads the model pack's tokenizer"]
    fn what_they_add_to_a_prompt() {
        let tokens = token_counter();
        for t in [&JOURNAL_GREP, &JOURNAL_READ] {
            println!("{:<14} {:>4} tokens", t.name, tokens(&entry(t)));
        }
    }
}
