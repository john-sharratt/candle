//! The questions in a unit's answer to its calibration prompt.
//!
//! Asked for one question per line, a model still numbers them, bullets them,
//! labels them, quotes them, opens with a sentence of its own, or runs several
//! questions together on one line. Each line is taken for what it says: its
//! list marker and label dropped, split after every question mark that ends a
//! sentence, each piece kept only if it is a question, and kept once.

/// Up to `n` distinct questions in `answer`, in the order written.
pub fn questions(answer: &str, n: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for line in answer.lines() {
        for q in asked(unmarked(line)) {
            if out.len() == n {
                return out;
            }
            if !q.ends_with('?') || q.split_whitespace().count() < 3 {
                continue;
            }
            let key = q.to_lowercase();
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            out.push(q.to_string());
        }
    }
    out
}

/// `line` cut after every question mark followed by whitespace, a heading's
/// `#` or a capital letter, outside backticks: the questions a line runs
/// together, each trimmed. A `?` inside code (`` `x?` ``) or ending the line is
/// no cut.
///
/// **Text run onto a question does not unmake it.** A draft that went round
/// its parts again wrote the next heading straight after its last question —
/// `…what came of it?## decisions` — and another ran a sentence of its own on
/// with no space, `…need to change it?The file text supplied…`; with no cut
/// there the question read as a fragment, the part kept none, and the draft
/// failed for leaving a part empty (BlackWorld, 2026-12-19).
fn asked(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut in_code = false;
    let mut chars = line.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        match c {
            '`' => in_code = !in_code,
            '?' if !in_code
                && chars
                    .peek()
                    .is_some_and(|&(_, n)| n.is_whitespace() || n == '#' || n.is_uppercase()) =>
            {
                out.push(line[start..=i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let rest = line[start..].trim();
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}

/// `line` without its list marker, label, emphasis or surrounding quotes.
fn unmarked(line: &str) -> &str {
    let mut s = line.trim();
    // A bullet, or a number closed by `.`, `)` or `:`.
    if let Some(rest) = s.strip_prefix(['-', '*', '•']) {
        s = rest.trim_start();
    } else {
        let digits = s.chars().take_while(char::is_ascii_digit).count();
        if digits > 0 {
            if let Some(rest) = s[digits..].strip_prefix(['.', ')', ':']) {
                s = rest.trim_start();
            }
        }
    }
    for label in ["Question:", "Q:"] {
        if let Some(rest) = s.strip_prefix(label) {
            s = rest.trim_start();
        }
    }
    s = s.trim_matches(|c| c == '*' || c == '_').trim();
    for (open, close) in [('"', '"'), ('“', '”'), ('\'', '\'')] {
        if let Some(inner) = s.strip_prefix(open).and_then(|r| r.strip_suffix(close)) {
            s = inner.trim();
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markers_labels_and_quotes_are_dropped() {
        let answer = "Here are the questions:\n\
            1. What does the scheduler admit first?\n\
            2) Where is the wave loop?\n\
            - How do I add a layer?\n\
            * **Why are locks released on a write?**\n\
            Q: Which file defines the arena table?\n\
            \"What is the probe window?\"\n\
            3: “How is a file read?”";
        assert_eq!(
            questions(answer, 16),
            vec![
                "What does the scheduler admit first?",
                "Where is the wave loop?",
                "How do I add a layer?",
                "Why are locks released on a write?",
                "Which file defines the arena table?",
                "What is the probe window?",
                "How is a file read?",
            ]
        );
    }

    /// **Questions run together on one line are each a question**, as Qwen4's
    /// drafts write them; a `?` inside backticks is not a cut, and a line's
    /// trailing statement is left out.
    #[test]
    fn questions_run_together_on_a_line_are_split() {
        let answer = "What does `MOVED_BY` measure? Where is `TurnedOff` defined? \
            What does `parse()?` return here? That is all.";
        assert_eq!(
            questions(answer, 16),
            vec![
                "What does `MOVED_BY` measure?",
                "Where is `TurnedOff` defined?",
                "What does `parse()?` return here?",
            ]
        );
        assert_eq!(
            questions("1. What is the probe for? Where does it run?", 1),
            vec!["What is the probe for?"]
        );
        assert_eq!(
            questions(
                "What was being solved, and what came of it?## decisions\n\
                 How was the cache kept warm?",
                16
            ),
            vec![
                "What was being solved, and what came of it?",
                "How was the cache kept warm?"
            ]
        );
        assert_eq!(
            questions(
                "1. Why is this module split into a per-module chain, and when would \
                 someone need to change it?The file text supplied is only the module header.",
                16
            ),
            vec![
                "Why is this module split into a per-module chain, and when would \
                 someone need to change it?"
            ]
        );
        assert_eq!(
            questions("Does `a?b` hold, or does a?b not?", 16),
            vec!["Does `a?b` hold, or does a?b not?"]
        );
    }

    /// A line that is not a question, a fragment, and a repeat are left
    /// out; the count caps what is kept.
    #[test]
    fn only_distinct_whole_questions_are_kept_up_to_the_count() {
        let answer = "What is this?\nwhy?\nThis is a statement.\n\
            What is the cache for?\nwhat is the cache for?\nHow is it built?\n\
            Where does it live?";
        assert_eq!(
            questions(answer, 16),
            vec![
                "What is this?",
                "What is the cache for?",
                "How is it built?",
                "Where does it live?"
            ]
        );
        assert_eq!(
            questions(answer, 2),
            vec!["What is this?", "What is the cache for?"]
        );
        assert!(questions("", 4).is_empty());
    }
}
