//! What a person asked of a character on the phone, as the mind is held to it
//! (`Scheduler::ask`): their own words, and what the character means to do
//! about them.
//!
//! **The person's words, never the character's account of its answer.** The
//! held request was the conversation's whole journal entry, which leads with
//! what the character *said*: "Told Johnathan Sharratt that I am checking on
//! the Drones and will provide a more detailed report". Restated at the head of
//! every turn as what he had asked, it set Zen the task of being someone who
//! says it is checking — and saying so was doing it. Zen promised the report
//! twice in eight seconds, posted a Drone's "I'm checking the status board"
//! back as its own, and chose to rest eighty times a minute, never taking an
//! act toward the report. John had asked what the Drones were up to.

use journal_core::entry::Entry;

/// What the mind is told it is to do when the kept entry names no intent of
/// its own: what was asked, done and told.
pub const ASKED_OF_YOU: &str = "What they asked is yours to do, and to tell them what came of it.";

/// The words that open a request to do something in the house, or a question
/// — what a line that asks without a question mark starts with.
const ASKING_VERBS: &[&str] = &[
    "turn", "switch", "put", "play", "set", "dim", "start", "stop", "open", "close", "show",
    "tell", "find", "check", "what", "how", "when", "where", "who", "which", "why", "is", "are",
    "will", "does", "did",
];

/// Whether `line` asks for something: a question, a "please" or a "can
/// you", or a line opening on the verb of something to be done — "Turn the
/// lights on in the lounge".
pub fn asks(line: &str) -> bool {
    let lower = line.trim().to_lowercase();
    let first = lower
        .split(|c: char| !c.is_alphanumeric())
        .find(|w| !w.is_empty())
        .unwrap_or_default();
    lower.contains('?')
        || ["please", "can you", "could you", "would you", "will you"]
            .iter()
            .any(|p| lower.contains(p))
        || ASKING_VERBS.contains(&first)
}

/// What the mind is held to after a conversation turn in which `party` said
/// `asked` — their lines, oldest first — and the kept `entry` about it: what
/// the entry means to do, or, when it names nothing, that what they asked is
/// the mind's to do. `None` when nothing was said, or what was said asks for
/// nothing and the entry means nothing: there is nothing to hold the mind to.
///
/// **A request the entry names no intent for is still a request.** Asked to
/// turn the lounge lights on, Zen's conversation kept an entry saying it had
/// confirmed it would, with no intent written down; nothing held the mind to
/// it, so the mind's "I am turning on the lights" reached John before it had
/// touched a light, and was voiced as "I have turned on the lights".
pub fn held_request(party: &str, asked: &[&str], entry: &Entry) -> Option<String> {
    let asked: Vec<&str> = asked
        .iter()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    let meant: Vec<&str> = entry
        .intend
        .iter()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    if asked.is_empty() || (meant.is_empty() && !asked.iter().any(|l| asks(l))) {
        return None;
    }
    let quoted: Vec<String> = asked.iter().map(|l| format!("\"{l}\"")).collect();
    let mut out = format!("{party} said: {}\n", quoted.join(" "));
    if meant.is_empty() {
        out.push_str(ASKED_OF_YOU);
        return Some(out);
    }
    out.push_str("What you meant to do about it:");
    for m in meant {
        out.push_str("\n- ");
        out.push_str(m);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use journal_core::period::Period;

    fn entry(summary: &str, intend: &[&str]) -> Entry {
        Entry {
            id: 2,
            from_turn: 0,
            to_turn: 1,
            from_ms: 0,
            to_ms: 0,
            summary: summary.to_string(),
            claims: Vec::new(),
            intend: intend.iter().map(|s| s.to_string()).collect(),
            opened: Vec::new(),
            resolved: Vec::new(),
            period: Period::default(),
            digest: String::new(),
        }
    }

    /// **The request is the person's words and the intent, never the summary
    /// of what the character told them** — the live entry from the loop.
    #[test]
    fn the_request_is_what_was_asked_and_what_is_meant() {
        let e = entry(
            "Told Johnathan Sharratt that I am checking on the Drones and will provide a more \
             detailed report once I have specifics from each of them.",
            &["Ask each Drone what it is doing, and tell Johnathan what they say."],
        );
        assert_eq!(
            held_request("Johnathan", &["Excellent. What are the drones up too?"], &e).unwrap(),
            "Johnathan said: \"Excellent. What are the drones up too?\"\n\
             What you meant to do about it:\n\
             - Ask each Drone what it is doing, and tell Johnathan what they say."
        );
    }

    /// Several lines are quoted in order; blank ones are not lines.
    #[test]
    fn every_line_asked_is_quoted_in_order() {
        let e = entry("x", &["Read the panel.", "  "]);
        assert_eq!(
            held_request("Mira", &["Is the lift fixed?", " ", "And the lights?"], &e).unwrap(),
            "Mira said: \"Is the lift fixed?\" \"And the lights?\"\n\
             What you meant to do about it:\n\
             - Read the panel."
        );
    }

    /// Nothing asked, or a line that asks for nothing with nothing meant,
    /// holds the mind to nothing.
    #[test]
    fn nothing_meant_or_nothing_asked_holds_nothing() {
        assert_eq!(held_request("Mira", &["Hi"], &entry("x", &[])), None);
        assert_eq!(
            held_request("Mira", &["Thanks, Zen."], &entry("x", &[])),
            None
        );
        assert_eq!(held_request("Mira", &[], &entry("x", &["Read it."])), None);
    }

    /// **A request the entry names no intent for is held all the same** — the
    /// live entry for the lounge lights, on WhiteWorld 2026-11-29.
    #[test]
    fn a_request_with_no_intent_written_is_still_held() {
        let e = entry(
            "Johnathan Sharratt asked me to turn on the lights in the lounge, and I confirmed I \
             would do so immediately.",
            &[],
        );
        assert_eq!(
            held_request(
                "Johnathan Sharratt (The Creator)",
                &["Can you turn the lights on in the lounge please?"],
                &e
            )
            .unwrap(),
            "Johnathan Sharratt (The Creator) said: \"Can you turn the lights on in the lounge \
             please?\"\nWhat they asked is yours to do, and to tell them what came of it."
        );
        assert!(held_request("John", &["Turn the TV off"], &e).is_some());
        assert!(held_request("John", &["what's the weather"], &e).is_some());
        assert!(held_request("John", &["Good night"], &e).is_none());
    }

    /// **A line asks for something when it questions, says please, or opens
    /// on the verb of a thing to be done.**
    #[test]
    fn a_line_asks_when_it_questions_pleads_or_opens_on_a_verb() {
        for line in [
            "Is the lift fixed?",
            "please dim the lounge",
            "Can you check the cluster",
            "Turn the lights on",
            "Play some jazz",
            "what's the weather",
        ] {
            assert!(asks(line), "{line}");
        }
        for line in ["Hi", "Thanks, Zen.", "Good night", "The lights are on now"] {
            assert!(!asks(line), "{line}");
        }
    }
}
