//! What a section of a file is, in a paragraph Zen writes from its text
//! (`docs/section_scaffold.md` §3): what its header says of it.
//!
//! Written on a conversation of its own that reads the section and nothing
//! else, argmax, never reasoning and in at most [`Length::tokens`]. A section's
//! name is its path, its version and its lines, so what is written for it holds
//! for good: its file's record keeps it (`FileRecord::headers`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Context;
use candle_conversation::files::LineSpan;
use candle_conversation::projection::{Builder, DecodePriority, GroupId, LayerId, Reserved};
use candle_conversation::stencil::{ThinkMode, TriggerRegistry};
use candle_conversation::{
    ConversationEngine, OptionalState, SamplingConfig, SelectionState, SequenceConfig, TurnOptions,
    NO_THINK_SELECTOR,
};

/// How much a summary says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Length {
    /// A line: a measurement's own choice (`docs/section_scaffold.md` §4).
    Line,
    /// A short paragraph.
    Paragraph,
}

/// The tokens a section is summarised from. One shorter is read live nearly
/// whole, so its header says what its text names and no more.
const SUMMARISED_FROM: usize = 256;

impl Length {
    /// How much a section of `tokens` is summarised in; `None` for one its own
    /// text says enough of.
    pub fn of(tokens: usize) -> Option<Self> {
        (tokens >= SUMMARISED_FROM).then_some(Length::Paragraph)
    }

    /// The most tokens it is written in.
    fn tokens(self) -> usize {
        match self {
            Length::Line => 48,
            Length::Paragraph => 128,
        }
    }

    /// What it is asked for as, inside its tokens.
    fn asked(self) -> &'static str {
        match self {
            Length::Line => "one line of at most 30 words",
            Length::Paragraph => "one paragraph of at most 70 words that ends on a whole sentence, the most telling words first",
        }
    }
}

pub const SUMMARY_SYSTEM_PROMPT: &str = "You write the index of a workspace. You are \
given one section of one file and asked for a summary of a given length. Say what this section \
defines or explains, what it is for, and what sets it apart from the files beside it, with the \
names a reader would search for. Say only what the text shows: nothing of the parts of the file you were not given, and nothing \
of where the section ends or its closing braces. Do not repeat the file's path. \
No preamble, no quotes, no list, no line breaks — just the summary.";

/// The summaries written, by their section's name and length.
static WRITTEN: OnceLock<Mutex<HashMap<(String, Length), String>>> = OnceLock::new();

/// What summaries are written on: the engine, the summariser's system prompt in
/// the dialect's markers, and the configuration its conversations open under.
#[derive(Clone, Copy)]
pub struct Summariser<'a> {
    pub engine: &'a ConversationEngine,
    pub prompt: &'a str,
    pub config: &'a SequenceConfig,
}

impl Summariser<'_> {
    /// The summary of the section `name`, holding `lines` of the file at
    /// `path` as `text`: written once a process. Empty when the decode wrote
    /// none.
    pub fn summary(
        &self,
        name: &str,
        path: &str,
        lines: LineSpan,
        text: &str,
        length: Length,
    ) -> anyhow::Result<String> {
        let key = (name.to_string(), length);
        let written = WRITTEN.get_or_init(Mutex::default);
        if let Some(held) = written.lock().expect("the summaries").get(&key) {
            return Ok(held.clone());
        }
        let ask = format!(
            "Lines {}-{} of {path}:\n\n{text}\nSummarise it in {}.",
            lines.first,
            lines.last,
            length.asked()
        );
        let said = self
            .write(&ask, length.tokens())
            .with_context(|| format!("summarising {name}"))?;
        if said.is_empty() {
            tracing::warn!(
                section = name,
                "no summary was written: the header says what a short section's does"
            );
        }
        written
            .lock()
            .expect("the summaries")
            .insert(key, said.clone());
        Ok(said)
    }

    /// Decode `ask` on a conversation of its own, retired however it ends.
    fn write(&self, ask: &str, most: usize) -> anyhow::Result<String> {
        let engine = self.engine;
        let triggers = match engine.compile_think_steering()? {
            Some(steering) => steering.registry_for(&TriggerRegistry::new(), ThinkMode::Off),
            None => Arc::new(TriggerRegistry::new()),
        };
        let mut selection = SelectionState::new();
        selection.set_optional(NO_THINK_SELECTOR, OptionalState::Present);
        let mut sampling = SamplingConfig::argmax();
        sampling.apply_think_mode(ThinkMode::Off, engine.tokenizer(), most);
        let frame = engine.plain_prompt_section(self.prompt)?;
        let builder = Builder::for_closed_reserved(
            self.prompt,
            Reserved::Titler,
            frame,
            DecodePriority::Normal,
        );
        let mut sequence = engine.new_conversation_with_projection(
            self.prompt,
            builder,
            LayerId::reserved(Reserved::Titler),
            GroupId::reserved(Reserved::Titler),
            self.config.clone(),
        )?;
        let timeline = sequence.timeline_id();
        engine.mark_timeline_transient(timeline);
        let decoded = sequence
            .submit_turn_with_options(
                ask,
                TurnOptions {
                    max_tokens: Some(most),
                    selection,
                    sampling: Some(sampling),
                    triggers,
                    ..Default::default()
                },
            )
            .and_then(|handle| handle.wait());
        drop(sequence);
        if let Err(e) = engine.tombstone_timeline(timeline) {
            tracing::warn!(
                timeline = timeline.raw(),
                "a summary's conversation was not retired: {e}"
            );
        }
        let resp = decoded.map_err(|e| anyhow::anyhow!("the decode: {e}"))?;
        Ok(summary_of(&resp.text))
    }
}

/// The summary a decode's `text` holds, whole sentences of its one line. Empty
/// when the decode wrote none: the section's header then says what a short
/// section's does (`docs/section_scaffold.md` §3.1).
fn summary_of(text: &str) -> String {
    whole_sentences(&one_line(text))
}

/// The label a summary is sometimes written behind.
const LABEL: &str = "summary:";

/// `text`'s first line that says anything, without a reasoning block — one
/// closed, or one opened and never closed, which holds no summary past it — and
/// without a leading `Summary:` label.
fn one_line(text: &str) -> String {
    let past = text.rsplit("</think>").next().unwrap_or(text);
    let said = past.split("<think>").next().unwrap_or(past);
    said.lines()
        .map(|line| {
            let line = line.trim();
            match line.get(..LABEL.len()) {
                Some(label) if label.eq_ignore_ascii_case(LABEL) => line[LABEL.len()..].trim(),
                _ => line,
            }
        })
        .find(|l| !l.is_empty())
        .unwrap_or_default()
        .to_string()
}

/// `line` without what its token budget cut short. A line that does not end a
/// sentence was cut: it is kept up to its last full stop when that stands past
/// its first third, and otherwise up to its last clause, closed with a stop.
/// Neither cut is made inside a backticked span, which would leave half a name.
fn whole_sentences(line: &str) -> String {
    if line.ends_with(['.', '!', '?']) {
        return line.to_string();
    }
    // Whether `at` stands inside a span a backtick opened and none has closed.
    let in_code = |at: usize| line[..at].matches('`').count() % 2 == 1;
    let last = |mark: &str| {
        line.rmatch_indices(mark)
            .map(|(at, _)| at)
            .find(|&at| !in_code(at))
    };
    if let Some(at) = last(". ").filter(|&at| at >= line.len() / 3) {
        return line[..=at].to_string();
    }
    let clause = ["; ", ", ", " \u{2014} "]
        .iter()
        .filter_map(|mark| last(mark))
        .max();
    match clause {
        Some(at) => format!("{}.", &line[..at]),
        None => line.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A short section is not summarised, any other in a paragraph.**
    #[test]
    fn a_short_section_is_not_summarised() {
        assert_eq!(Length::of(255), None);
        assert_eq!(Length::of(256), Some(Length::Paragraph));
        assert_eq!(Length::of(9000), Some(Length::Paragraph));
    }

    /// **A summary is its first line**, past the block a turn opens on.
    #[test]
    fn a_summary_is_its_first_line() {
        assert_eq!(
            one_line("<think>\n\n</think>\n\n Holds a. \nMore."),
            "Holds a."
        );
        assert_eq!(one_line("Holds b."), "Holds b.");
        assert_eq!(one_line("<think>\n\n</think>\n"), "");
    }

    /// **A label is not the summary, and neither is a reasoning block left
    /// open**: the text behind the label is, and what stands before the block.
    #[test]
    fn a_label_or_an_open_block_is_not_the_summary() {
        assert_eq!(one_line("Summary:\nHolds a."), "Holds a.");
        assert_eq!(one_line("Summary: Holds b."), "Holds b.");
        assert_eq!(one_line("summary:Holds c."), "Holds c.");
        assert_eq!(one_line("<think>\nThe user wants"), "");
        assert_eq!(one_line("Holds d.\n<think>\nThe user"), "Holds d.");
        assert_eq!(one_line("Summarises the cache."), "Summarises the cache.");
    }

    /// **A decode that wrote nothing is an empty summary**, not a failure: its
    /// section's header says what a short section's does.
    #[test]
    fn a_decode_that_wrote_nothing_is_an_empty_summary() {
        assert_eq!(summary_of("<think>\n\n</think>\n"), "");
        assert_eq!(summary_of(""), "");
        assert_eq!(summary_of("<think>\nThe user wants a"), "");
        assert_eq!(
            summary_of("<think>\n\n</think>\n\nSummary: Holds the cache. It also re"),
            "Holds the cache."
        );
    }

    /// **No cut lands inside a backticked span**: the clause or the sentence
    /// before the span is where the summary ends.
    #[test]
    fn a_cut_never_lands_inside_a_code_span() {
        assert_eq!(
            whole_sentences("Seals a file's members, keyed by `HashMap<String, Vec"),
            "Seals a file's members."
        );
        assert_eq!(whole_sentences("Reads `a; b`, then `c, d"), "Reads `a; b`.");
        assert_eq!(
            whole_sentences("Holds the cache. Reads `a. b"),
            "Holds the cache."
        );
        assert_eq!(
            whole_sentences("Calls `get(a, b)` on each key, then `put"),
            "Calls `get(a, b)` on each key."
        );
    }

    /// **A sentence cut short is dropped when what stands before it is a third
    /// of the summary or more**, and cut back to its last whole clause when it
    /// is nearly all there is.
    #[test]
    fn a_cut_sentence_is_dropped() {
        assert_eq!(
            whole_sentences("Defines the cache and its keys. It also re"),
            "Defines the cache and its keys."
        );
        assert_eq!(
            whole_sentences("A. Then a long sentence, which names `one`; `two"),
            "A. Then a long sentence, which names `one`."
        );
        assert_eq!(
            whole_sentences("Holds `Cache`, its keys, and `find_child` for locating"),
            "Holds `Cache`, its keys."
        );
        assert_eq!(whole_sentences("One clause cut"), "One clause cut");
        assert_eq!(whole_sentences("Whole as it is."), "Whole as it is.");
    }
}
