//! What a chat request fixes about its turn ([`TurnShape`]), applied before
//! the turn's first round: the knowledge base pinned to the files it names,
//! and the stencil its answer's schema holds the reply to.

use std::sync::Arc;

use candle_conversation::files::{FilesPin, SectionKey};
use candle_conversation::models::Dialect;
use candle_conversation::projection::TimelineId;
use candle_conversation::stencil::{compile_json_answer, ToolCallEnvelope, ToolSpec, TurnGrammar};
use candle_conversation::ConversationEngine;

use super::InferenceState;
use crate::files::records;

/// Pin `timeline`'s knowledge base to `paths`' sections, each file whole, in
/// the order given; `None` lets provenance choose again for a conversation an
/// earlier turn pinned. Errors naming a path the knowledge base holds no
/// record of.
pub(in super::super) fn pin_knowledge_base(
    engine: &ConversationEngine,
    timeline: TimelineId,
    paths: Option<&[String]>,
) -> Result<(), String> {
    let conversation = engine.conversation();
    let Some(paths) = paths else {
        let pinned = conversation
            .read()
            .files_set_of(timeline)
            .is_some_and(|s| s.pin != FilesPin::Free);
        if pinned {
            engine.files_pin(timeline, FilesPin::Free);
        }
        return Ok(());
    };
    let mut sections: Vec<SectionKey> = Vec::new();
    let mut missing: Vec<&str> = Vec::new();
    for path in paths {
        match records::of_path(&conversation, path).into_iter().next() {
            Some(record) => sections.extend(record.section_keys()),
            None => missing.push(path),
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "the knowledge base holds no record of {}",
            missing.join(", ")
        ));
    }
    engine.files_pin(timeline, FilesPin::Only(sections));
    Ok(())
}

/// The stencil `answer`'s fields hold a reply to — one JSON object of them,
/// then the turn's end — and the prefill that opens it, so the grammar starts
/// at the object. A schema's turn does not think: on a family that suppresses
/// with the `/no_think` switch the model would write the closed reasoning block
/// itself, so the prefill writes it; a family that suppresses with the block
/// already has it prefilled by the turn's own lead, and needs none.
pub(in super::super) fn answer_grammar(
    state: &InferenceState,
    answer: &ToolSpec,
) -> anyhow::Result<(TurnGrammar, Option<String>)> {
    let dialect = &state.refresh_config.dialect;
    let tree = compile_json_answer(&answer.params, &ToolCallEnvelope::turn_close(dialect))?;
    let compiled = state.engine.compile_stencil(&tree)?;
    Ok((TurnGrammar::of(Arc::new(compiled)), answer_prefill(dialect)))
}

/// The object a schema's turn wrote, from the turn's whole assistant text:
/// what follows the closed reasoning block its prefill may open with, trimmed.
///
/// Taken from the turn's text, not its token stream: the grammar's opening
/// scaffold (`{"pick": ` and the like) is written into the prefill rather than
/// decoded, so it is in the text and never in the stream.
pub(in super::super) fn answer_text(reply: &str) -> &str {
    const OPEN: &str = "<think>";
    const CLOSE: &str = "</think>";
    let reply = reply.trim();
    let after = match reply
        .strip_prefix(OPEN)
        .and_then(|rest| rest.find(CLOSE).map(|at| (rest, at)))
    {
        Some((rest, at)) => &rest[at + CLOSE.len()..],
        None => reply,
    };
    after.trim()
}

/// The closed reasoning block a schema's answer is prefilled with: the
/// dialect's own block where its suppression is the `/no_think` switch,
/// nothing where the block is already the turn's lead.
fn answer_prefill(dialect: &Dialect) -> Option<String> {
    let (switch, _) = dialect.thinking_suppression(true);
    (!switch.is_empty() && !dialect.no_think_block.is_empty())
        .then(|| dialect.no_think_block.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_switch_family_is_prefilled_the_closed_block() {
        let qwen3 = Dialect::chat_ml();
        assert!(!qwen3.no_think.is_empty());
        assert_eq!(
            answer_prefill(&qwen3).as_deref(),
            Some("<think>\n\n</think>\n\n")
        );
    }

    #[test]
    fn the_answer_is_the_whole_object_the_turn_wrote() {
        let object = r#"{"pick": 3, "reason": "the peak", "screen": "Here it is!"}"#;
        assert_eq!(answer_text(object), object);
        assert_eq!(
            answer_text(&format!("<think>\n\n</think>\n\n{object}")),
            object
        );
        assert_eq!(answer_text(&format!("\n{object}\n")), object);
        // Only a leading block is reasoning; one inside a value is the value.
        let quoting = r#"{"pick": 1, "reason": "it ends </think> here", "screen": "Go"}"#;
        assert_eq!(answer_text(quoting), quoting);
    }

    #[test]
    fn a_block_family_already_has_its_block_and_is_prefilled_nothing() {
        assert_eq!(answer_prefill(&Dialect::qwen35()), None);
        assert_eq!(answer_prefill(&Dialect::llama3()), None);
    }
}
