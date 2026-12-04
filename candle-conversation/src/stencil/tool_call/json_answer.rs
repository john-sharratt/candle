//! Compiles a JSON schema's fields into the grammar of an answer that is one
//! JSON object and nothing else: `{`, the fields as an invoke body writes them,
//! `}`, then the turn's terminator.
//!
//! The answer a caller asked for by schema (`response_format`) is not a tool
//! call: there is no envelope and no name, only the object the caller parses.
//! Its values are held as a call's arguments are — string enums and booleans
//! exactly, integers digit by digit, nested objects recursed — and the turn
//! ends at the object's close.

use super::*;

/// The JSON-answer stencil tree's label.
pub const JSON_ANSWER_TREE_LABEL: &str = "json_answer";

/// Compile `params` into the tree of a one-object answer that ends the turn
/// with `close_turn` (`ToolCallEnvelope::turn_close` for the checkpoint's
/// dialect).
pub fn compile_json_answer(params: &[Param], close_turn: &str) -> Result<TreeSpec, BuildError> {
    // The fields are JSON whatever the dialect's call style: the envelope only
    // lends its string bound and JSON separators.
    let env = ToolCallEnvelope::qwen3();
    let mut b = ToolTreeBuilder {
        spec: TreeSpec::new(JSON_ANSWER_TREE_LABEL),
        env: &env,
        array_depth: 0,
        body_override: None,
    };
    let end = b.spec.push(NodeSpec::End);
    let close = b.spec.push(NodeSpec::Static {
        text: close_turn.to_string(),
        next: end,
    });
    let fields_entry = b.build_fields(params, "}", close)?;
    let root = b.spec.push(NodeSpec::Static {
        text: "{".to_string(),
        next: fields_entry,
    });
    b.spec.root = root;
    // Failsafe: a token that escapes the mask leaves a closed object and an
    // ended turn.
    b.spec.bail = format!("}}{close_turn}");
    Ok(b.spec)
}
