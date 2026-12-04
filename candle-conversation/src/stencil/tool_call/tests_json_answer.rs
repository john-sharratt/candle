//! The one-object answer: its exact bytes, its label and its bail.

use std::sync::Arc;

use serde_json::{json, Value};

use super::{compile_json_answer, ToolSpec, JSON_ANSWER_TREE_LABEL};
use crate::stencil::{compile, lowest_arm_policy, simulate, Observe, TestVocab, TokenId};

const FREE: TokenId = b'x' as TokenId;
const CLOSE: &str = "<|im_end|>";

fn answer(schema: &Value) -> (String, Vec<Observe>) {
    let v = TestVocab::new();
    let params = ToolSpec::from_json_schema("answer", schema).params;
    let spec = compile_json_answer(&params, CLOSE).unwrap();
    let tree = Arc::new(compile(&spec, &v).unwrap());
    let sim = simulate(tree, &v, lowest_arm_policy(FREE), 20_000).unwrap();
    (sim.text(&v), sim.observes)
}

#[test]
fn the_answer_is_the_object_and_the_turn_close_and_nothing_else() {
    let (text, observes) = answer(&json!({
        "type": "object",
        "properties": {
            "pick": {"type": "string", "enum": ["3"]},
            "mood": {"type": "string", "enum": ["lift"]}
        },
        "required": ["pick", "mood"]
    }));
    assert_eq!(text, "{\"pick\": \"3\", \"mood\": \"lift\"}<|im_end|>");
    assert!(!observes.contains(&Observe::Bailed), "{text:?}");
}

#[test]
fn a_free_string_field_is_written_inside_its_quotes() {
    let (text, _) = answer(&json!({
        "type": "object",
        "properties": {"reason": {"type": "string"}},
        "required": ["reason"]
    }));
    let object = text
        .strip_suffix(CLOSE)
        .unwrap_or_else(|| panic!("{text:?}"));
    let parsed: Value = serde_json::from_str(object).unwrap_or_else(|e| panic!("{text:?}: {e}"));
    assert!(parsed["reason"].is_string(), "{text:?}");
}

#[test]
fn the_tree_is_labelled_and_bails_to_a_closed_object() {
    let params = ToolSpec::from_json_schema(
        "answer",
        &json!({"type": "object", "properties": {"on": {"type": "boolean"}}}),
    )
    .params;
    let spec = compile_json_answer(&params, CLOSE).unwrap();
    assert_eq!(spec.label, JSON_ANSWER_TREE_LABEL);
    assert_eq!(spec.bail, "}<|im_end|>");
}
