//! A chat request's turn shape: its `response_format` and `knowledge_base`
//! read into the [`TurnShape`] its turn runs under, or refused.
//!
//! An answer held to a schema is one JSON object from its first token, so it
//! does not think and takes no prefill of the caller's: a request asking for
//! either beside a schema is refused rather than quietly half-served.

use candle_conversation::stencil::ToolSpec;

use crate::session::TurnShape;
use crate::types::ResponseFormat;

/// The shape `format` and `knowledge_base` give a turn. `think` and
/// `prefilled` are the request's own: thinking asked for, and an assistant
/// prefill sent.
pub fn shape_of(
    format: Option<ResponseFormat>,
    knowledge_base: Option<Vec<String>>,
    think: Option<bool>,
    prefilled: bool,
) -> Result<TurnShape, String> {
    let answer = match format {
        None | Some(ResponseFormat::Text) => None,
        Some(ResponseFormat::JsonSchema { json_schema }) => {
            let spec = ToolSpec::from_json_schema(&json_schema.name, &json_schema.schema);
            if spec.params.is_empty() {
                return Err(format!(
                    "response_format `{}` names no fields: its schema is an object with `properties`",
                    json_schema.name
                ));
            }
            if think == Some(true) {
                return Err("an answer held to a schema does not think: send `think: false` or leave it out".into());
            }
            if prefilled {
                return Err(
                    "an answer held to a schema opens itself: send no `assistant_prefill` with it"
                        .into(),
                );
            }
            Some(spec)
        }
    };
    Ok(TurnShape {
        answer,
        knowledge_base,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ChatCompletionRequest, JsonSchemaFormat};
    use serde_json::json;

    fn pick() -> ResponseFormat {
        ResponseFormat::JsonSchema {
            json_schema: JsonSchemaFormat {
                name: "pick".into(),
                schema: json!({
                    "type": "object",
                    "properties": {
                        "pick": {"type": "integer"},
                        "reason": {"type": "string"}
                    },
                    "required": ["pick", "reason"]
                }),
            },
        }
    }

    #[test]
    fn a_json_schema_becomes_the_answers_fields() {
        let shape = shape_of(Some(pick()), None, None, false).unwrap();
        let names: Vec<&str> = shape
            .answer
            .as_ref()
            .unwrap()
            .params
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(names, ["pick", "reason"]);
        assert!(shape.knowledge_base.is_none());
    }

    #[test]
    fn text_and_absence_leave_the_answer_free() {
        assert!(shape_of(None, None, Some(true), true)
            .unwrap()
            .answer
            .is_none());
        let text = shape_of(Some(ResponseFormat::Text), None, None, false).unwrap();
        assert!(text.answer.is_none());
    }

    #[test]
    fn the_knowledge_base_is_carried_in_its_order() {
        let paths = vec![
            "battle-mind/a.md".to_string(),
            "battle-mind/b.md".to_string(),
        ];
        let shape = shape_of(None, Some(paths.clone()), None, false).unwrap();
        assert_eq!(shape.knowledge_base, Some(paths));
    }

    #[test]
    fn a_schema_is_refused_beside_thinking_a_prefill_or_no_fields() {
        assert!(shape_of(Some(pick()), None, Some(true), false).is_err());
        assert!(shape_of(Some(pick()), None, None, true).is_err());
        assert!(shape_of(Some(pick()), None, Some(false), false).is_ok());
        let empty = ResponseFormat::JsonSchema {
            json_schema: JsonSchemaFormat {
                name: "nothing".into(),
                schema: json!({"type": "object", "properties": {}}),
            },
        };
        assert!(shape_of(Some(empty), None, None, false).is_err());
    }

    #[test]
    fn a_request_body_reads_both_fields() {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "next?"}],
            "conv_id": "c",
            "knowledge_base": ["battle-mind/music/nye/craft.md"],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "pick",
                "schema": {"type": "object", "properties": {"pick": {"type": "integer"}}}
            }}
        }))
        .unwrap();
        assert!(matches!(
            req.response_format,
            Some(ResponseFormat::JsonSchema { .. })
        ));
        assert_eq!(
            req.knowledge_base,
            Some(vec!["battle-mind/music/nye/craft.md".to_string()])
        );
    }
}
