//! memory_grep: the facts and lines of the memories that hold a pattern,
//! ignoring case, each with its memory and number.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use validator::Validate;

use crate::tools::ops::{forward, OpsError, Report};
use crate::{RegisteredTool, Tool, ToolContext};

#[derive(Serialize, Deserialize, JsonSchema, Validate)]
pub struct GrepRequest {
    /// What to find: a word or phrase, ignoring case. Required.
    #[validate(length(min = 1, max = 200))]
    pub pattern: String,
    /// Search this category alone. Optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    pub category: Option<String>,
}

pub struct MemoryGrep;

impl Tool for MemoryGrep {
    const NAME: &'static str = "memory_grep";
    const DESCRIPTION: &'static str =
        "Search the memories for a word or phrase, ignoring case: every fact and line that \
         holds it, each with its memory and, for a fact, its number.";

    type Request = GrepRequest;
    type Response = Report;
    type Error = OpsError;

    fn run(ctx: &ToolContext, req: GrepRequest) -> Result<Report, OpsError> {
        forward(ctx, Self::NAME, &req)
    }
}

pub const MEMORY_GREP: RegisteredTool = RegisteredTool::new::<MemoryGrep>();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_search_is_sent_as_given() {
        let req = GrepRequest {
            pattern: "paludarium".into(),
            category: Some("topics".into()),
        };
        assert_eq!(
            serde_json::to_string(&req).unwrap(),
            r#"{"pattern":"paludarium","category":"topics"}"#
        );
    }
}
