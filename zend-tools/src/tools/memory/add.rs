//! memory_add: a fact added to a memory, which is opened when it is new.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use validator::Validate;

use crate::tools::ops::{forward, OpsError, Report};
use crate::{RegisteredTool, Tool, ToolContext};

#[derive(Serialize, Deserialize, JsonSchema, Validate)]
pub struct AddRequest {
    /// The memory's category. Required.
    pub category: String,
    /// The memory's name, a kebab-case slug. Required.
    #[validate(length(min = 1, max = 40))]
    pub name: String,
    /// The fact, in one sentence, as it is true now. Required.
    #[validate(length(min = 1, max = 1000))]
    pub fact: String,
    /// `stated` when somebody said it, `inferred` when you concluded it. Optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    pub how: Option<String>,
    /// For a new memory only: what it holds and when to read it. Optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    #[validate(length(min = 1, max = 300))]
    pub description: Option<String>,
    /// For a new memory only: who may be told it. Optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    pub sensitivity: Option<String>,
}

pub struct MemoryAdd;

impl Tool for MemoryAdd {
    const NAME: &'static str = "memory_add";
    const DESCRIPTION: &'static str =
        "Add one fact to a memory: something true now about a person, a project or a standing \
         interest, worth knowing in any later conversation.";

    type Request = AddRequest;
    type Response = Report;
    type Error = OpsError;

    fn run(ctx: &ToolContext, req: AddRequest) -> Result<Report, OpsError> {
        forward(ctx, Self::NAME, &req)
    }
}

pub const MEMORY_ADD: RegisteredTool = RegisteredTool::new::<MemoryAdd>();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fact_is_sent_as_given() {
        let req = AddRequest {
            category: "people".into(),
            name: "ben".into(),
            fact: "Ben starts at the new school in February.".into(),
            how: Some("stated".into()),
            description: None,
            sensitivity: Some("confidential".into()),
        };
        assert_eq!(
            serde_json::to_string(&req).unwrap(),
            r#"{"category":"people","name":"ben","fact":"Ben starts at the new school in February.","how":"stated","sensitivity":"confidential"}"#
        );
    }
}
