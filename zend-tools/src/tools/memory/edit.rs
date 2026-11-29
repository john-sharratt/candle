//! memory_edit: one fact of a memory rewritten, by its number.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use validator::Validate;

use crate::tools::ops::{forward, OpsError, Report};
use crate::{RegisteredTool, Tool, ToolContext};

#[derive(Serialize, Deserialize, JsonSchema, Validate)]
pub struct EditRequest {
    /// The memory's category. Required.
    pub category: String,
    /// The memory's name. Required.
    #[validate(length(min = 1, max = 40))]
    pub name: String,
    /// The fact's number, as memory_read shows it. Required.
    #[validate(range(min = 1))]
    pub fact: u32,
    /// The fact as it is true now, in one sentence. Required.
    #[validate(length(min = 1, max = 1000))]
    pub text: String,
}

pub struct MemoryEdit;

impl Tool for MemoryEdit {
    const NAME: &'static str = "memory_edit";
    const DESCRIPTION: &'static str =
        "Rewrite one fact of a memory that has changed or was wrong, by its number as \
         memory_read shows it.";

    type Request = EditRequest;
    type Response = Report;
    type Error = OpsError;

    fn run(ctx: &ToolContext, req: EditRequest) -> Result<Report, OpsError> {
        forward(ctx, Self::NAME, &req)
    }
}

pub const MEMORY_EDIT: RegisteredTool = RegisteredTool::new::<MemoryEdit>();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_edit_is_sent_as_given() {
        let req = EditRequest {
            category: "areas".into(),
            name: "zend".into(),
            fact: 3,
            text: "zend runs on BlackWorld.".into(),
        };
        assert_eq!(
            serde_json::to_string(&req).unwrap(),
            r#"{"category":"areas","name":"zend","fact":3,"text":"zend runs on BlackWorld."}"#
        );
    }
}
