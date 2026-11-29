//! memory_remove: one fact of a memory removed, or with no `fact` the whole
//! memory.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use validator::Validate;

use crate::tools::ops::{forward, OpsError, Report};
use crate::{RegisteredTool, Tool, ToolContext};

#[derive(Serialize, Deserialize, JsonSchema, Validate)]
pub struct RemoveRequest {
    /// The memory's category. Required.
    pub category: String,
    /// The memory's name. Required.
    #[validate(length(min = 1, max = 40))]
    pub name: String,
    /// The fact's number; left out, the whole memory. Optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "u32")]
    #[validate(range(min = 1))]
    pub fact: Option<u32>,
}

pub struct MemoryRemove;

impl Tool for MemoryRemove {
    const NAME: &'static str = "memory_remove";
    const DESCRIPTION: &'static str =
        "Remove a fact that is no longer true and has nothing to replace it, by its number; \
         with no `fact`, the whole memory.";

    type Request = RemoveRequest;
    type Response = Report;
    type Error = OpsError;

    fn run(ctx: &ToolContext, req: RemoveRequest) -> Result<Report, OpsError> {
        forward(ctx, Self::NAME, &req)
    }
}

pub const MEMORY_REMOVE: RegisteredTool = RegisteredTool::new::<MemoryRemove>();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_removal_is_sent_as_given() {
        let req = RemoveRequest {
            category: "topics".into(),
            name: "wine".into(),
            fact: None,
        };
        assert_eq!(
            serde_json::to_string(&req).unwrap(),
            r#"{"category":"topics","name":"wine"}"#
        );
    }
}
