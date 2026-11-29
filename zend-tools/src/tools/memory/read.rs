//! memory_read: every category with its memories, one category's memories,
//! or one memory whole, its facts numbered.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use validator::Validate;

use crate::tools::ops::{forward, OpsError, Report};
use crate::{RegisteredTool, Tool, ToolContext};

#[derive(Serialize, Deserialize, JsonSchema, Validate)]
pub struct ReadRequest {
    /// The category to read: `profile`, `people`, `areas` or `topics`. Optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    pub category: Option<String>,
    /// The memory to read whole, in `category`. Optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    #[validate(length(min = 1, max = 40))]
    pub name: Option<String>,
}

pub struct MemoryRead;

impl Tool for MemoryRead {
    const NAME: &'static str = "memory_read";
    const DESCRIPTION: &'static str =
        "Read the memories: what is known now of the household's people and what they are \
         about. With nothing, every category and its memories; with a `category`, its \
         memories; with a `name` too, that memory whole, its facts numbered.";

    type Request = ReadRequest;
    type Response = Report;
    type Error = OpsError;

    fn run(ctx: &ToolContext, req: ReadRequest) -> Result<Report, OpsError> {
        forward(ctx, Self::NAME, &req)
    }
}

pub const MEMORY_READ: RegisteredTool = RegisteredTool::new::<MemoryRead>();

#[cfg(test)]
mod tests {
    use super::*;

    /// **A read goes to the runner with what it names, and nothing it does
    /// not**; a context with no runner refuses it.
    #[test]
    fn a_read_is_sent_as_given() {
        let req = |category: Option<&str>, name: Option<&str>| ReadRequest {
            category: category.map(Into::into),
            name: name.map(Into::into),
        };
        assert_eq!(serde_json::to_string(&req(None, None)).unwrap(), "{}");
        assert_eq!(
            serde_json::to_string(&req(Some("people"), Some("ben"))).unwrap(),
            r#"{"category":"people","name":"ben"}"#
        );
        assert!(matches!(
            MemoryRead::run(&ToolContext::new(), req(Some("topics"), None)),
            Err(OpsError::NotConfigured)
        ));
    }
}
