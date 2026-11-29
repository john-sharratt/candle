//! `memory_edit {category, name, fact, text}`: one fact of a memory
//! rewritten, by its number.

use serde_json::{json, Value};

use super::{address, category_schema, changing, name_schema, number};
use crate::mcp::tools::mem::Mem;
use crate::mcp::tools::{string, Answer};

pub const NAME: &str = "memory_edit";

pub fn definition() -> Value {
    json!({
        "name": NAME,
        "description": "Rewrite one fact of a memory that has changed or was wrong, by its number as \
            memory_read shows it. The fact is replaced, so the memory says only what is true now.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": category_schema("The memory's category."),
                "name": name_schema(),
                "fact": {"type": "integer", "minimum": 1, "description": "The fact's number, as memory_read shows it."},
                "text": {"type": "string", "description": "The fact as it is true now, in one sentence."}
            },
            "required": ["category", "name", "fact", "text"],
            "additionalProperties": false
        }
    })
}

pub fn call(m: &Mem, args: &Value) -> Answer {
    let (address, n, text) = match (address(args), number(args, "fact"), string(args, "text")) {
        (Ok(a), Ok(Some(n)), Ok(t)) => (a, n, t.to_string()),
        (_, Ok(None), _) => return Answer::error("say which fact: its number"),
        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => return Answer::error(e),
    };
    let done = format!("Fact {n} of {address} rewritten.");
    changing(m, done, move |s| s.edit(&address, n, &text))
}
