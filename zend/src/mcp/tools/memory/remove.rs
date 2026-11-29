//! `memory_remove {category, name, fact?}`: one fact of a memory removed, or
//! with no `fact` the whole memory.

use serde_json::{json, Value};

use super::{address, category_schema, changing, name_schema, number};
use crate::mcp::tools::mem::Mem;
use crate::mcp::tools::Answer;

pub const NAME: &str = "memory_remove";

pub fn definition() -> Value {
    json!({
        "name": NAME,
        "description": "Remove a fact that is no longer true and has nothing to replace it, by its \
            number as memory_read shows it; with no `fact`, remove the whole memory. A fact that \
            changed is memory_edit, not a removal.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": category_schema("The memory's category."),
                "name": name_schema(),
                "fact": {"type": "integer", "minimum": 1, "description": "The fact's number; leave it out to remove the whole memory."}
            },
            "required": ["category", "name"],
            "additionalProperties": false
        }
    })
}

pub fn call(m: &Mem, args: &Value) -> Answer {
    let (address, n) = match (address(args), number(args, "fact")) {
        (Ok(a), Ok(n)) => (a, n),
        (Err(e), _) | (_, Err(e)) => return Answer::error(e),
    };
    let done = match n {
        Some(n) => format!("Fact {n} of {address} removed."),
        None => format!("{address} removed."),
    };
    changing(m, done, move |s| s.remove(&address, n))
}
