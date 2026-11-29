//! `memory_add {category, name, fact, how?, description?}`: a fact added to a
//! memory, which is opened when it is new.

use journals::memories::{INFERRED, STATED};
use serde_json::{json, Value};

use super::{address, category_schema, changing, name_schema, sensitivity, sensitivity_schema};
use crate::mcp::tools::mem::Mem;
use crate::mcp::tools::{string, Answer};

pub const NAME: &str = "memory_add";

pub fn definition() -> Value {
    json!({
        "name": NAME,
        "description": "Add one fact to a memory: something true now about a person, a project or a \
            standing interest, worth knowing in any later conversation. Put it in the memory it is \
            about — memory_read lists them — and open a new one only when none fits, giving it a \
            `description` of what it holds and when to read it. One fact a call, in a sentence; a \
            fact that changed is memory_edit, never a second fact beside the old.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": category_schema("The memory's category."),
                "name": name_schema(),
                "fact": {"type": "string", "description": "The fact, in one sentence, as it is true now."},
                "how": {"type": "string", "enum": [STATED, INFERRED], "description": "`stated` when somebody said it, `inferred` when you concluded it. `stated` when left out."},
                "description": {"type": "string", "description": "For a new memory only: what it holds and when to read it, in a line."},
                "sensitivity": sensitivity_schema()
            },
            "required": ["category", "name", "fact"],
            "additionalProperties": false
        }
    })
}

pub fn call(m: &Mem, args: &Value) -> Answer {
    let (address, fact) = match (address(args), string(args, "fact")) {
        (Ok(a), Ok(f)) => (a, f.to_string()),
        (Err(e), _) | (_, Err(e)) => return Answer::error(e),
    };
    let how = args
        .get("how")
        .and_then(Value::as_str)
        .unwrap_or(STATED)
        .to_string();
    let description = args
        .get("description")
        .and_then(Value::as_str)
        .map(str::to_string);
    let sensitivity = match sensitivity(args) {
        Ok(s) => s,
        Err(e) => return Answer::error(e),
    };
    let done = format!("Added to {address}.");
    changing(m, done, move |s| {
        s.add(&address, &how, &fact, description.as_deref(), sensitivity)
    })
}
