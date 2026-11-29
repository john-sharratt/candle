//! `memory_read {category?, name?}`: every category with its memories, one
//! category's memories, or one memory whole, its facts numbered.

use serde_json::{json, Value};

use super::{address, category, category_schema, name_schema, reading};
use crate::mcp::tools::mem::Mem;
use crate::mcp::tools::Answer;

pub const NAME: &str = "memory_read";

pub fn definition() -> Value {
    json!({
        "name": NAME,
        "annotations": {"readOnlyHint": true},
        "description": "Read the memories: what is known now of the people the household's assistants \
            talk to and what they are about, one fact a line, kept current. With nothing, every \
            category and the memories in it, each with what it holds; with a `category`, its \
            memories; with a `category` and a `name`, that memory whole, its facts numbered — the \
            numbers memory_edit and memory_remove take. A memory is what is true now; a journal \
            is what was said and done.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": category_schema("The category to read."),
                "name": name_schema()
            },
            "additionalProperties": false
        }
    })
}

pub fn call(m: &Mem, args: &Value) -> Answer {
    let has = |k: &str| args.get(k).is_some_and(|v| !v.is_null());
    match (has("category"), has("name")) {
        (false, false) => reading(m, |s| Ok(s.index())),
        (true, false) => match category(args, "category") {
            Ok(c) => reading(m, |s| Ok(s.category(c))),
            Err(e) => Answer::error(e),
        },
        (_, true) => match address(args) {
            Ok(a) => reading(m, |s| s.read(&a).map_err(|e| e.to_string())),
            Err(e) => Answer::error(e),
        },
    }
}
