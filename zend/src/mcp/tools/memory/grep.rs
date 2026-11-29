//! `memory_grep {pattern, category?}`: the facts and lines of the memories
//! that hold a pattern, ignoring case, each with its memory and number.

use serde_json::{json, Value};

use super::{category, category_schema, reading};
use crate::mcp::tools::mem::Mem;
use crate::mcp::tools::{string, Answer};

pub const NAME: &str = "memory_grep";

/// The most hits one search answers with.
const MOST: usize = 60;

pub fn definition() -> Value {
    json!({
        "name": NAME,
        "annotations": {"readOnlyHint": true},
        "description": "Search the memories for a word or phrase, ignoring case: every fact and line \
            that holds it, each with its memory (`people/ben`) and, for a fact, its number. Name a \
            `category` to search it alone. Read a memory whole with memory_read.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "What to find: a word or phrase, matched anywhere in a line, ignoring case."},
                "category": category_schema("Search this category alone.")
            },
            "required": ["pattern"],
            "additionalProperties": false
        }
    })
}

pub fn call(m: &Mem, args: &Value) -> Answer {
    let pattern = match string(args, "pattern") {
        Ok(p) => p.trim().to_string(),
        Err(e) => return Answer::error(e),
    };
    let only = match args.get("category").filter(|v| !v.is_null()) {
        Some(_) => match category(args, "category") {
            Ok(c) => Some(c),
            Err(e) => return Answer::error(e),
        },
        None => None,
    };
    reading(m, |s| Ok(s.grep(&pattern, only, MOST)))
}
