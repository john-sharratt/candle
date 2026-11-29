//! The memory tools (`docs/memories.md` §3): `memory_read`, `memory_grep`,
//! `memory_add`, `memory_edit` and `memory_remove`, over the memory files
//! beside the journals — read as the checkout holds them, and written as one
//! memories commit each. A guest reaches none of them.
//!
//! | Module | |
//! |---|---|
//! | [`read`] | the index, a category, one memory |
//! | [`grep`] | the facts and lines that hold a pattern |
//! | [`add`] | a fact, opening its memory when it is new |
//! | [`edit`] | one fact rewritten |
//! | [`remove`] | one fact, or a whole memory |

pub mod add;
pub mod edit;
pub mod grep;
pub mod read;
pub mod remove;

use journals::error::Error;
use journals::memories::{Address, Category, Sensitivity, Shelf};
use journals::store::diff::Changes;
use serde_json::{json, Value};

use super::mem::{self, Mem};
use super::{string, Answer, Ctx};

/// The `category` argument's schema: the fixed categories, each named with
/// what it holds, so a grammar built from it can name no other.
pub fn category_schema(description: &str) -> Value {
    let names: Vec<&str> = Category::ALL.iter().map(|c| c.name()).collect();
    let held: Vec<String> = Category::ALL
        .iter()
        .map(|c| format!("`{}` — {}", c.name(), c.holds()))
        .collect();
    json!({
        "type": "string",
        "enum": names,
        "description": format!("{description} One of: {}.", held.join("; ")),
    })
}

/// The `sensitivity` argument's schema: the fixed levels, each with who may be
/// told it.
pub fn sensitivity_schema() -> Value {
    let names: Vec<&str> = Sensitivity::ALL.iter().map(|s| s.name()).collect();
    let means: Vec<String> = Sensitivity::ALL
        .iter()
        .map(|s| format!("`{}` — {}", s.name(), s.means()))
        .collect();
    json!({
        "type": "string",
        "enum": names,
        "description": format!(
            "For a new memory only: who may be told it. One of: {}. `general` when left out.",
            means.join("; ")
        ),
    })
}

/// The sensitivity `args` names, when it names one.
pub fn sensitivity(args: &Value) -> Result<Option<Sensitivity>, String> {
    match args.get("sensitivity").and_then(Value::as_str) {
        None => Ok(None),
        Some(raw) => Sensitivity::parse(raw).map(Some).ok_or_else(|| {
            let names: Vec<&str> = Sensitivity::ALL.iter().map(|s| s.name()).collect();
            format!("`{raw}` is no sensitivity: {}", names.join(", "))
        }),
    }
}

/// The `name` argument's schema.
pub fn name_schema() -> Value {
    json!({
        "type": "string",
        "description": "The memory's name: a kebab-case slug of at most 40 characters, \
                        such as `ben` or `paludarium`."
    })
}

/// The category `args` names under `key`.
pub fn category(args: &Value, key: &str) -> Result<Category, String> {
    let raw = string(args, key)?;
    Category::parse(raw).ok_or_else(|| {
        let names: Vec<&str> = Category::ALL.iter().map(|c| c.name()).collect();
        format!("`{raw}` is no category: {}", names.join(", "))
    })
}

/// The memory `args` names: its `category` and `name`.
pub fn address(args: &Value) -> Result<Address, String> {
    Address::new(category(args, "category")?, string(args, "name")?)
}

/// A number `args` holds under `key`, counted from 1, when it holds one.
pub fn number(args: &Value, key: &str) -> Result<Option<usize>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_u64() {
            Some(n) if n >= 1 => Ok(Some(n as usize)),
            _ => Err(format!("`{key}` is a fact's number, counted from 1")),
        },
    }
}

/// The memory tools, by name.
pub const NAMES: [&str; 5] = [read::NAME, grep::NAME, add::NAME, edit::NAME, remove::NAME];

/// Run memory tool `name` for the caller of an MCP call.
pub fn call(ctx: &Ctx, name: &str, args: &Value) -> Answer {
    match mem::read(ctx) {
        Ok(m) => call_in(&m, name, args),
        Err(e) => Answer::error(e),
    }
}

/// Run memory tool `name` as `m`'s caller: from an MCP call, or from a
/// conversation of Zen's through its operations runner — Zend's own, or
/// npcd's Zen.
pub fn call_in(m: &Mem, name: &str, args: &Value) -> Answer {
    if let Err(e) = m.need_person() {
        return Answer::error(e);
    }
    match name {
        read::NAME => read::call(m, args),
        grep::NAME => grep::call(m, args),
        add::NAME => add::call(m, args),
        edit::NAME => edit::call(m, args),
        remove::NAME => remove::call(m, args),
        other => Answer::error(format!("`{other}` is no memory tool")),
    }
}

/// Answer a read of the memories with `read`.
pub fn reading(m: &Mem, read: impl FnOnce(&Shelf) -> Result<String, String>) -> Answer {
    match m.memory.memories().and_then(|s| read(&s)) {
        Ok(text) => Answer::ok(text),
        Err(e) => Answer::error(e),
    }
}

/// Make the change `change` works out, answering `done` once it is written.
pub fn changing(
    m: &Mem,
    done: String,
    change: impl FnOnce(&Shelf) -> Result<Changes, Error>,
) -> Answer {
    match m.memory.change_memories(change) {
        Ok(()) => Answer::ok(done),
        Err(e) => Answer::error(e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::mcp::memory::NO_MEMORY;
    use crate::mcp::tools::mem::tests::mem;

    /// **A guest reaches no memory**, a call it names wrongly is told how, and
    /// a person on a zend with no journal repository is told there is none.
    #[test]
    fn a_call_is_refused_with_why() {
        let error = |who: &str, name: &str, args: Value| {
            let a = call_in(&mem(who), name, &args);
            assert!(a.is_error, "{name} {args}");
            a.text
        };
        assert!(error("guest", read::NAME, json!({})).contains("mapped to no one"));
        assert_eq!(error("john", read::NAME, json!({})), NO_MEMORY);
        assert_eq!(
            error("john", read::NAME, json!({"category": "pets"})),
            "`pets` is no category: profile, people, areas, topics"
        );
        assert_eq!(
            error("john", grep::NAME, json!({"pattern": "  "})),
            "`pattern` is missing: it is a non-empty string"
        );
        assert_eq!(
            error(
                "john",
                edit::NAME,
                json!({"category": "people", "name": "ben", "text": "Ben is seven."})
            ),
            "say which fact: its number"
        );
        assert_eq!(
            error(
                "john",
                remove::NAME,
                json!({"category": "people", "name": "ben", "fact": 0})
            ),
            "`fact` is a fact's number, counted from 1"
        );
        assert_eq!(
            error("john", "memory_forget", json!({})),
            "`memory_forget` is no memory tool"
        );
        assert_eq!(
            error(
                "john",
                add::NAME,
                json!({"category": "topics", "name": "tax", "fact": "x", "sensitivity": "secret"})
            ),
            "`secret` is no sensitivity: public, general, confidential"
        );
    }

    /// **The categories are the fixed ones, each said with what it holds**,
    /// and every memory tool is in [`NAMES`].
    #[test]
    fn the_category_schema_is_the_fixed_categories() {
        let s = category_schema("The category.");
        assert_eq!(s["enum"], json!(["profile", "people", "areas", "topics"]));
        assert_eq!(
            sensitivity_schema()["enum"],
            json!(["public", "general", "confidential"])
        );
        assert!(s["description"]
            .as_str()
            .unwrap()
            .starts_with("The category. One of: `profile` — "));
        let defined: Vec<Value> = [
            read::definition(),
            grep::definition(),
            add::definition(),
            edit::definition(),
            remove::definition(),
        ]
        .into_iter()
        .map(|d| d["name"].clone())
        .collect();
        assert_eq!(defined, NAMES.map(Value::from).to_vec());
    }
}
