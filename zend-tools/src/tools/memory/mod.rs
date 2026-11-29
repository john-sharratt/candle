//! Memory tools (`docs/memories.md` §3): `memory_read`, `memory_grep`,
//! `memory_add`, `memory_edit` and `memory_remove`, over the household's
//! memory files beside the journals.
//!
//! Each goes to the daemon's runner, which runs zend's own implementation
//! (`zend::mcp::tools::memory`) as the person the conversation is with — the
//! one implementation the MCP connector and npcd's Zen reach too — and holds a
//! write from a turn that read content from outside for that person's
//! approval.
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

pub use add::MEMORY_ADD;
pub use edit::MEMORY_EDIT;
pub use grep::MEMORY_GREP;
pub use read::MEMORY_READ;
pub use remove::MEMORY_REMOVE;

#[cfg(test)]
mod tests {
    use journals::memories::{Category, Sensitivity, INFERRED, STATED};
    use serde_json::Value;

    use super::{add, edit, grep, read, remove};
    use crate::definitions;

    /// **Every memory tool's `category` is the fixed categories, exactly**, in
    /// their order, so the grammar a model calls under names no other; and
    /// `how` is the two ways a fact is known.
    #[test]
    fn the_categories_are_journals_own() {
        let categories: Vec<&str> = Category::ALL.iter().map(|c| c.name()).collect();
        let values = |v: &Value| -> Vec<String> {
            v["enum"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_str().unwrap().to_string())
                .collect()
        };
        for name in [
            read::MEMORY_READ.name,
            grep::MEMORY_GREP.name,
            add::MEMORY_ADD.name,
            edit::MEMORY_EDIT.name,
            remove::MEMORY_REMOVE.name,
        ] {
            let def = definitions::find(name).unwrap_or_else(|| panic!("{name} has no definition"));
            assert_eq!(
                values(&def.parameters["properties"]["category"]),
                categories,
                "{name}"
            );
        }
        let add = definitions::find(add::MEMORY_ADD.name).unwrap();
        assert_eq!(
            values(&add.parameters["properties"]["how"]),
            [STATED, INFERRED]
        );
        let levels: Vec<&str> = Sensitivity::ALL.iter().map(|s| s.name()).collect();
        assert_eq!(values(&add.parameters["properties"]["sensitivity"]), levels);
    }
}
