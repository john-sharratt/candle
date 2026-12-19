//! How many definitions a sealed section holds, for a part counted by them
//! ([`super::count::QuestionCount::per_definitions`]).
//!
//! A section is sealed as the parts a `file_read` of its lines shows, and the
//! carver names each code item it finds — a function, a type, a constant, a
//! macro — by its scope, which the part's fence carries
//! (`` ```rust file=… part=r7Lm lines=120-122 scope="impl KvCache > fn seal_chunk" ``,
//! `doc_units::render::block`). An `#include` or a run of lines no item claims
//! has no scope, and a file's leading comment block is shown under the one
//! scope no item names, [`FILE_HEADER_SCOPE`]. So a section's definitions are
//! the distinct scopes its fences name but that one, an item cut into
//! `[part N]`s counted once, read from the tokens the section was sealed
//! with — what the draft is shown.
//!
//! A language the carver does not parse names no scope anywhere, which says
//! nothing about what it defines, so it is not counted at all ([`counted`]).

use std::collections::{BTreeSet, HashMap};
use std::sync::{Mutex, OnceLock};

use candle_conversation::files::files_owner;
use candle_conversation::files::names::chunk_name;
use candle_conversation::files::FileRecord;
use candle_conversation::ConversationEngine;
use doc_units::carve::types::FILE_HEADER_SCOPE;
use doc_units::Language;

/// Whether a file at `path` is in a language the carver parses into code
/// items, so its sections' definitions say what it defines.
pub fn counted(path: &str) -> bool {
    !matches!(
        Language::of_path(path),
        Language::PlainText
            | Language::Markdown
            | Language::Yaml
            | Language::Toml
            | Language::Json
            | Language::Html
            | Language::Css
    )
}

/// The definitions sealed section text `text` holds: the distinct scopes its
/// fences name but the file header's, an item's `[part N]`s one.
pub fn in_section(text: &str) -> usize {
    text.lines()
        .filter(|line| line.starts_with("```") && line.contains(" part="))
        .filter_map(scope_of)
        .map(|scope| whole_item(&scope).to_string())
        .filter(|scope| scope != FILE_HEADER_SCOPE && !names_a_module(scope))
        .collect::<BTreeSet<_>>()
        .len()
}

/// Whether `scope` is a module itself rather than an item in one. A module
/// declared `pub mod fit;` defines nothing in the file declaring it — its items
/// are another file's — and an inline module's items are counted by their own
/// scopes (`mod tests > fn check`). `reading_adapter/mod.rs`, fourteen `pub
/// mod`s and their re-exports, was asked fourteen questions of definitions it
/// does not hold, and its draft said so (BlackWorld, 2026-12-19).
fn names_a_module(scope: &str) -> bool {
    scope
        .rsplit(" > ")
        .next()
        .is_some_and(|last| last.starts_with("mod "))
}

/// The `scope="…"` a fence line names, unquoted.
fn scope_of(fence: &str) -> Option<String> {
    let (_, rest) = fence.split_once(" scope=\"")?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => out.push(chars.next()?),
            '"' => return Some(out),
            c => out.push(c),
        }
    }
    None
}

/// `scope` without the `[part N]` an item cut into parts carries.
fn whole_item(scope: &str) -> &str {
    match scope.rsplit_once(" [part ") {
        Some((item, n))
            if n.strip_suffix(']')
                .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())) =>
        {
            item
        }
        _ => scope,
    }
}

/// Sections counted, by their sealed name: a name is a path, a blob and lines,
/// so what it counts never changes.
static COUNTED: OnceLock<Mutex<HashMap<String, Option<usize>>>> = OnceLock::new();

/// The definitions section `i` of `record` holds, `None` where its language
/// is not counted or this process holds no sealed text of it. Each section is
/// decoded once a process.
pub fn of_section(engine: &ConversationEngine, record: &FileRecord, i: usize) -> Option<usize> {
    if !counted(&record.path) {
        return None;
    }
    let name = chunk_name(&record.path, &record.blob, record.chunks.get(i)?.lines);
    let memo = COUNTED.get_or_init(Mutex::default);
    if let Some(&held) = memo.lock().expect("the definitions memo").get(&name) {
        return held;
    }
    let held = {
        let conversation = engine.conversation();
        let read = conversation.read();
        read.owned_section_named(files_owner(), &name)
            .map(|section| {
                let tokens = read.section_tokens_of(section);
                in_section(
                    &engine
                        .tokenizer()
                        .decode(&tokens, false)
                        .unwrap_or_default(),
                )
            })
    };
    memo.lock()
        .expect("the definitions memo")
        .insert(name, held);
    held
}

#[cfg(test)]
mod tests {
    use doc_units::render::{blocks, Source};
    use doc_units::Doc;

    use super::*;

    /// A section as it is sealed: every part of `text`, carved as `path`.
    fn sealed(path: &str, text: &str) -> String {
        let doc = Doc::new(path, text);
        blocks(
            &doc,
            0..doc.units().len(),
            Source {
                file: path,
                tag: "",
            },
        )
    }

    /// **A file that only gathers others defines nothing**: `motion.cu`'s
    /// header comment and its one `#include` name no scope.
    #[test]
    fn an_include_only_kernel_file_defines_nothing() {
        let text =
            "// The motion crate's kernels, as one image. Each part of the crate that works on\n\
                    // the card keeps its kernels in a file of its own, included here.\n\
                    //\n\
                    // Design: docs/project/motion.md\n\
                    \n\
                    #include \"cast.cuh\"\n";
        assert_eq!(
            in_section(&sealed("crates/motion/kernels/motion.cu", text)),
            0
        );
    }

    /// **Each code item is one definition**, a type and the methods of its
    /// impl alike.
    #[test]
    fn each_code_item_is_one_definition() {
        let text = "//! A cache.\n\
                    //! Holds things.\n\
                    \n\
                    pub struct Cache {\n    n: usize,\n}\n\
                    \n\
                    impl Cache {\n    pub fn new() -> Self {\n        Self { n: 0 }\n    }\n\
                    \n    pub fn len(&self) -> usize {\n        self.n\n    }\n}\n\
                    \n\
                    pub const LIMIT: usize = 4;\n";
        let section = sealed("src/cache.rs", text);
        assert_eq!(in_section(&section), 4, "{section}");
    }

    /// **A module file that declares and re-exports others defines nothing**,
    /// and an inline module's items are each one definition.
    #[test]
    fn module_declarations_define_nothing() {
        let text = "//! The reading adapter.\n\
                    //! Its parts.\n\
                    \n\
                    pub mod bolt_on;\n\
                    pub mod fit;\n\
                    pub mod pair;\n\
                    \n\
                    pub use bolt_on::{Fitted, ReadingAdapter};\n\
                    pub use pair::ReadingPair;\n";
        let section = sealed("src/reading_adapter/mod.rs", text);
        assert_eq!(in_section(&section), 0, "{section}");
        let inline = "fn top() {}\n\
                      \n\
                      #[cfg(test)]\n\
                      mod tests {\n    fn check_one() {}\n\n    fn check_two() {}\n}\n";
        let section = sealed("src/a.rs", inline);
        assert_eq!(in_section(&section), 3, "{section}");
    }

    /// **An item cut into parts is one definition**, and a scope is read
    /// with its escapes.
    #[test]
    fn an_item_cut_into_parts_is_counted_once() {
        let fences = "```rust file=a.rs part=AAAA lines=1-80 scope=\"fn big [part 1]\"\n +1 x\n```\n\
                      ```rust file=a.rs part=BBBB lines=81-90 scope=\"fn big [part 2]\"\n +1 y\n```\n\
                      ```rust file=a.rs part=CCCC lines=91 scope=\"impl Q<\\\"a\\\"> > fn get\"\n +1 z\n```\n\
                      ```rust file=a.rs part=DDDD lines=92\n +1 // a comment\n```\n";
        assert_eq!(in_section(fences), 2);
        assert_eq!(
            scope_of("```rust file=a.rs part=C lines=1 scope=\"impl Q<\\\"a\\\"> > fn get\""),
            Some("impl Q<\"a\"> > fn get".to_string())
        );
        assert_eq!(whole_item("fn big [part 12]"), "fn big");
        assert_eq!(whole_item("fn [part x]"), "fn [part x]");
    }

    /// **Only a language the carver parses into code items is counted.**
    #[test]
    fn only_a_parsed_code_language_is_counted() {
        assert!(counted("battle-cities/crates/motion/kernels/motion.cu"));
        assert!(counted("candle/zend/src/lib.rs"));
        assert!(counted("yenbot/apps/lifecycle/app.js"));
        assert!(!counted("candle/kernels/shade.wgsl"));
        assert!(!counted("candle/src/query.sql"));
        assert!(!counted("candle/docs/paper.md"));
    }
}
