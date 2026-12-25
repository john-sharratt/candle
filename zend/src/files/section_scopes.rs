//! The code items a sealed section's text names.
//!
//! A section is sealed as the parts a `file_read` of its lines shows, and the
//! carver names each code item it finds — a function, a type, a constant, a
//! macro — by its scope, which the part's fence carries
//! (`` ```rust file=… part=r7Lm lines=120-122 scope="impl KvCache > fn seal_chunk" ``,
//! `doc_units::render::block`).

use doc_units::carve::types::FILE_HEADER_SCOPE;

/// The distinct scopes the fences of section text `text` name, in the order
/// they stand: an item cut into `[part N]`s once, and neither the file header's
/// nor a module's own.
pub fn scopes(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for scope in text
        .lines()
        .filter(|line| line.starts_with("```") && line.contains(" part="))
        .filter_map(scope_of)
    {
        let scope = whole_item(&scope);
        if scope != FILE_HEADER_SCOPE
            && !names_a_module(scope)
            && !out.iter().any(|held| held == scope)
        {
            out.push(scope.to_string());
        }
    }
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each item once, in order**, a scope read with its escapes; a part with
    /// no scope, the file's header and a module itself name none.
    #[test]
    fn each_item_is_named_once_in_order() {
        let fences = "```rust file=a.rs part=AAAA lines=1-80 scope=\"fn big [part 1]\"\n +1 x\n```\n\
                      ```rust file=a.rs part=BBBB lines=81-90 scope=\"fn big [part 2]\"\n +1 y\n```\n\
                      ```rust file=a.rs part=CCCC lines=91 scope=\"impl Q<\\\"a\\\"> > fn get\"\n +1 z\n```\n\
                      ```rust file=a.rs part=EEEE lines=92 scope=\"file header\"\n +1 z\n```\n\
                      ```rust file=a.rs part=FFFF lines=93 scope=\"mod b\"\n +1 z\n```\n\
                      ```rust file=a.rs part=DDDD lines=94\n +1 // a comment\n```\n";
        assert_eq!(scopes(fences), vec!["fn big", "impl Q<\"a\"> > fn get"]);
        assert_eq!(whole_item("fn big [part 12]"), "fn big");
        assert_eq!(whole_item("fn [part x]"), "fn [part x]");
    }
}
