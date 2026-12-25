//! The header a section of a file opens on: which file it is of, which lines of
//! it, what the file is for and what the section defines.
//!
//! Read one after another, the headers of the placed sections are the scaffold
//! the stored sections hang from (`docs/section_scaffold.md`), so each says what
//! tells its section from its neighbours in its first tokens.

use std::collections::HashSet;

use candle_conversation::files::LineSpan;

use super::item_name::bare;
use super::section_scopes::scopes;

/// The most characters a header's account of its file, and of what its section
/// defines, each take.
const ABOUT_CHARS: usize = 140;
const DEFINES_CHARS: usize = 200;

/// [`header`] with `summary`, Zen's line on the section, for its account, and
/// the names it defines bare, the public ones first.
pub fn named_header(
    path: &str,
    lines: LineSpan,
    total: u32,
    text: &str,
    summary: Option<&str>,
) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    let mut out = format!(
        "## {name}, lines {}-{} of {total}\nFile: {path}\n",
        lines.first, lines.last
    );
    if let Some(summary) = summary {
        out.push_str(summary);
        out.push('\n');
    }
    let defines = joined(bare_names(text));
    if !defines.is_empty() {
        out.push_str(&format!("Defines: {defines}\n"));
    }
    out.push('\n');
    out
}

/// The names of the items `text` defines, those it makes public first, each
/// without its keyword; or the headings it holds.
fn bare_names(text: &str) -> Vec<String> {
    let (mut public, mut own) = (Vec::new(), Vec::new());
    for part in text.split("\n```\n") {
        if keyed(part) {
            continue;
        }
        let Some(scope) = scopes(part).into_iter().next() else {
            continue;
        };
        if scope.starts_with("mod tests") {
            continue;
        }
        let name = bare(&scope);
        if !names_an_item(&name) {
            continue;
        }
        let last = name.rsplit("::").next().unwrap_or(&name).to_string();
        let shown = part.lines().filter_map(source_line).any(|l| {
            let l = l.trim_start();
            (l.starts_with("pub ") || l.starts_with("export ")) && l.contains(&last)
        });
        let into = match shown {
            true => &mut public,
            false => &mut own,
        };
        into.push(name);
    }
    public.extend(own);
    let mut seen = HashSet::new();
    public.retain(|n| seen.insert(n.clone()));
    let owned: HashSet<String> = public
        .iter()
        .filter_map(|n| n.rsplit_once("::").map(|(_, last)| last.to_string()))
        .collect();
    public.retain(|n| n.contains("::") || !owned.contains(n));
    match public.is_empty() && fence_tag(text) == Some("markdown") {
        true => headings(text),
        false => public,
    }
}

/// The language the first fence of `text` names, `rust` of
/// `` ```rust file=… part=… ``; empty for a file whose extension names none,
/// `None` for text with no fence.
fn fence_tag(text: &str) -> Option<&str> {
    let fence = text
        .lines()
        .find(|line| line.starts_with("```") && line.contains(" part="))?;
    fence.strip_prefix("```")?.split(' ').next()
}

/// Whether `part` is of a file of keys — YAML, TOML, JSON — whose top-level
/// keys its siblings share, so naming them tells no section from another.
fn keyed(part: &str) -> bool {
    fence_tag(part).is_some_and(|tag| matches!(tag, "yaml" | "toml" | "json"))
}

/// Whether a line opening on `#` is a comment in the language `tag` names. In
/// the others it is a preprocessor directive or an attribute.
fn hash_comments(tag: &str) -> bool {
    !matches!(
        tag,
        "rust" | "c" | "cpp" | "java" | "javascript" | "typescript" | "go" | "css"
    )
}

/// Whether `name` is an item's own: not the carver's word for a part with no
/// item, not a placeholder, a one-letter local, or an `impl` of a tuple.
fn names_an_item(name: &str) -> bool {
    !matches!(name, "lexical_declaration" | "preamble" | "document")
        && name.chars().count() > 1
        && !name.contains(['(', ')'])
}

/// The header of the section holding `lines` of the `total`-line file at the
/// workspace path `path`: `text` is the section's own, and `about` what the file
/// is for ([`about`]).
pub fn header(path: &str, lines: LineSpan, total: u32, text: &str, about: Option<&str>) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    let mut out = format!(
        "## {name}, lines {}-{} of {total}\nFile: {path}\n",
        lines.first, lines.last
    );
    if let Some(about) = about {
        out.push_str(&format!("About: {about}\n"));
    }
    let defines = named(text);
    if !defines.is_empty() {
        out.push_str(&format!("Holds: {defines}\n"));
    }
    out.push('\n');
    out
}

/// What the file whose first section's text is `first` says it is for: the
/// first sentence of its opening comment, or its first heading. `None` when it
/// opens on neither. A shebang line, and a line opening on `#` in a language
/// that does not comment with it — `#pragma once`, `#include`, `#![allow(..)]`
/// — is no comment: the comment is looked for past it.
pub fn about(first: &str) -> Option<String> {
    let hashed = hash_comments(fence_tag(first).unwrap_or_default());
    let mut said = String::new();
    for line in first.lines().filter_map(source_line) {
        let line = line.trim();
        if line.starts_with("#!") || (!hashed && line.starts_with('#')) {
            match said.is_empty() {
                true => continue,
                false => break,
            }
        }
        let text = ["//!", "///", "//", "#", "\"\"\""]
            .iter()
            .find_map(|mark| line.strip_prefix(mark))
            .map(|rest| {
                rest.trim_start_matches('#')
                    .trim()
                    .trim_end_matches("\"\"\"")
                    .trim_end()
            });
        match text {
            Some(text) if !text.is_empty() => {
                if !said.is_empty() {
                    said.push(' ');
                }
                said.push_str(text);
                if let Some(end) = said.find(". ").or(said.strip_suffix('.').map(str::len)) {
                    said.truncate(end);
                    break;
                }
                if line.starts_with('#') || said.chars().count() > ABOUT_CHARS {
                    break;
                }
            }
            _ if said.is_empty() && line.is_empty() => {}
            _ => break,
        }
    }
    (!said.is_empty()).then(|| clip(&said, ABOUT_CHARS))
}

/// The items `text` defines, or the headings it holds, as many as fit.
fn named(text: &str) -> String {
    let mut names: Vec<String> = scopes(text)
        .iter()
        .filter(|s| !s.starts_with("mod tests"))
        .map(|s| short(s))
        .collect();
    if names.is_empty() {
        names = headings(text);
    }
    joined(names)
}

/// The Markdown headings `text` holds, none of them a line of a fenced
/// example.
fn headings(text: &str) -> Vec<String> {
    let mut fenced = false;
    text.lines()
        .filter_map(source_line)
        .filter(|l| {
            if l.trim_start().starts_with("```") {
                fenced = !fenced;
                return false;
            }
            !fenced && l.starts_with('#') && l.trim_start_matches('#').starts_with(' ')
        })
        .map(|l| l.trim_start_matches('#').trim().to_string())
        .collect()
}

/// `names` in one line, as many as fit.
fn joined(names: Vec<String>) -> String {
    let mut out = String::new();
    for name in names {
        if out.chars().count() + name.chars().count() + 2 > DEFINES_CHARS {
            break;
        }
        if !out.is_empty() {
            out.push_str(", ");
        }
        out.push_str(&name);
    }
    out
}

/// `scope` as a header names it: a method by its type, `KvCache::seal_chunk`,
/// and any other item as its own last part.
fn short(scope: &str) -> String {
    let parts: Vec<&str> = scope.split(" > ").collect();
    let last = parts.last().copied().unwrap_or(scope);
    let owner = parts
        .iter()
        .rev()
        .nth(1)
        .and_then(|p| p.strip_prefix("impl "))
        .map(|o| o.rsplit(" for ").next().unwrap_or(o));
    match (owner, last.strip_prefix("fn ")) {
        (Some(owner), Some(method)) => format!("{owner}::{method}"),
        _ => last.to_string(),
    }
}

/// The file's own text on a rendered line, ` +12 let x = 1;`; `None` for a
/// fence.
fn source_line(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix('+')?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    (digits > 0).then(|| rest[digits..].strip_prefix(' ').unwrap_or(&rest[digits..]))
}

/// `text` cut to `most` characters at a word's end.
fn clip(text: &str, most: usize) -> String {
    if text.chars().count() <= most {
        return text.to_string();
    }
    let cut: String = text.chars().take(most).collect();
    cut.rsplit_once(' ')
        .map_or(cut.clone(), |(head, _)| head.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CODE: &str = "```rust file=r/a/cache.rs part=AAAA lines=1-3 scope=\"file header\"\n\
                        \u{20}+1 //! The cache of a slot. Its chunks\n +2 //! are shared.\n```\n\
                        ```rust file=r/a/cache.rs part=BBBB lines=5 scope=\"struct Cache\"\n +1 pub struct Cache;\n```\n\
                        ```rust file=r/a/cache.rs part=CCCC lines=7-9 scope=\"impl Cache > fn len\"\n +1 fn len\n```\n\
                        ```rust file=r/a/cache.rs part=DDDD lines=11 scope=\"mod tests > fn holds\"\n +1 fn holds\n```\n\n";

    /// **A header names its file, its lines, what the file is for and what the
    /// section defines**, a method by its type and no test.
    #[test]
    fn a_header_says_what_its_section_is() {
        let lines = LineSpan { first: 1, last: 9 };
        assert_eq!(
            header("r/a/cache.rs", lines, 40, CODE, about(CODE).as_deref()),
            "## cache.rs, lines 1-9 of 40\nFile: r/a/cache.rs\n\
             About: The cache of a slot\nHolds: struct Cache, Cache::len\n\n"
        );
    }

    /// **A document is named by its headings**, and is for what its first says.
    #[test]
    fn a_document_is_named_by_its_headings() {
        let text = "```markdown file=r/a.md part=AAAA lines=1-2\n +1 # The plan\n +2 Words.\n```\n\
                    ```markdown file=r/a.md part=BBBB lines=4\n +1 ## Costs\n```\n\n";
        let lines = LineSpan { first: 1, last: 4 };
        assert_eq!(
            header("r/a.md", lines, 4, text, about(text).as_deref()),
            "## a.md, lines 1-4 of 4\nFile: r/a.md\nAbout: The plan\nHolds: The plan, Costs\n\n"
        );
    }

    /// **A section with nothing to say but where it is says that alone.**
    #[test]
    fn a_bare_section_says_where_it_is() {
        let text = "```yaml file=r/a.yaml part=AAAA lines=1\n +1 a: 1\n```\n\n";
        assert_eq!(about(text), None);
        assert_eq!(
            header("r/a.yaml", LineSpan { first: 1, last: 1 }, 1, text, None),
            "## a.yaml, lines 1-1 of 1\nFile: r/a.yaml\n\n"
        );
    }

    /// **Zen's line stands for the account, and the names are bare, the public
    /// ones first.**
    #[test]
    fn a_named_header_puts_the_public_names_first() {
        let text = "```rust file=r/a.rs part=AAAA lines=1 scope=\"fn own\"\n +1 fn own() {}\n```\n\
                    ```rust file=r/a.rs part=BBBB lines=3 scope=\"impl Q > fn get\"\n +1 pub fn get(&self) {}\n```\n\
                    ```rust file=r/a.rs part=CCCC lines=5 scope=\"mod tests > fn t\"\n +1 fn t() {}\n```\n\n";
        assert_eq!(
            named_header(
                "r/a.rs",
                LineSpan { first: 1, last: 5 },
                9,
                text,
                Some("Reads a queue.")
            ),
            "## a.rs, lines 1-5 of 9\nFile: r/a.rs\nReads a queue.\nDefines: Q::get, own\n\n"
        );
    }

    /// **Only an item's own name is named**: no placeholder, no tuple's `impl`,
    /// no bare name beside its owner's, no key of a file of keys, and no
    /// heading of a fenced example.
    #[test]
    fn only_an_items_own_name_is_named() {
        let part = |scope: &str| {
            format!("```rust file=r/a.rs part=AAAA lines=1 scope=\"{scope}\"\n +1 x\n```\n")
        };
        let text: String = [
            "const _",
            "static W",
            "impl (D1, D2) > fn dims",
            "fn to_index",
            "impl usize > fn to_index",
            "struct Shape",
        ]
        .iter()
        .map(|s| part(s))
        .collect();
        assert_eq!(bare_names(&text), vec!["usize::to_index", "Shape"]);
        let keys = "```yaml file=r/t.yaml part=AAAA lines=1 scope=\"name\"\n +1 name: a\n```\n";
        assert_eq!(bare_names(keys), Vec::<String>::new());
        let doc = "```markdown file=r/a.md part=AAAA lines=1-5\n +1 # Plan\n +2 ```\n +3 # Research\n +4 ```\n +5 ## Costs\n```\n";
        assert_eq!(bare_names(doc), vec!["Plan", "Costs"]);
    }

    /// **A method of a generic type is named by the type's name**, and an
    /// `impl` that is a part of its own by its type's.
    #[test]
    fn a_generic_types_method_is_named_by_the_type() {
        let text: String = [
            "impl Map<K, V> > fn get",
            "impl Cache<'a, T> > fn len",
            "impl From<u8> for Pair<A, B>",
            "impl Box<dyn Reader> > fn read",
            "struct Shape",
        ]
        .iter()
        .map(|scope| {
            format!("```rust file=r/a.rs part=AAAA lines=1 scope=\"{scope}\"\n +1 x\n```\n")
        })
        .collect();
        assert_eq!(
            bare_names(&text),
            vec!["Map::get", "Cache::len", "Pair", "Box::read", "Shape"]
        );
        assert_eq!(
            named_header("r/a.rs", LineSpan { first: 1, last: 5 }, 5, &text, None),
            "## a.rs, lines 1-5 of 5\nFile: r/a.rs\n\
             Defines: Map::get, Cache::len, Pair, Box::read, Shape\n\n"
        );
    }

    /// **Only a document is named by its headings**: a comment of a file of
    /// keys, or of a script with no item, is no definition.
    #[test]
    fn a_comment_is_not_a_definition() {
        let none = Vec::<String>::new();
        let yaml = "```yaml file=r/t.yaml part=AAAA lines=1-2 scope=\"hosts\"\n +1 # The hosts\n +2 hosts: 1\n```\n";
        assert_eq!(bare_names(yaml), none);
        let toml =
            "```toml file=r/Cargo.toml part=AAAA lines=1-2\n +1 # Crates\n +2 [workspace]\n```\n";
        assert_eq!(bare_names(toml), none);
        let sh =
            "```bash file=r/b.sh part=AAAA lines=1-2\n +1 # Install deps\n +2 apt install x\n```\n";
        assert_eq!(bare_names(sh), none);
        let plain =
            "``` file=r/Dockerfile part=AAAA lines=1-2\n +1 # Build stage\n +2 FROM rust\n```\n";
        assert_eq!(bare_names(plain), none);
        assert_eq!(
            named_header("r/b.sh", LineSpan { first: 1, last: 2 }, 2, sh, None),
            "## b.sh, lines 1-2 of 2\nFile: r/b.sh\n\n"
        );
    }

    /// **A directive, an attribute or a shebang is not the opening comment**:
    /// the first comment past it is.
    #[test]
    fn a_directive_is_not_the_opening_comment() {
        let of = |tag: &str, lines: &[&str]| {
            let body: String = lines
                .iter()
                .enumerate()
                .map(|(i, l)| format!(" +{} {l}\n", i + 1))
                .collect();
            about(&format!(
                "```{tag} file=r/a part=AAAA lines=1-9\n{body}```\n\n"
            ))
        };
        assert_eq!(of("c", &["#pragma once"]), None);
        assert_eq!(of("c", &["#include <cuda.h>", "int x;"]), None);
        assert_eq!(of("rust", &["#![allow(dead_code)]"]), None);
        assert_eq!(of("python", &["#!/usr/bin/env python3", "import os"]), None);
        assert_eq!(
            of("c", &["#pragma once", "", "// The arena table. Rows."]),
            Some("The arena table".to_string())
        );
        assert_eq!(
            of(
                "rust",
                &["#![allow(dead_code)]", "//! The cache of a slot."]
            ),
            Some("The cache of a slot".to_string())
        );
        assert_eq!(
            of("bash", &["#!/bin/sh", "# Installs the daemon.", "set -e"]),
            Some("Installs the daemon".to_string())
        );
        assert_eq!(
            of("cpp", &["// The kernels' table", "#include <a.h>"]),
            Some("The kernels' table".to_string())
        );
        assert_eq!(
            of("python", &["\"\"\"Reads a queue.\"\"\"", "import os"]),
            Some("Reads a queue".to_string())
        );
        assert_eq!(
            of("yaml", &["# The hosts of the cluster.", "hosts: 1"]),
            Some("The hosts of the cluster".to_string())
        );
    }

    /// **What it names is cut to its room** at a whole name, and an account at
    /// a whole word.
    #[test]
    fn a_header_is_cut_at_whole_names() {
        let text: String = (0..60)
            .map(|i| {
                format!(
                    "```rust file=a.rs part=AA lines={i} scope=\"fn item_{i:02}\"\n +1 x\n```\n"
                )
            })
            .collect();
        let held = named(&text);
        assert!(held.starts_with("fn item_00, fn item_01"), "{held}");
        assert!(held.ends_with("fn item_15"), "{held}");
        assert_eq!(clip("one two three", 9), "one two");
    }
}
