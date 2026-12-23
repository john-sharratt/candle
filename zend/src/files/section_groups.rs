//! The parts of a file that span more than one of its sections, from the
//! file's own units (`docs/placed_section_layout.md` §3.5c), for its record to
//! carry: a section that enters brings the part it belongs to.
//!
//! - **Markdown and plain text:** each heading's subtree — the heading's unit
//!   and every unit after it up to the next heading at its level or above.
//! - **Code:** each run of units under one enclosing item — the methods of an
//!   `impl`, the items of a `mod`, at every depth — and the parts of one item
//!   split across units; and the file's first section is its head.
//!
//! A part is kept as the run of sections its lines fall in, when it spans more
//! than one. An outer part comes before the parts inside it.

use candle_conversation::files::{LineSpan, SectionGroups, SectionRun};
use doc_units::{Doc, Language, Unit};

/// The groups of the file at `path` holding `text`, cut into `sections`.
pub fn section_groups(path: &str, text: &str, sections: &[LineSpan]) -> SectionGroups {
    if sections.len() < 2 {
        return SectionGroups::default();
    }
    let doc = Doc::new(path, text);
    let language = doc.language();
    let parts = match language {
        Language::Markdown | Language::PlainText => heading_parts(&doc),
        _ if is_code(language) => item_parts(doc.units()),
        _ => Vec::new(),
    };
    let section_of = |line: u32| {
        sections
            .iter()
            .position(|s| s.first <= line && line <= s.last)
    };
    let mut runs: Vec<SectionRun> = parts
        .into_iter()
        .filter_map(|(first, last)| {
            Some(SectionRun {
                first: section_of(first)? as u32,
                last: section_of(last)? as u32,
            })
        })
        .filter(|r| r.last > r.first)
        .collect();
    runs.sort_by(|a, b| a.first.cmp(&b.first).then(b.last.cmp(&a.last)));
    runs.dedup();
    SectionGroups {
        head: is_code(language),
        runs,
    }
}

/// Whether `language` is code, whose first section is its file's head.
fn is_code(language: Language) -> bool {
    matches!(
        language,
        Language::Rust
            | Language::Python
            | Language::TypeScript
            | Language::Tsx
            | Language::JavaScript
            | Language::Go
            | Language::C
            | Language::Cpp
            | Language::Java
            | Language::Ruby
            | Language::Php
            | Language::Bash
    )
}

/// The level of the heading `line` is, 1 for `#` to 6 for `######`.
fn heading_level(line: &str) -> Option<usize> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    let rest = &line[hashes..];
    ((1..=6).contains(&hashes) && (rest.is_empty() || rest.starts_with([' ', '\t', '\r', '\n'])))
        .then_some(hashes)
}

/// Each heading's subtree as its first and last line, from 1.
fn heading_parts(doc: &Doc) -> Vec<(u32, u32)> {
    let units = doc.units();
    let levels: Vec<Option<usize>> = units
        .iter()
        .map(|u| doc.lines().get(u.start).and_then(|l| heading_level(l)))
        .collect();
    let mut out = Vec::new();
    for (i, level) in levels.iter().enumerate() {
        let Some(level) = *level else {
            continue;
        };
        let end = (i + 1..units.len())
            .find(|&j| levels[j].is_some_and(|l| l <= level))
            .unwrap_or(units.len());
        out.push((units[i].start as u32 + 1, units[end - 1].end as u32));
    }
    out
}

/// A unit's nesting path, a split item's `[part N]` taken off its name.
fn path_of(unit: &Unit) -> Option<Vec<&str>> {
    let label = unit.label.as_deref()?;
    Some(
        label
            .split(" > ")
            .map(|name| match name.rfind(" [part ") {
                Some(at) if name.ends_with(']') => &name[..at],
                _ => name,
            })
            .collect(),
    )
}

/// Each run of units under one enclosing item, at every depth, and each item
/// split across units, as its first and last line, from 1. A unit no item
/// names — a brace, a blank run — neither joins nor breaks a run.
fn item_parts(units: &[Unit]) -> Vec<(u32, u32)> {
    let paths: Vec<Option<Vec<&str>>> = units.iter().map(path_of).collect();
    let depth = paths.iter().flatten().map(Vec::len).max().unwrap_or(0);
    let mut out = Vec::new();
    for d in 1..=depth {
        // The open run: its path to depth `d`, its first unit and its last.
        let mut open: Option<(&[&str], usize, usize)> = None;
        let mut close = |open: &mut Option<(&[&str], usize, usize)>| {
            if let Some((_, first, last)) = open.take() {
                if last > first {
                    out.push((units[first].start as u32 + 1, units[last].end as u32));
                }
            }
        };
        for (i, path) in paths.iter().enumerate() {
            let Some(path) = path else {
                continue;
            };
            if path.len() < d {
                close(&mut open);
                continue;
            }
            let key = &path[..d];
            match &mut open {
                Some((at, _, last)) if *at == key => *last = i,
                _ => {
                    close(&mut open);
                    open = Some((key, i, i));
                }
            }
        }
        close(&mut open);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(cuts: &[(u32, u32)]) -> Vec<LineSpan> {
        cuts.iter()
            .map(|&(first, last)| LineSpan { first, last })
            .collect()
    }

    fn run(first: u32, last: u32) -> SectionRun {
        SectionRun { first, last }
    }

    /// A Markdown text: `# Title` (lines 1-2), `## A` (3-4), `### A1`
    /// (5-6), `### A2` (7-8), `## B` (9-10).
    const MARKDOWN: &str = "# Title\nintro\n## A\na\n### A1\na1\n### A2\na2\n## B\nb\n";

    /// **A Markdown file's headings group their subtrees**: cut into five
    /// sections — 1-2, 3-4, 5-6, 7-8, 9-10 — the title holds all five, `## A`
    /// sections 1-3; `### A1` and `### A2` are a section each and `## B` one,
    /// so they are no run. No head.
    #[test]
    fn a_markdown_files_headings_group_their_subtrees() {
        let cut = spans(&[(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]);
        let g = section_groups("r/docs/a.md", MARKDOWN, &cut);
        assert_eq!(
            g,
            SectionGroups {
                head: false,
                runs: vec![run(0, 4), run(1, 3)],
            }
        );
    }

    /// **Cut coarser, the same subtrees fall in fewer sections**: 1-4 and
    /// 5-10 put the title across both and `## A` across both too — one run,
    /// kept once.
    #[test]
    fn subtrees_falling_in_the_same_sections_are_one_run() {
        let g = section_groups("r/docs/a.md", MARKDOWN, &spans(&[(1, 4), (5, 10)]));
        assert_eq!(g.runs, vec![run(0, 1)]);
    }

    /// **A heading is `#` to `######` and a space**, never `#!` or a tag.
    #[test]
    fn a_heading_is_hashes_and_a_space() {
        assert_eq!(heading_level("## A\n"), Some(2));
        assert_eq!(heading_level("#\n"), Some(1));
        assert_eq!(heading_level("#!/bin/sh\n"), None);
        assert_eq!(heading_level("#tag\n"), None);
        assert_eq!(heading_level("####### seven\n"), None);
        assert_eq!(heading_level("text\n"), None);
    }

    /// **A code file's `impl` block groups the sections it spans, and its
    /// first section is its head**: a struct (lines 1-3), then `impl Foo`
    /// with two methods (4-12), cut into 1-3, 4-8 and 9-13.
    #[test]
    fn a_code_files_impl_groups_its_sections() {
        let text = "pub struct Foo {\n    a: u32,\n}\n\
                    impl Foo {\n    pub fn one(&self) -> u32 {\n        let x = 1;\n        x\n    }\n\
                    \n    pub fn two(&self) -> u32 {\n        2\n    }\n}\n";
        let cut = spans(&[(1, 3), (4, 8), (9, 13)]);
        let g = section_groups("r/src/a.rs", text, &cut);
        assert_eq!(
            g,
            SectionGroups {
                head: true,
                runs: vec![run(1, 2)],
            }
        );
    }

    /// **Units group by every depth of their path, a split item's parts as
    /// one**: `mod m > fn a`, `mod m > impl X > fn b`, `mod m > impl X > fn
    /// c [part 1]`, `… [part 2]`, then `fn d`.
    #[test]
    fn units_group_at_every_depth() {
        let unit = |label: Option<&str>, start: usize, end: usize| Unit {
            anchor: String::new(),
            label: label.map(str::to_string),
            kind: doc_units::carve::types::ChunkKind::Function,
            start,
            end,
        };
        let units = [
            unit(Some("mod m > fn a"), 0, 10),
            unit(None, 10, 11),
            unit(Some("mod m > impl X > fn b"), 11, 20),
            unit(Some("mod m > impl X > fn c [part 1]"), 20, 30),
            unit(Some("mod m > impl X > fn c [part 2]"), 30, 40),
            unit(Some("fn d"), 40, 50),
        ];
        assert_eq!(item_parts(&units), vec![(1, 40), (12, 40), (21, 40)]);
    }

    /// **A file of one section, or neither prose nor code, has no groups.**
    #[test]
    fn one_section_or_config_has_no_groups() {
        assert_eq!(
            section_groups("r/docs/a.md", MARKDOWN, &spans(&[(1, 10)])),
            SectionGroups::default()
        );
        let toml = "[a]\nx = 1\n[b]\ny = 2\n";
        assert_eq!(
            section_groups("r/a.toml", toml, &spans(&[(1, 2), (3, 4)])),
            SectionGroups::default()
        );
    }
}
