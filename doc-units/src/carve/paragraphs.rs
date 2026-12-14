//! The line-structured carves: paragraphs of prose and YAML, and Markdown's
//! sections.

use super::types::{ChunkKind, Scope, MAX_UNIT_CHARS, MAX_UNIT_LINES};
use super::{blank, trimmed};

/// The paragraphs of `lines[start..=end]` (1-indexed): each run of non-blank
/// lines between blank lines.
pub fn runs(lines: &[&str], start: u32, end: u32) -> Vec<Scope> {
    let mut out = Vec::new();
    let mut l = start;
    while l <= end {
        if blank(lines[l as usize - 1]) {
            l += 1;
            continue;
        }
        let s = l;
        while l < end && !blank(lines[l as usize]) {
            l += 1;
        }
        out.push(paragraph(s, l));
        l += 1;
    }
    out
}

/// Markdown's units: sections, as an author divides a document.
///
/// - **A heading and everything under it**, up to the next heading of any
///   level, is one unit; the text before the first heading is one unit.
/// - **YAML front matter** — a first line of `---` through the next `---` —
///   is one unit.
/// - **A section past [`MAX_UNIT_LINES`] or [`MAX_UNIT_CHARS`]** is split
///   between its paragraphs ([`blocks`]), each part as many whole paragraphs
///   as the caps hold; only a paragraph over the caps alone is cut at lines,
///   by the carve's own cap.
pub fn markdown(lines: &[&str]) -> Vec<Scope> {
    let chars = |l: u32| lines[l as usize - 1].chars().count() as u32 + 1;
    let fits = |start: u32, end: u32| {
        end + 1 - start <= MAX_UNIT_LINES && (start..=end).map(chars).sum::<u32>() <= MAX_UNIT_CHARS
    };
    let (front, blocks) = blocks(lines);
    let mut out: Vec<Scope> = front.into_iter().collect();
    // The unit being grown, and whether it is a heading's section, which a
    // later block outside any heading would otherwise join.
    let mut current: Option<Scope> = None;
    for block in blocks {
        let starts_section = heading(lines[block.start_line as usize - 1]);
        match current.as_mut() {
            Some(unit) if !starts_section && fits(unit.start_line, block.end_line) => {
                unit.end_line = block.end_line;
            }
            _ => {
                out.extend(current.take());
                current = Some(block);
            }
        }
    }
    out.extend(current);
    out
}

/// The front matter, when the document opens with it, and the blocks the
/// rest is made of, in order: each paragraph — a run of non-blank lines
/// between blank lines — with
///
/// - **a fenced code block** (```` ``` ```` or `~~~`) one block, blank lines
///   and all, so a blank line inside a fence never splits it and a `#` line
///   inside it is no heading;
/// - **a heading** a block of its own even when text follows it without a
///   blank line.
fn blocks(lines: &[&str]) -> (Option<Scope>, Vec<Scope>) {
    let n = lines.len() as u32;
    let line = |l: u32| lines[l as usize - 1];
    let mut front = None;
    let mut out = Vec::new();
    let mut l = 1;

    if n > 0 && line(1).trim() == "---" {
        if let Some(close) = (2..=n).find(|&k| line(k).trim() == "---") {
            front = Some(paragraph(1, close));
            l = close + 1;
        }
    }

    while l <= n {
        if blank(line(l)) {
            l += 1;
            continue;
        }
        if heading(line(l)) {
            out.push(paragraph(l, l));
            l += 1;
            continue;
        }
        let s = l;
        let mut e = l;
        while e <= n {
            let text = line(e);
            if let Some(marker) = fence(text) {
                // The fence and everything to its close is part of this run.
                let close = (e + 1..=n)
                    .find(|&k| line(k).trim_start().starts_with(marker))
                    .unwrap_or(n);
                e = close + 1;
                continue;
            }
            if blank(text) || (e > s && heading(text)) {
                break;
            }
            e += 1;
        }
        if let Some((a, b)) = trimmed(lines, s, e - 1) {
            out.push(paragraph(a, b));
        }
        l = e;
    }
    (front, out)
}

fn paragraph(start: u32, end: u32) -> Scope {
    Scope {
        path: Vec::new(),
        kind: ChunkKind::Paragraph,
        start_line: start,
        end_line: end,
    }
}

/// An ATX heading: one to six `#` and then a space or the end of the line.
fn heading(line: &str) -> bool {
    let t = line.trim_start();
    let hashes = t.chars().take_while(|&c| c == '#').count();
    (1..=6).contains(&hashes) && t[hashes..].chars().next().is_none_or(|c| c == ' ')
}

/// The fence marker a line opens a code block with, if it does.
fn fence(line: &str) -> Option<&'static str> {
    let t = line.trim_start();
    if t.starts_with("```") {
        Some("```")
    } else if t.starts_with("~~~") {
        Some("~~~")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::super::split_lines;
    use super::*;

    fn spans(units: &[Scope]) -> Vec<(u32, u32)> {
        units.iter().map(|u| (u.start_line, u.end_line)).collect()
    }

    #[test]
    fn prose_is_carved_into_paragraphs() {
        let src = "One.\nStill one.\n\nTwo.\n\n\nThree.";
        let lines = split_lines(src);
        assert_eq!(
            spans(&runs(&lines, 1, lines.len() as u32)),
            vec![(1, 2), (4, 4), (7, 7)]
        );
    }

    /// **A heading and everything under it is one unit**, to the next heading
    /// of any level; text before the first heading is one unit.
    #[test]
    fn a_heading_and_its_text_are_one_unit() {
        let src = "Intro.\n\nMore intro.\n\n# The Body\nYou woke.\nThe tank hummed.\n\n---\n\n\
                   ## Later\n\nNothing.\n\n- a\n- b\n";
        assert_eq!(
            spans(&markdown(&split_lines(src))),
            vec![(1, 3), (5, 9), (11, 16)]
        );
    }

    /// **A fence is whole and a `#` inside it is no heading.**
    #[test]
    fn a_fence_is_whole_and_holds_no_heading() {
        let src = "# Run\n\n```bash\n# build it\ncargo build\n\n# then test\n```\n\nAfter.\n";
        assert_eq!(spans(&markdown(&split_lines(src))), vec![(1, 10)]);
    }

    #[test]
    fn front_matter_is_one_unit() {
        let src = "---\ntitle: x\n\ntags: [a]\n---\n\nBody.\n\n# One\n\nText.\n";
        assert_eq!(
            spans(&markdown(&split_lines(src))),
            vec![(1, 5), (7, 7), (9, 11)]
        );
    }

    /// **A section past the caps splits between its paragraphs**, each part
    /// as many whole paragraphs as fit: 30 three-line paragraphs under one
    /// heading, 121 lines with their gaps, part where the last paragraph
    /// within 80 lines ends (line 77), never inside a paragraph.
    #[test]
    fn a_long_section_splits_between_paragraphs() {
        let mut src = String::from("# Long\n\n");
        for i in 0..30 {
            src.push_str(&format!("p{i} one\np{i} two\np{i} three\n\n"));
        }
        let lines = split_lines(&src);
        let units = markdown(&lines);
        assert_eq!(units.first().unwrap().start_line, 1);
        for u in &units {
            assert!(u.end_line + 1 - u.start_line <= MAX_UNIT_LINES, "{u:?}");
            assert!(
                lines[u.start_line as usize - 1].starts_with('#')
                    || lines[u.start_line as usize - 1].ends_with(" one")
            );
            assert!(lines[u.end_line as usize - 1].ends_with(" three"), "{u:?}");
        }
        assert_eq!(spans(&units), vec![(1, 77), (79, 121)]);
    }

    #[test]
    fn hashes_without_a_space_are_not_a_heading() {
        assert!(heading("# x"));
        assert!(heading("###"));
        assert!(!heading("#hashtag"));
        assert!(!heading("####### seven"));
    }
}
