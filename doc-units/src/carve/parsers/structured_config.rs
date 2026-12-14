//! YAML / JSON carver — splits at top-level keys. A pragmatic line-scanner;
//! no full parser is pulled in for unit boundaries. A YAML file within the
//! unit caps is never brought here: it is one unit (`carve::carve`).
//!
//! **A key past the unit caps splits between its entries** ([`entries`]), as
//! a long function splits between its statements: each part as many whole
//! entries as [`MAX_UNIT_LINES`] and [`MAX_UNIT_CHARS`] hold, so a value that
//! runs over several lines — a flow sequence, a nested mapping — is never
//! cut, and a comment above a key stays with it.

use crate::carve::types::{ChunkKind, Scope, MAX_UNIT_CHARS, MAX_UNIT_LINES};

/// Carve a structured-config file into top-level key sections, each labelled
/// with its key (`daemon`). The whole document when no top-level key is
/// found.
pub fn carve(source: &[u8]) -> Vec<Scope> {
    let text = match std::str::from_utf8(source) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut sections: Vec<(usize, String)> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        // A top-level key: at column 0, a bare name before its `:`.
        if line
            .chars()
            .next()
            .is_some_and(|c| !c.is_whitespace() && c != '#')
        {
            if let Some(colon) = line.find(':') {
                let key = line[..colon].trim();
                if !key.is_empty()
                    && key
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                {
                    sections.push((i, key.to_string()));
                }
            }
        }
    }

    let mut scopes = Vec::new();
    if sections.is_empty() {
        let parts = split(&lines, 1, lines.len());
        let numbered = parts.len() > 1;
        for (n, (s, e)) in parts.into_iter().enumerate() {
            scopes.push(Scope {
                path: vec![match numbered {
                    true => format!("document [part {}]", n + 1),
                    false => "document".to_string(),
                }],
                kind: ChunkKind::HeaderSection,
                start_line: s,
                end_line: e,
            });
        }
        return scopes;
    }

    if sections[0].0 > 0 {
        scopes.push(Scope {
            path: vec!["preamble".to_string()],
            kind: ChunkKind::HeaderSection,
            start_line: 1,
            end_line: sections[0].0 as u32,
        });
    }

    for (i, (start, name)) in sections.iter().enumerate() {
        let end = if i + 1 < sections.len() {
            sections[i + 1].0
        } else {
            lines.len()
        };
        let parts = split(&lines, *start + 1, end);
        let numbered = parts.len() > 1;
        for (n, (s, e)) in parts.into_iter().enumerate() {
            let label = if numbered {
                format!("{name} [part {}]", n + 1)
            } else {
                name.clone()
            };
            scopes.push(Scope {
                path: vec![label],
                kind: ChunkKind::HeaderSection,
                start_line: s,
                end_line: e,
            });
        }
    }

    scopes
}

/// `lines[start..=end]` (1-indexed), a key's section, as the parts it is
/// carved into: itself when it is within the caps, otherwise runs of whole
/// entries ([`entries`]), each as many as the caps hold. An entry alone past
/// the caps is a part of its own, which the carve's cap then cuts at lines.
fn split(lines: &[&str], start: usize, end: usize) -> Vec<(u32, u32)> {
    let chars = |l: usize| lines[l - 1].chars().count() as u32 + 1;
    let fits = |s: usize, e: usize| {
        (e + 1 - s) as u32 <= MAX_UNIT_LINES && (s..=e).map(chars).sum::<u32>() <= MAX_UNIT_CHARS
    };
    if start > end || fits(start, end) {
        return vec![(start as u32, end as u32)];
    }
    let mut out = Vec::new();
    let mut part = (start, start);
    let mut first = true;
    for (s, e) in entries(lines, start, end) {
        if first {
            part = (start, e);
            first = false;
        } else if fits(part.0, e) {
            part.1 = e;
        } else {
            out.push((part.0 as u32, part.1 as u32));
            part = (s, e);
        }
    }
    out.push((part.0 as u32, part.1 as u32));
    out
}

/// The entries of `lines[start..=end]`, in order, as `(first, last)` lines:
/// each a key and its value however many lines it runs over, led by the
/// comments directly above it. An entry begins at a line outside any open
/// bracket at the body's own indent — the indent of a key's children below
/// its header line; blank lines end the comments above it.
fn entries(lines: &[&str], start: usize, end: usize) -> Vec<(usize, usize)> {
    let indent = |line: &str| line.len() - line.trim_start().len();
    // The header line (`key:`) opens the first entry; the body's indent is
    // its shallowest line below it.
    let base = (start + 1..=end)
        .map(|l| lines[l - 1])
        .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
        .map(indent)
        .min()
        .unwrap_or(0);
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut depth: i32 = 0;
    let mut lead: Option<usize> = None;
    for l in start..=end {
        let line = lines[l - 1];
        let t = line.trim();
        let opens = depth == 0 && !t.is_empty() && (l == start || indent(line) <= base);
        if opens && t.starts_with('#') {
            lead.get_or_insert(l);
        } else if opens {
            out.push((lead.take().unwrap_or(l), l));
        } else if t.is_empty() && depth == 0 {
            lead = None;
        }
        depth += bracket_depth(line);
        if let Some(last) = out.last_mut() {
            if !t.is_empty() && lead.is_none() {
                last.1 = l;
            }
        }
    }
    out
}

/// How far `line` opens brackets — `[` and `{` less `]` and `}` — outside
/// strings and comments.
fn bracket_depth(line: &str) -> i32 {
    let mut d = 0;
    let mut quote: Option<char> = None;
    for c in line.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None => match c {
                '"' | '\'' => quote = Some(c),
                '#' => break,
                '[' | '{' => d += 1,
                ']' | '}' => d -= 1,
                _ => {}
            },
        }
    }
    d
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use crate::carve::test_util::{find_scope, verify_carve, verify_coverage_only};
    use crate::carve::types::Scope;
    use crate::Language;

    fn verify_yaml(src: &str, expectations: &[(&str, &str)]) -> Vec<Scope> {
        verify_carve(src, Language::Yaml, false, expectations)
    }

    fn verify_cov_yaml(src: &str) -> Vec<Scope> {
        verify_coverage_only(src, Language::Yaml, false)
    }

    #[test]
    fn splits_yaml_at_top_level_keys() {
        verify_yaml(
            "name: foo\n\ndeps:\n  bar: 1\n",
            &[("name", "name:"), ("deps", "deps:")],
        );
    }

    #[test]
    fn a_keys_lines_run_to_the_next_key() {
        let src = "package:\n  name: x\n  version: 1\n\ndeps:\n  x: 1\n";
        let scopes = verify_yaml(src, &[("package", "package:"), ("deps", "deps:")]);
        let package = find_scope(&scopes, "package").unwrap();
        assert_eq!(package.start_line, 1);
        assert_eq!(package.end_line, 4);
    }

    #[test]
    fn preamble_before_first_key() {
        let src = "# header comment\n# more\n\nsection:\n  x: 1\n";
        let scopes = verify_yaml(src, &[("preamble", "# header"), ("section", "section:")]);
        let preamble = find_scope(&scopes, "preamble").unwrap();
        assert_eq!(preamble.start_line, 1);
        assert_eq!(preamble.end_line, 3);
    }

    #[test]
    fn unstructured_input_emits_single_document_scope() {
        let scopes = verify_cov_yaml("just plain text\n");
        assert_eq!(scopes.len(), 1);
        assert_eq!(scopes[0].path[0], "document");
    }

    #[test]
    fn preserves_crlf_endings() {
        verify_yaml("a: 1\r\nb: 2\r\n", &[("a", "a:"), ("b", "b:")]);
    }

    /// **A long key splits between its entries**: 75 one-line children, a
    /// commented child whose flow sequence runs over the 80-line mark, then
    /// more children. No part starts or ends inside the sequence, the comment
    /// leads its child's part, and every part is within the caps.
    #[test]
    fn a_long_key_splits_between_its_entries() {
        let mut src = String::from("dependencies:\n");
        for i in 0..75 {
            src.push_str(&format!("  dep{i}: \"1.0\"\n"));
        }
        src.push_str("  # Used by client\n  bevy: [\n");
        for f in 0..12 {
            src.push_str(&format!("    \"feature{f}\",\n"));
        }
        src.push_str("  ]\n");
        for i in 0..10 {
            src.push_str(&format!("  tail{i}: \"2\"\n"));
        }
        let scopes = verify_cov_yaml(&src);
        let lines: Vec<&str> = src.lines().collect();
        let spans: Vec<(u32, u32)> = scopes.iter().map(|s| (s.start_line, s.end_line)).collect();
        // The key and dep0..dep74 are lines 1-76; the comment is 77, `bevy`
        // 78, its features 79-90, its close 91; the tail 92-101.
        assert_eq!(spans, vec![(1, 76), (77, 101)]);
        assert_eq!(lines[76], "  # Used by client");
        assert_eq!(scopes[0].path[0], "dependencies [part 1]");
        assert_eq!(scopes[1].path[0], "dependencies [part 2]");
    }

    /// **A long key splits between its children**: 70 one-line children and
    /// a 15-line nested one past the 80-line mark — no part ends inside it.
    #[test]
    fn a_long_key_splits_between_its_children() {
        let mut src = String::from("deps:\n");
        for i in 0..70 {
            src.push_str(&format!("  dep{i}: 1\n"));
        }
        src.push_str("  # nested\n  nested:\n");
        for i in 0..15 {
            src.push_str(&format!("    k{i}: v\n"));
        }
        for i in 0..5 {
            src.push_str(&format!("  tail{i}: 2\n"));
        }
        let scopes = verify_cov_yaml(&src);
        let spans: Vec<(u32, u32)> = scopes.iter().map(|s| (s.start_line, s.end_line)).collect();
        // Key and dep0..dep69 are lines 1-71; the comment 72, `nested` 73,
        // its children 74-88; the tail 89-93.
        assert_eq!(spans, vec![(1, 71), (72, 93)]);
        assert_eq!(scopes[1].path[0], "deps [part 2]");
    }

    /// **A key within the caps is one unit**, its name unnumbered.
    #[test]
    fn a_short_key_is_one_unit() {
        let src = "a:\n  x: [\n    1,\n    2,\n  ]\n  y: 3\n";
        let scopes = super::carve(src.as_bytes());
        assert_eq!(scopes.len(), 1);
        assert_eq!(scopes[0].path[0], "a");
        assert_eq!((scopes[0].start_line, scopes[0].end_line), (1, 6));
    }
}
