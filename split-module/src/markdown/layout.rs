//! A document's `## ` sections: each from its heading to the next `## `
//! heading or the end, a heading inside a fenced code block not counted.

use std::ops::Range;

/// One section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    /// Its heading line, without the `## ` or the newline.
    pub title: String,
    /// The heading line, its newline included.
    pub heading: Range<usize>,
    /// From the heading through the last line before the next section.
    pub span: Range<usize>,
    /// The 1-based lines it spans.
    pub lines: (usize, usize),
}

/// Every `## ` section of `src`, in order.
pub fn layout(src: &str) -> Vec<Section> {
    let mut starts: Vec<(usize, usize, usize)> = Vec::new();
    let mut fenced = false;
    let mut at = 0usize;
    let mut n_lines = 0usize;
    for (n, line) in src.split_inclusive('\n').enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            fenced = !fenced;
        } else if !fenced && line.starts_with("## ") {
            starts.push((at, at + line.len(), n + 1));
        }
        at += line.len();
        n_lines = n + 1;
    }
    let mut out = Vec::new();
    for (k, &(start, heading_end, line)) in starts.iter().enumerate() {
        let (end, last) = match starts.get(k + 1) {
            Some(&(next, _, next_line)) => (next, next_line - 1),
            None => (src.len(), n_lines),
        };
        out.push(Section {
            title: src[start + 3..heading_end].trim_end().to_string(),
            heading: start..heading_end,
            span: start..end,
            lines: (line, last),
        });
    }
    out
}

/// The map a planner reads: one line a section, `id lines bytes title`.
pub fn render(sections: &[Section]) -> String {
    let mut out = String::from("# id\tlines\tbytes\ttitle\n");
    for (i, s) in sections.iter().enumerate() {
        out.push_str(&format!(
            "{}\t{}-{}\t{}\t{}\n",
            i + 1,
            s.lines.0,
            s.lines.1,
            s.span.len(),
            s.title
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOC: &str = "# Title\n\nIntro.\n\n## 1. One\n\nA.\n\n```text\n## not a section\n```\n\n## 2. Two\n\nB.\n";

    /// **Each `## ` heading opens a section that runs to the next**, and a
    /// heading inside a fence is text, not a section.
    #[test]
    fn sections_run_heading_to_heading() {
        let s = layout(DOC);
        assert_eq!(
            s.iter()
                .map(|s| (s.title.as_str(), s.lines))
                .collect::<Vec<_>>(),
            vec![("1. One", (5, 12)), ("2. Two", (13, 15))]
        );
        assert_eq!(
            &DOC[s[0].span.clone()],
            "## 1. One\n\nA.\n\n```text\n## not a section\n```\n\n"
        );
        assert_eq!(&DOC[s[1].heading.clone()], "## 2. Two\n");
        assert_eq!(
            render(&s),
            "# id\tlines\tbytes\ttitle\n1\t5-12\t45\t1. One\n2\t13-15\t14\t2. Two\n"
        );
    }
}
