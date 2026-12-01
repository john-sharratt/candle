//! A page's movable elements: each inline `<script>`, module `<script>` and
//! `<style>` whose opening and closing tags stand on lines of their own. One
//! written on a single line, one with a `src`, and one of any other type (a
//! JSON-LD block) is not listed, and stays where it is.

use std::ops::Range;

/// What an element is, which says how the page loads it once moved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Script,
    Module,
    Style,
}

impl Kind {
    /// The opening tag a line holds alone, as this kind reads it.
    fn of_line(trimmed: &str) -> Option<Kind> {
        match trimmed {
            "<script>" => Some(Kind::Script),
            "<script type=\"module\">" => Some(Kind::Module),
            "<style>" => Some(Kind::Style),
            _ => None,
        }
    }

    fn closing(self) -> &'static str {
        match self {
            Kind::Script | Kind::Module => "</script>",
            Kind::Style => "</style>",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Kind::Script => "script",
            Kind::Module => "module",
            Kind::Style => "style",
        }
    }
}

/// One movable element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Element {
    pub kind: Kind,
    /// From the opening tag's line through the closing tag's line, its
    /// newline included.
    pub span: Range<usize>,
    /// The lines between the two tags.
    pub body: Range<usize>,
    /// The opening tag's indentation, which its replacement keeps.
    pub indent: String,
    /// The 1-based lines of the opening and closing tags.
    pub lines: (usize, usize),
}

/// Every movable element of `src`, in order.
pub fn layout(src: &str) -> Result<Vec<Element>, String> {
    let mut out = Vec::new();
    let mut open: Option<(Kind, usize, usize, String, usize)> = None;
    let mut at = 0usize;
    for (n, line) in src.split_inclusive('\n').enumerate() {
        let trimmed = line.trim();
        match &open {
            None => {
                if let Some(kind) = Kind::of_line(trimmed) {
                    let indent = line[..line.len() - line.trim_start().len()].to_string();
                    open = Some((kind, at, at + line.len(), indent, n + 1));
                }
            }
            Some((kind, start, body_start, indent, first)) => {
                if trimmed == kind.closing() {
                    out.push(Element {
                        kind: *kind,
                        span: *start..at + line.len(),
                        body: *body_start..at,
                        indent: indent.clone(),
                        lines: (*first, n + 1),
                    });
                    open = None;
                }
            }
        }
        at += line.len();
    }
    if let Some((kind, _, _, _, first)) = open {
        return Err(format!(
            "line {first}: a {} opened and never closed on a line of its own",
            kind.label()
        ));
    }
    Ok(out)
}

/// The map a planner reads: one line an element, `id lines bytes kind first`.
pub fn render(src: &str, elements: &[Element]) -> String {
    let mut out = String::from("# id\tlines\tbytes\tkind\tfirst line\n");
    for (i, e) in elements.iter().enumerate() {
        let first = src[e.body.clone()]
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("");
        let first: String = first.chars().take(80).collect();
        out.push_str(&format!(
            "{}\t{}-{}\t{}\t{}\t{first}\n",
            i + 1,
            e.lines.0,
            e.lines.1,
            e.body.len(),
            e.kind.label()
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: &str = "<head>\n<style>\nb { x: 1 }\n</style>\n\
        <script type=\"application/ld+json\">\n{}\n</script>\n\
        <script>(function(){})();</script>\n</head>\n<body>\n\
        <script src=\"a.js\"></script>\n  <script>\n  let a = 1;\n  </script>\n\
        <script type=\"module\">\nimport { b } from './b.js';\n</script>\n</body>\n";

    /// **Only whole-line elements are listed**: the style, the indented
    /// classic script and the module; the JSON-LD block, the one-line script
    /// and the `src` script stay where they are.
    #[test]
    fn whole_line_elements_are_listed() {
        let e = layout(PAGE).unwrap();
        assert_eq!(
            e.iter().map(|e| (e.kind, e.lines)).collect::<Vec<_>>(),
            vec![
                (Kind::Style, (2, 4)),
                (Kind::Script, (12, 14)),
                (Kind::Module, (15, 17)),
            ]
        );
        assert_eq!(&PAGE[e[0].body.clone()], "b { x: 1 }\n");
        assert_eq!(
            &PAGE[e[1].span.clone()],
            "  <script>\n  let a = 1;\n  </script>\n"
        );
        assert_eq!(e[1].indent, "  ");
        assert_eq!(
            render(PAGE, &e),
            "# id\tlines\tbytes\tkind\tfirst line\n\
             1\t2-4\t11\tstyle\tb { x: 1 }\n\
             2\t12-14\t13\tscript\tlet a = 1;\n\
             3\t15-17\t28\tmodule\timport { b } from './b.js';\n"
        );
    }

    /// **An element never closed is refused**, naming where it opened.
    #[test]
    fn an_unclosed_element_is_refused() {
        assert_eq!(
            layout("<p>\n<script>\nlet a;\n").unwrap_err(),
            "line 2: a script opened and never closed on a line of its own"
        );
    }
}
