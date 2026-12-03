//! Splitting a page by a plan: each plan file is one element moved to
//! `<stem>/<name>.js` or `.css`, loaded by a tag where it stood.
//!
//! A classic script becomes a deferred `<script src>`: deferred scripts and
//! module scripts run after parsing in document order, so a page whose code
//! is moved keeps the order it runs in, behind the modules before it. Elements
//! the plan does not name stay in the page; `file mod` names some explicitly.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::layout::{Element, Kind};
use crate::plan::{Id, PlanFile, MOD};

/// A split, built: the page as it now reads, and each part's file name and
/// text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outputs {
    pub file: String,
    pub parts: Vec<(String, String)>,
}

/// The file a part is written to, by its element's kind.
fn part_file(kind: Kind, name: &str) -> String {
    match kind {
        Kind::Script | Kind::Module => format!("{name}.js"),
        Kind::Style => format!("{name}.css"),
    }
}

/// The tag that loads a part where its element stood.
fn tag_line(e: &Element, stem: &str, name: &str) -> String {
    let path = format!("{stem}/{}", part_file(e.kind, name));
    let tag = match e.kind {
        Kind::Script => format!("<script defer src=\"{path}\"></script>"),
        Kind::Module => format!("<script type=\"module\" src=\"{path}\"></script>"),
        Kind::Style => format!("<link rel=\"stylesheet\" href=\"{path}\">"),
    };
    format!("{}{tag}\n", e.indent)
}

/// The comment a part opens with, from its plan file: its one-line purpose
/// as a sentence, then the rest, a line each.
fn part_doc(kind: Kind, f: &PlanFile) -> String {
    let mut first = f.doc.trim().to_string();
    if let Some(c) = first.chars().next() {
        first.replace_range(..c.len_utf8(), &c.to_uppercase().to_string());
    }
    let mut lines = vec![first];
    if !f.more.is_empty() {
        lines.push(String::new());
        lines.extend(f.more.iter().cloned());
    }
    match kind {
        Kind::Script | Kind::Module => {
            let mut out = String::new();
            for l in lines {
                if l.is_empty() {
                    out.push_str("//\n");
                } else {
                    out.push_str(&format!("// {l}\n"));
                }
            }
            out.push('\n');
            out
        }
        Kind::Style => {
            let mut out = String::from("/*\n");
            for l in lines {
                if l.is_empty() {
                    out.push_str(" *\n");
                } else {
                    out.push_str(&format!(" * {l}\n"));
                }
            }
            out.push_str(" */\n\n");
            out
        }
    }
}

/// Which element each plan file moves, refused unless every file but `mod`
/// names exactly one element and no element is named twice.
fn placed(elements: &[Element], plan: &[PlanFile]) -> Result<BTreeMap<usize, usize>, String> {
    let mut by_element: BTreeMap<usize, usize> = BTreeMap::new();
    let mut named: Vec<usize> = Vec::new();
    let mut errors = Vec::new();
    for (f, file) in plan.iter().enumerate() {
        for id in &file.ids {
            match id {
                Id::Whole(n) if (1..=elements.len()).contains(n) => {
                    if named.contains(n) {
                        errors.push(format!("{n} is named twice"));
                    }
                    named.push(*n);
                    if file.name != MOD {
                        by_element.insert(n - 1, f);
                    }
                }
                Id::Whole(n) => errors.push(format!("{n} is not an element of the page")),
                Id::Member(..) => errors.push(format!("{id:?}: a page's ids are whole")),
            }
        }
        if file.name != MOD && file.ids.len() != 1 {
            errors.push(format!(
                "file `{}` must move exactly one element",
                file.name
            ));
        }
    }
    if errors.is_empty() {
        Ok(by_element)
    } else {
        Err(errors.join("\n"))
    }
}

/// Build the split of `src`, whose elements are `elements`, by `plan`, for a
/// page whose stem is `stem`; refused unless it gives `src` back.
pub fn split(
    src: &str,
    elements: &[Element],
    plan: &[PlanFile],
    stem: &str,
) -> Result<Outputs, String> {
    let moved = placed(elements, plan)?;
    let mut file = String::new();
    let mut parts = Vec::new();
    let mut back_tags: Vec<(String, &str)> = Vec::new();
    let mut at = 0usize;
    for (i, e) in elements.iter().enumerate() {
        let Some(&f) = moved.get(&i) else {
            continue;
        };
        let name = &plan[f].name;
        file.push_str(&src[at..e.span.start]);
        let tag = tag_line(e, stem, name);
        file.push_str(&tag);
        let body = &src[e.body.clone()];
        parts.push((
            part_file(e.kind, name),
            format!("{}{body}", part_doc(e.kind, &plan[f])),
        ));
        back_tags.push((tag, &src[e.span.clone()]));
        at = e.span.end;
    }
    file.push_str(&src[at..]);
    // Put back, the elements must give the page.
    let mut back = file.clone();
    for (tag, element) in &back_tags {
        back = back.replacen(tag.as_str(), element, 1);
    }
    if back != src {
        let at = back
            .bytes()
            .zip(src.bytes())
            .position(|(a, b)| a != b)
            .unwrap_or(back.len().min(src.len()));
        return Err(format!(
            "the elements put back in place do not give the page, from byte {at}: refused"
        ));
    }
    Ok(Outputs { file, parts })
}

/// Where a split of `original` writes: the parts' folder, its kept copy, and
/// its stem.
pub fn targets(original: &Path) -> Result<(PathBuf, PathBuf, String), String> {
    let name = original
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("the file has no name")?;
    let stem = name
        .strip_suffix(".html")
        .ok_or("not a .html file")?
        .to_string();
    Ok((
        original.with_file_name(&stem),
        original.with_file_name(format!("{name}.presplit")),
        stem,
    ))
}

/// Write `out` for `original`; returns each file written and its size. Every
/// file is written whole under a temporary name first, and the original is
/// kept as `<name>.presplit`, never truncated.
pub fn write(original: &Path, out: &Outputs) -> Result<Vec<(PathBuf, usize)>, String> {
    let (dir, presplit, _) = targets(original)?;
    if presplit.exists() {
        return Err(format!(
            "{} exists: finish or undo the last split first",
            presplit.display()
        ));
    }
    let mut files: Vec<(PathBuf, &str)> = vec![(original.to_path_buf(), out.file.as_str())];
    for (name, text) in &out.parts {
        let p = dir.join(name);
        if p.exists() {
            return Err(format!("{} exists already", p.display()));
        }
        files.push((p, text.as_str()));
    }
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let tmp = |p: &Path| p.with_extension("split-tmp");
    for (p, text) in &files {
        fs::write(tmp(p), text).map_err(|e| format!("{}: {e}", tmp(p).display()))?;
    }
    fs::rename(original, &presplit).map_err(|e| format!("keeping the original: {e}"))?;
    let mut written = Vec::new();
    for (p, text) in &files {
        fs::rename(tmp(p), p).map_err(|e| format!("{}: {e}", p.display()))?;
        written.push((p.clone(), text.len()));
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::html::layout::layout;
    use crate::plan::parse;

    const PAGE: &str = "<head>\n<style>\nb { x: 1 }\n</style>\n</head>\n<body>\n\
        <script>\nlet a = 1;\n</script>\n  <script>\n  let b = a;\n  </script>\n\
        <script type=\"module\">\nimport { c } from './c.js';\n</script>\n</body>\n";

    /// **Each moved element is loaded where it stood**, by a tag for its
    /// kind and at its indentation; an element the plan keeps stays; the
    /// parts open with their purpose.
    #[test]
    fn elements_are_loaded_where_they_stood() {
        let e = layout(PAGE).unwrap();
        let plan = parse(
            "file look: the page's look.\n1\nfile second: the second part.\n//! It reads `a`.\n3\n\
             file boot: the imports.\n4\nfile mod: Stays.\n2\n",
        )
        .unwrap();
        let out = split(PAGE, &e, &plan, "page").unwrap();
        assert_eq!(
            out.file,
            "<head>\n<link rel=\"stylesheet\" href=\"page/look.css\">\n</head>\n<body>\n\
             <script>\nlet a = 1;\n</script>\n  <script defer src=\"page/second.js\"></script>\n\
             <script type=\"module\" src=\"page/boot.js\"></script>\n</body>\n"
        );
        assert_eq!(
            out.parts,
            vec![
                (
                    "look.css".to_string(),
                    "/*\n * The page's look.\n */\n\nb { x: 1 }\n".to_string()
                ),
                (
                    "second.js".to_string(),
                    "// The second part.\n//\n// It reads `a`.\n\n  let b = a;\n".to_string()
                ),
                (
                    "boot.js".to_string(),
                    "// The imports.\n\nimport { c } from './c.js';\n".to_string()
                ),
            ]
        );
    }

    /// **A file moves one element**, an id is named once and names an
    /// element of the page.
    #[test]
    fn a_bad_plan_is_refused() {
        let e = layout(PAGE).unwrap();
        let split_of = |p: &str| split(PAGE, &e, &parse(p).unwrap(), "page").unwrap_err();
        assert!(split_of("file a: A.\n1 2\n").contains("exactly one element"));
        assert!(split_of("file a: A.\n1\nfile b: B.\n1\n").contains("1 is named twice"));
        assert!(split_of("file a: A.\n9\n").contains("9 is not an element"));
        assert!(split_of("file a: A.\n1.2\n").contains("a page's ids are whole"));
    }

    #[test]
    fn a_page_splits_into_a_folder_named_for_its_stem() {
        let (dir, presplit, stem) = targets(Path::new("web/index.html")).unwrap();
        assert_eq!(dir, Path::new("web/index"));
        assert_eq!(presplit, Path::new("web/index.html.presplit"));
        assert_eq!(stem, "index");
        assert!(targets(Path::new("web/a.js")).is_err());
    }
}
