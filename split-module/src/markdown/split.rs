//! Splitting a document by a plan: each plan file is one section moved to
//! `<stem>/<name>.md`, its heading and a link left where it stood.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::layout::Section;
use crate::plan::{Id, PlanFile, MOD};

/// A split, built: the document as it now reads, and each appendix's file
/// name and text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outputs {
    pub file: String,
    pub parts: Vec<(String, String)>,
}

/// The names an agent reads as a folder's working instructions, whatever their
/// case.
const INSTRUCTION_FILES: [&str; 3] = ["agents", "claude", "readme"];

/// Whether a link target is relative to the document's folder: not a URL,
/// not an anchor in the same document, not rooted.
fn is_relative(target: &str) -> bool {
    !(target.is_empty()
        || target.starts_with('#')
        || target.starts_with('/')
        || target.contains("://")
        || target.starts_with("mailto:"))
}

/// `text` with every relative inline link target, `](target)`, one folder
/// further up — what it names, read from `<stem>/`.
pub fn rebase(text: &str) -> String {
    rewrite(text, |target| format!("../{target}"))
}

/// `text` with the `../` that [`rebase`] put before each relative inline
/// link target taken off again.
fn unrebase(text: &str) -> String {
    rewrite(text, |target| {
        target.strip_prefix("../").unwrap_or(target).to_string()
    })
}

/// `text` with each relative inline link target replaced by `f(target)`.
fn rewrite(text: &str, f: impl Fn(&str) -> String) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find("](") {
        let (before, after) = rest.split_at(at + 2);
        out.push_str(before);
        let end = after.find([')', ' ', '\n']).unwrap_or(after.len());
        let target = &after[..end];
        if is_relative(target) {
            out.push_str(&f(target));
        } else {
            out.push_str(target);
        }
        rest = &after[end..];
    }
    out.push_str(rest);
    out
}

/// The link left under a moved section's heading.
fn stub(stem: &str, name: &str, doc: &str) -> String {
    format!("\n{doc} — [{stem}/{name}.md]({stem}/{name}.md).\n\n")
}

/// The line an appendix opens with, linking back to its document.
fn back_link(stem: &str, title: &str) -> String {
    format!("*An appendix of [{title}](../{stem}.md).*\n\n")
}

/// Which section each plan file moves, refused unless every file but `mod`
/// names exactly one section and no section is named twice.
fn placed(sections: &[Section], plan: &[PlanFile]) -> Result<BTreeMap<usize, usize>, String> {
    let mut by_section: BTreeMap<usize, usize> = BTreeMap::new();
    let mut named: Vec<usize> = Vec::new();
    let mut errors = Vec::new();
    for (f, file) in plan.iter().enumerate() {
        for id in &file.ids {
            match id {
                Id::Whole(n) if (1..=sections.len()).contains(n) => {
                    if named.contains(n) {
                        errors.push(format!("{n} is named twice"));
                    }
                    named.push(*n);
                    if file.name != MOD {
                        by_section.insert(n - 1, f);
                    }
                }
                Id::Whole(n) => errors.push(format!("{n} is not a section of the document")),
                Id::Member(..) => errors.push(format!("{id:?}: a document's ids are whole")),
            }
        }
        if file.name != MOD && file.ids.len() != 1 {
            errors.push(format!(
                "file `{}` must move exactly one section",
                file.name
            ));
        }
        // On a filesystem that ignores case, `agents.md` is `AGENTS.md`: an
        // appendix so named would be read as the folder's working instructions.
        if INSTRUCTION_FILES.contains(&file.name.as_str()) {
            errors.push(format!(
                "file `{}` would be read as an instructions file: name it otherwise",
                file.name
            ));
        }
    }
    if errors.is_empty() {
        Ok(by_section)
    } else {
        Err(errors.join("\n"))
    }
}

/// The document's title, its first `# ` heading, or its stem.
fn title_of(src: &str, stem: &str) -> String {
    src.lines()
        .find_map(|l| l.strip_prefix("# "))
        .map(|t| t.trim().to_string())
        .unwrap_or_else(|| stem.to_string())
}

/// Build the split of `src`, whose sections are `sections`, by `plan`, for a
/// document whose stem is `stem`; refused unless it gives `src` back.
pub fn split(
    src: &str,
    sections: &[Section],
    plan: &[PlanFile],
    stem: &str,
) -> Result<Outputs, String> {
    let moved = placed(sections, plan)?;
    let title = title_of(src, stem);
    let mut file = String::new();
    let mut parts = Vec::new();
    let mut back: Vec<(String, &str)> = Vec::new();
    let mut at = 0usize;
    for (i, s) in sections.iter().enumerate() {
        let Some(&f) = moved.get(&i) else {
            continue;
        };
        let name = &plan[f].name;
        let heading = &src[s.heading.clone()];
        let section = &src[s.span.clone()];
        let left = format!("{heading}{}", stub(stem, name, plan[f].doc.trim()));
        file.push_str(&src[at..s.span.start]);
        file.push_str(&left);
        let moved_text = rebase(section);
        if unrebase(&moved_text) != section {
            return Err(format!(
                "section {} ({}) does not come back from its rebased links: refused",
                i + 1,
                s.title
            ));
        }
        parts.push((
            format!("{name}.md"),
            format!("{}{moved_text}", back_link(stem, &title)),
        ));
        back.push((left, section));
        at = s.span.end;
    }
    file.push_str(&src[at..]);
    let mut put_back = file.clone();
    for (left, section) in &back {
        put_back = put_back.replacen(left.as_str(), section, 1);
    }
    if put_back != src {
        let at = put_back
            .bytes()
            .zip(src.bytes())
            .position(|(a, b)| a != b)
            .unwrap_or(put_back.len().min(src.len()));
        return Err(format!(
            "the sections put back in place do not give the document, from byte {at}: refused"
        ));
    }
    Ok(Outputs { file, parts })
}

/// Where a split of `original` writes: the appendices' folder, its kept copy,
/// and its stem.
pub fn targets(original: &Path) -> Result<(PathBuf, PathBuf, String), String> {
    let name = original
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("the file has no name")?;
    let stem = name
        .strip_suffix(".md")
        .ok_or("not a .md file")?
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
    use crate::markdown::layout::layout;
    use crate::plan::parse;

    const DOC: &str = "# The design\n\nIntro, see [two](#2-two).\n\n## 1. One\n\nSee [b](b.md), [c](../c.md#x), [w](https://x.org/a.md) and [here](#1-one).\n\n## 2. Two\n\nB.\n";

    /// **A moved section leaves its heading and a link**, its appendix holds
    /// it whole after a link back, and its relative links are rebased while
    /// URLs and anchors are left alone.
    #[test]
    fn a_section_moves_to_an_appendix() {
        let s = layout(DOC);
        let plan = parse("file one: the first part\n1\nfile mod: Stays.\n2\n").unwrap();
        let out = split(DOC, &s, &plan, "design").unwrap();
        assert_eq!(
            out.file,
            "# The design\n\nIntro, see [two](#2-two).\n\n## 1. One\n\nthe first part — \
             [design/one.md](design/one.md).\n\n## 2. Two\n\nB.\n"
        );
        assert_eq!(
            out.parts,
            vec![(
                "one.md".to_string(),
                "*An appendix of [The design](../design.md).*\n\n## 1. One\n\nSee [b](../b.md), \
                 [c](../../c.md#x), [w](https://x.org/a.md) and [here](#1-one).\n\n"
                    .to_string()
            )]
        );
    }

    /// **A file moves one section**, named once, and a section of the
    /// document.
    #[test]
    fn a_bad_plan_is_refused() {
        let s = layout(DOC);
        let split_of = |p: &str| split(DOC, &s, &parse(p).unwrap(), "design").unwrap_err();
        assert!(split_of("file a: A.\n1 2\n").contains("exactly one section"));
        assert!(split_of("file a: A.\n1\nfile b: B.\n1\n").contains("1 is named twice"));
        assert!(split_of("file a: A.\n7\n").contains("7 is not a section"));
        assert!(split_of("file agents: A.\n1\n").contains("an instructions file"));
    }

    #[test]
    fn rebasing_moves_only_relative_targets() {
        assert_eq!(
            rebase("[a](x/y.md) [b](#z) [c](/r) [d](http://h/p) [e](mailto:m@n)"),
            "[a](../x/y.md) [b](#z) [c](/r) [d](http://h/p) [e](mailto:m@n)"
        );
        assert_eq!(unrebase(&rebase("[a](../q.md)")), "[a](../q.md)");
    }
}
