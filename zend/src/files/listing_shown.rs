//! Which lines a folder's listing shows (`docs/provenance_system_collection.md`
//! §12 D14). A folder of more than [`CROWDED_ABOVE`] children shows each
//! extension holding more than [`EXTENSION_FILES`] of its files as one line —
//! `imports/claude-ai/*.md 1313 files` — where the first of those files
//! stands, in place of them all. Every other child is a line of its own.
//!
//! A listing is what each file of its folder is sealed behind (`files::lead`),
//! and a member the knowledge base places, so its length is paid by every file
//! it leads and every prompt it is placed in. Listed one a line, the 1,313
//! imports of `journals/imports/claude-ai/` were a ~45,000-token lead, and the
//! recurrent state behind it was prefilled again for each of the 1,313 files
//! it led (BlackWorld, 2026-11-30: 15 s a file). The files a summary line
//! stands for are each still a member provenance places on its own, and
//! `file_list` names them.

use std::collections::{HashMap, HashSet};

/// A folder holding more children than this shows its crowded extensions as
/// one line each.
pub const CROWDED_ABOVE: usize = 100;

/// In a folder of more than [`CROWDED_ABOVE`] children, an extension with more
/// files than this is shown as one line.
pub const EXTENSION_FILES: usize = 20;

/// One line of a folder's listing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shown<'a> {
    /// A child on a line of its own: its repository-relative path, its size
    /// when it is a file, and whether it is a folder.
    Entry {
        path: &'a str,
        bytes: Option<usize>,
        is_dir: bool,
    },
    /// The `count` files of `extension` directly inside `folder` (the folder's
    /// repository-relative path ending in `/`, empty for the repository's
    /// root), as one line.
    Files {
        folder: &'a str,
        extension: &'a str,
        count: usize,
    },
}

impl Shown<'_> {
    /// The line the listing shows: a folder with its `/`, a file followed by
    /// a space and its size, a run of files as `folder*.ext N files`.
    pub fn text(&self) -> String {
        match *self {
            Shown::Entry {
                path,
                bytes: Some(bytes),
                is_dir: false,
            } => format!("{path} {bytes}"),
            _ => self.name(),
        }
    }

    /// The line without a file's size — what a folder's key is taken over,
    /// since a size moves with every edit of a file the folder only names.
    pub fn name(&self) -> String {
        match *self {
            Shown::Entry {
                path, is_dir: true, ..
            } => format!("{path}/"),
            Shown::Entry { path, .. } => path.to_string(),
            Shown::Files {
                folder,
                extension,
                count,
            } => format!("{folder}*.{extension} {count} files"),
        }
    }
}

/// The lines of the listing of a folder whose children are `children` —
/// `(path, bytes, is_dir)`, repository-relative, in the order `Tree::children`
/// gives them — in that order.
pub fn shown(children: &[(String, Option<usize>, bool)]) -> Vec<Shown<'_>> {
    let crowded: HashMap<&str, usize> = if children.len() > CROWDED_ABOVE {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for (path, _, is_dir) in children {
            if let Some(extension) = file_extension(path, *is_dir) {
                *counts.entry(extension).or_default() += 1;
            }
        }
        counts.retain(|_, count| *count > EXTENSION_FILES);
        counts
    } else {
        HashMap::new()
    };
    let mut summarised: HashSet<&str> = HashSet::new();
    let mut out = Vec::with_capacity(children.len());
    for (path, bytes, is_dir) in children {
        let run = file_extension(path, *is_dir)
            .and_then(|extension| crowded.get(extension).map(|&count| (extension, count)));
        match run {
            Some((extension, count)) => {
                if summarised.insert(extension) {
                    out.push(Shown::Files {
                        folder: folder_of(path),
                        extension,
                        count,
                    });
                }
            }
            None => out.push(Shown::Entry {
                path,
                bytes: *bytes,
                is_dir: *is_dir,
            }),
        }
    }
    out
}

/// The extension of the file at `path`: what follows the last `.` of its
/// name. `None` for a folder, a name with no `.`, a dotfile's leading `.`
/// (`.gitignore`), and a name ending in `.`.
fn file_extension(path: &str, is_dir: bool) -> Option<&str> {
    if is_dir {
        return None;
    }
    let name = path.rsplit('/').next().unwrap_or(path);
    match name.rfind('.') {
        Some(0) | None => None,
        Some(i) if i + 1 == name.len() => None,
        Some(i) => Some(&name[i + 1..]),
    }
}

/// The folder `path` is directly inside, ending in `/`; empty at the
/// repository's root.
fn folder_of(path: &str) -> &str {
    path.rfind('/').map_or("", |i| &path[..=i])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, bytes: usize) -> (String, Option<usize>, bool) {
        (path.to_string(), Some(bytes), false)
    }

    fn dir(path: &str) -> (String, Option<usize>, bool) {
        (path.to_string(), None, true)
    }

    fn texts(children: &[(String, Option<usize>, bool)]) -> Vec<String> {
        shown(children).iter().map(Shown::text).collect()
    }

    /// `count` files `f/n000.md`… of `bytes` bytes each.
    fn markdown(count: usize, bytes: usize) -> Vec<(String, Option<usize>, bool)> {
        (0..count)
            .map(|i| file(&format!("f/n{i:03}.md"), bytes))
            .collect()
    }

    /// **A folder of [`CROWDED_ABOVE`] children or fewer names every one**,
    /// however many share an extension.
    #[test]
    fn a_folder_at_the_threshold_names_every_child() {
        let children = markdown(CROWDED_ABOVE, 7);
        let lines = texts(&children);
        assert_eq!(lines.len(), CROWDED_ABOVE);
        assert_eq!(lines[0], "f/n000.md 7");
        assert_eq!(lines[99], "f/n099.md 7");
    }

    /// **Past it, an extension of more than [`EXTENSION_FILES`] files is one
    /// line where its first file stood**, and the folders and the other
    /// extensions' files keep a line each.
    #[test]
    fn a_crowded_extension_is_one_line_where_its_first_file_stood() {
        let mut children = vec![dir("f/a"), file("f/b.toml", 12)];
        children.extend(markdown(96, 7));
        children.extend((0..3).map(|i| file(&format!("f/x{i}.rs"), 40 + i)));
        assert_eq!(children.len(), 101);
        assert_eq!(
            texts(&children),
            [
                "f/a/",
                "f/b.toml 12",
                "f/*.md 96 files",
                "f/x0.rs 40",
                "f/x1.rs 41",
                "f/x2.rs 42"
            ]
        );
    }

    /// **[`EXTENSION_FILES`] files of an extension keep their lines; one more
    /// makes them one line.**
    #[test]
    fn an_extension_collapses_only_past_its_limit() {
        let rs = |n: usize| -> Vec<(String, Option<usize>, bool)> {
            (0..n).map(|i| file(&format!("f/r{i:02}.rs"), 5)).collect()
        };
        let mut at_limit = markdown(90, 7);
        at_limit.extend(rs(EXTENSION_FILES));
        let lines = texts(&at_limit);
        assert_eq!(lines[0], "f/*.md 90 files");
        assert_eq!(lines.len(), 1 + EXTENSION_FILES);
        assert_eq!(lines[1], "f/r00.rs 5");

        let mut past = markdown(90, 7);
        past.extend(rs(EXTENSION_FILES + 1));
        assert_eq!(texts(&past), ["f/*.md 90 files", "f/*.rs 21 files"]);
    }

    /// **At a repository's root the line names no folder**, and a file with no
    /// extension, a dotfile and a name ending in `.` are never summarised.
    #[test]
    fn a_roots_line_names_no_folder_and_extensionless_files_stay() {
        let mut children: Vec<(String, Option<usize>, bool)> = vec![
            file(".gitignore", 3),
            file("LICENSE", 1000),
            file("odd.", 2),
        ];
        children.extend((0..98).map(|i| file(&format!("n{i:02}.md"), 7)));
        assert_eq!(
            texts(&children),
            [".gitignore 3", "LICENSE 1000", "odd. 2", "*.md 98 files"]
        );
    }

    /// **A folder's key reads every line without the files' sizes**: a run of
    /// files reads the same either way.
    #[test]
    fn a_lines_name_drops_a_files_size_and_keeps_a_runs_count() {
        let mut children = vec![dir("f/a"), file("f/b.toml", 12)];
        children.extend(markdown(99, 7));
        let names: Vec<String> = shown(&children).iter().map(Shown::name).collect();
        assert_eq!(names, ["f/a/", "f/b.toml", "f/*.md 99 files"]);
    }
}
