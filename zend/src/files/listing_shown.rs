//! Which lines a folder's listing shows (`docs/provenance_system_collection.md`
//! §12 D14). A folder of more than [`CROWDED_ABOVE`] children is summarised:
//!
//! - more than [`KIND_LIMIT`] subfolders are one line where the first of them
//!   stands — `assets/*/ 412 folders`;
//! - more than [`KIND_LIMIT`] files of one extension are one line where the
//!   first of them stands — `imports/claude-ai/*.md 1313 files`;
//! - only the [`KEPT_KINDS`] most common extensions are shown at all, each
//!   named or as its line; the files of every other extension, and more than
//!   [`KIND_LIMIT`] files with no extension, are one last line —
//!   `data/* 87 other files`.
//!
//! Every other child is a line of its own, so a summarised listing holds at
//! most a few dozen lines whatever the folder holds.
//!
//! A listing is what each file of its folder is sealed behind (`files::lead`),
//! and a member the knowledge base places, so its length is paid by every file
//! it leads and every prompt it is placed in. Listed one a line, the 1,313
//! imports of `journals/imports/claude-ai/` were a ~45,000-token lead, and the
//! recurrent state behind it was prefilled again for each of the 1,313 files
//! it led (BlackWorld, 2026-11-30: 15 s a file). The children a summary line
//! stands for are each still placed by provenance on their own, and
//! `file_list` names them.

use std::collections::{HashMap, HashSet};

/// A folder holding more children than this is summarised.
pub const CROWDED_ABOVE: usize = 100;

/// In a summarised folder, more subfolders than this, or more files of one
/// extension, are shown as one line.
pub const KIND_LIMIT: usize = 20;

/// In a summarised folder, how many extensions — the most common first — are
/// shown; the files of the rest are one line.
pub const KEPT_KINDS: usize = 10;

/// One line of a folder's listing. `folder` is the folder's
/// repository-relative path ending in `/`, empty for the repository's root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shown<'a> {
    /// A child on a line of its own: its repository-relative path, its size
    /// when it is a file, and whether it is a folder.
    Entry {
        path: &'a str,
        bytes: Option<usize>,
        is_dir: bool,
    },
    /// The `count` files of `extension` directly inside `folder`.
    Files {
        folder: &'a str,
        extension: &'a str,
        count: usize,
    },
    /// The `count` subfolders directly inside `folder`.
    Folders { folder: &'a str, count: usize },
    /// The `count` files of `folder` no other line shows.
    Other { folder: &'a str, count: usize },
}

impl Shown<'_> {
    /// The line the listing shows: a folder with its `/`, a file followed by
    /// a space and its size, and a summary line as its count.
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
            Shown::Folders { folder, count } => format!("{folder}*/ {count} folders"),
            Shown::Other { folder, count } => format!("{folder}* {count} other files"),
        }
    }
}

/// What one child of a summarised folder becomes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fate {
    /// A line of its own.
    Named,
    /// Counted into the line of its kind, the first of its kind placing it.
    Run,
    /// Counted into the last line.
    Other,
}

/// The lines of the listing of a folder whose children are `children` —
/// `(path, bytes, is_dir)`, repository-relative, in the order `Tree::children`
/// gives them — in that order, the other files' line last.
pub fn shown(children: &[(String, Option<usize>, bool)]) -> Vec<Shown<'_>> {
    if children.len() <= CROWDED_ABOVE {
        return children
            .iter()
            .map(|(path, bytes, is_dir)| Shown::Entry {
                path,
                bytes: *bytes,
                is_dir: *is_dir,
            })
            .collect();
    }
    let folders = children.iter().filter(|(_, _, is_dir)| *is_dir).count();
    let mut kinds: HashMap<Option<&str>, usize> = HashMap::new();
    for (path, _, is_dir) in children {
        if !is_dir {
            *kinds.entry(file_extension(path)).or_default() += 1;
        }
    }
    let mut ranked: Vec<(Option<&str>, usize)> = kinds.iter().map(|(&k, &n)| (k, n)).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let kept: HashSet<Option<&str>> = ranked.iter().take(KEPT_KINDS).map(|&(k, _)| k).collect();
    let fate = |is_dir: bool, kind: Option<&str>| -> Fate {
        if is_dir {
            return if folders > KIND_LIMIT {
                Fate::Run
            } else {
                Fate::Named
            };
        }
        match (kept.contains(&kind), kinds[&kind] > KIND_LIMIT, kind) {
            (false, _, _) | (true, true, None) => Fate::Other,
            (true, true, Some(_)) => Fate::Run,
            (true, false, _) => Fate::Named,
        }
    };
    let mut placed: HashSet<Option<&str>> = HashSet::new();
    let mut folders_placed = false;
    let mut others = 0usize;
    let mut out = Vec::new();
    for (path, bytes, is_dir) in children {
        let kind = (!is_dir).then(|| file_extension(path)).flatten();
        match fate(*is_dir, kind) {
            Fate::Named => out.push(Shown::Entry {
                path,
                bytes: *bytes,
                is_dir: *is_dir,
            }),
            Fate::Run if *is_dir => {
                if !folders_placed {
                    folders_placed = true;
                    out.push(Shown::Folders {
                        folder: folder_of(path),
                        count: folders,
                    });
                }
            }
            Fate::Run => {
                if placed.insert(kind) {
                    out.push(Shown::Files {
                        folder: folder_of(path),
                        extension: kind.unwrap_or_default(),
                        count: kinds[&kind],
                    });
                }
            }
            Fate::Other => others += 1,
        }
    }
    if others > 0 {
        out.push(Shown::Other {
            folder: folder_of(&children[0].0),
            count: others,
        });
    }
    out
}

/// The extension of the file at `path`: what follows the last `.` of its
/// name. `None` for a name with no `.`, a dotfile's leading `.`
/// (`.gitignore`), and a name ending in `.`.
fn file_extension(path: &str) -> Option<&str> {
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

    /// **Past it, an extension of more than [`KIND_LIMIT`] files is one line
    /// where its first file stood**, and the folders and the other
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

    /// **[`KIND_LIMIT`] files of an extension keep their lines; one more
    /// makes them one line.**
    #[test]
    fn an_extension_collapses_only_past_its_limit() {
        let rs = |n: usize| -> Vec<(String, Option<usize>, bool)> {
            (0..n).map(|i| file(&format!("f/r{i:02}.rs"), 5)).collect()
        };
        let mut at_limit = markdown(90, 7);
        at_limit.extend(rs(KIND_LIMIT));
        let lines = texts(&at_limit);
        assert_eq!(lines[0], "f/*.md 90 files");
        assert_eq!(lines.len(), 1 + KIND_LIMIT);
        assert_eq!(lines[1], "f/r00.rs 5");

        let mut past = markdown(90, 7);
        past.extend(rs(KIND_LIMIT + 1));
        assert_eq!(texts(&past), ["f/*.md 90 files", "f/*.rs 21 files"]);
    }

    /// **More than [`KIND_LIMIT`] subfolders are one line where the first of
    /// them stood**; [`KIND_LIMIT`] keep their lines.
    #[test]
    fn crowded_subfolders_are_one_line_where_the_first_stood() {
        let mut many: Vec<(String, Option<usize>, bool)> = vec![file("f/a.toml", 3)];
        many.extend((0..120).map(|i| dir(&format!("f/d{i:03}"))));
        many.push(file("f/z.rs", 4));
        assert_eq!(texts(&many), ["f/a.toml 3", "f/*/ 120 folders", "f/z.rs 4"]);

        let mut few: Vec<(String, Option<usize>, bool)> = (0..KIND_LIMIT)
            .map(|i| dir(&format!("f/d{i:02}")))
            .collect();
        few.extend(markdown(90, 7));
        let lines = texts(&few);
        assert_eq!(lines.len(), KIND_LIMIT + 1);
        assert_eq!(lines[0], "f/d00/");
        assert_eq!(lines[KIND_LIMIT], "f/*.md 90 files");
    }

    /// **Only the [`KEPT_KINDS`] most common extensions are shown; every other
    /// file is the last line.** Twelve extensions: the two least common, and
    /// their files, are `other files`.
    #[test]
    fn past_the_kept_extensions_every_other_file_is_the_last_line() {
        let mut children: Vec<(String, Option<usize>, bool)> = markdown(80, 7);
        // Ten extensions of two files each, a … j, then k and l of one each.
        for (i, ext) in ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
            .iter()
            .enumerate()
        {
            children.push(file(&format!("f/p{i}.{ext}"), 1));
            children.push(file(&format!("f/q{i}.{ext}"), 1));
        }
        children.push(file("f/r.k", 1));
        children.push(file("f/s.l", 1));
        let lines = texts(&children);
        assert_eq!(lines[0], "f/*.md 80 files");
        // md, then the nine most common of the rest by count and then name.
        assert_eq!(lines.len(), 1 + 9 * 2 + 1);
        assert_eq!(lines[1], "f/p0.a 1");
        assert!(!lines.iter().any(|l| l.ends_with(".j 1")));
        assert_eq!(lines.last().unwrap(), "f/* 4 other files");
    }

    /// **More than [`KIND_LIMIT`] files with no extension go to the last
    /// line**, a few keep their lines; a dotfile and a name ending in `.` are
    /// files with no extension.
    #[test]
    fn many_extensionless_files_go_to_the_last_line() {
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

        let mut bare: Vec<(String, Option<usize>, bool)> =
            (0..30).map(|i| file(&format!("f/bin{i:02}"), 9)).collect();
        bare.extend(markdown(80, 7));
        assert_eq!(texts(&bare), ["f/*.md 80 files", "f/* 30 other files"]);
    }

    /// **A folder's key reads every line without the files' sizes**: a
    /// summary line reads the same either way.
    #[test]
    fn a_lines_name_drops_a_files_size_and_keeps_a_summarys_count() {
        let mut children = vec![dir("f/a"), file("f/b.toml", 12)];
        children.extend(markdown(99, 7));
        let names: Vec<String> = shown(&children).iter().map(Shown::name).collect();
        assert_eq!(names, ["f/a/", "f/b.toml", "f/*.md 99 files"]);
    }
}
