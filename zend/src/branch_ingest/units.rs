//! The `repo_map` layer's units as one tree lists them: one per folder
//! holding files the layer reads — every one inside a repository, since
//! `file_list` lists inside one repository and never the workspace itself.
//! Derived from what
//! the folder's listing shows and the hint its manifest gives — the one file
//! read, once per manifest version (`manifest::Hints`) — so a unit's key is
//! known before any conversation runs. The ingest and a conversation's
//! retrieval scope both derive units here, so the two can never disagree on a
//! key.

use std::collections::BTreeMap;

use zend_vfs::vfs::Tree;
use zend_vfs::Oid;

use super::keys::{dir_key, Listing};
use super::manifest::is_manifest;
use crate::files::listing_shown::shown;
use crate::repo_scan::types::{Language, ModuleHint};

/// One file of a tree that a layer reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeFile {
    /// Workspace-relative: `candle/zend/src/main.rs`.
    pub path: String,
    pub blob: Oid,
    pub size: u64,
    pub language: Language,
}

/// One folder as a tree lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FolderUnit {
    /// The repository it is in.
    pub repo: String,
    /// Workspace-relative with a trailing `/`: `candle/zend/src/`, or
    /// `candle/` for the repository's root.
    pub dir: String,
    /// How many entries its listing holds.
    pub total: usize,
    /// Every line its listing shows, workspace-relative and without a file's
    /// size — a folder ending in `/`, a crowded extension's run of files as
    /// one line (`files::listing_shown`) — in the listing's order.
    pub listed: Vec<String>,
    /// The hint its request carries: the first of its manifests, in path
    /// order, that gives one.
    pub module_hint: Option<ModuleHint>,
    /// [`dir_key`] over the above.
    pub key: String,
}

/// The folder units of `repo`'s `tree`, given the files of it the layer
/// reads (`read`, workspace-relative, in path order). A folder holding no
/// file the layer reads has no unit; one that does is keyed by all its
/// listing shows, files the layer does not read and subfolders included, and
/// by the hint `hint_of` finds in its manifests.
pub fn folder_units(
    repo: &str,
    tree: &Tree,
    read: &[TreeFile],
    hint_of: &mut dyn FnMut(&TreeFile) -> Option<ModuleHint>,
) -> Vec<FolderUnit> {
    let mut by_dir: BTreeMap<String, Vec<&TreeFile>> = BTreeMap::new();
    for file in read {
        by_dir.entry(dir_of(&file.path)).or_default().push(file);
    }
    let prefix = format!("{repo}/");
    by_dir
        .into_iter()
        .map(|(dir, direct)| {
            let inner = dir
                .strip_prefix(&prefix)
                .unwrap_or("")
                .trim_end_matches('/');
            let children = tree.children(inner);
            let listed: Vec<String> = shown(&children)
                .iter()
                .map(|line| format!("{repo}/{}", line.name()))
                .collect();
            let module_hint = direct
                .iter()
                .filter(|f| is_manifest(basename(&f.path)))
                .find_map(|f| hint_of(f));
            let key = dir_key(
                &dir,
                &Listing {
                    total: children.len(),
                    lines: &listed,
                },
                module_hint.as_ref(),
            );
            FolderUnit {
                repo: repo.to_string(),
                dir,
                total: children.len(),
                listed,
                module_hint,
                key,
            }
        })
        .collect()
}

/// A workspace-relative file's folder, with a trailing `/`.
pub fn dir_of(path: &str) -> String {
    match path.rfind('/') {
        Some(i) => path[..=i].to_string(),
        None => ".".to_string(),
    }
}

fn basename(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// A tree holding `files` — `(repository-relative path, blob id)` — with
/// every folder above them, and each file's size its blob id's length: what
/// a test that needs a listing without a repository builds.
#[cfg(test)]
pub(crate) fn test_tree(files: &[(&str, &str)]) -> Tree {
    use std::collections::BTreeSet;
    use zend_vfs::{FileMode, ObjectKind, RepoPath, SizedEntry, TreeEntry};

    let entry = |path: &str, mode, kind, oid: &str, size| SizedEntry {
        entry: TreeEntry {
            mode,
            kind,
            oid: Oid::parse(oid).unwrap(),
            path: RepoPath::parse(path).unwrap(),
        },
        size,
    };
    let empty = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";
    let dirs: BTreeSet<&str> = files
        .iter()
        .flat_map(|(path, _)| path.match_indices('/').map(move |(i, _)| &path[..i]))
        .collect();
    let mut listing: Vec<SizedEntry> = dirs
        .into_iter()
        .map(|d| entry(d, FileMode::Tree, ObjectKind::Tree, empty, None))
        .collect();
    for (path, blob) in files {
        listing.push(entry(
            path,
            FileMode::Regular,
            ObjectKind::Blob,
            blob,
            Some(blob.len() as u64),
        ));
    }
    Tree::from_listing(Oid::parse(empty).unwrap(), listing)
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &str = "ce013625030ba8dba906f756967f9e9ca394464a";
    const B: &str = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";
    /// A third blob: a `Cargo.toml` giving a different hint from `A`'s.
    const C: &str = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391";

    /// What each blob holds when it is a `Cargo.toml`: `A` and `B` two
    /// versions of one crate's manifest — a version raised, the hint the
    /// same — and `C` a workspace root.
    fn manifest_bytes(blob: &Oid) -> Option<Vec<u8>> {
        let text: &[u8] = match blob.as_str() {
            A => b"[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
            B => b"[package]\nname = \"demo\"\nversion = \"0.2.0\"\n",
            C => b"[workspace]\nmembers = [\"a\"]\n",
            _ => return None,
        };
        Some(text.to_vec())
    }

    /// The units of repository `r` holding `files` (repository-relative
    /// path, blob), every file read as the language its name says.
    fn units(files: &[(&str, &str)]) -> Vec<FolderUnit> {
        units_reading(files, |_| true)
    }

    /// As [`units`], the layer reading only the files `reads` admits.
    fn units_reading(files: &[(&str, &str)], reads: impl Fn(&str) -> bool) -> Vec<FolderUnit> {
        let tree = test_tree(files);
        let read: Vec<TreeFile> = files
            .iter()
            .filter(|(path, _)| reads(path))
            .map(|(path, blob)| TreeFile {
                path: format!("r/{path}"),
                blob: Oid::parse(blob).unwrap(),
                size: 1,
                language: Language::Rust,
            })
            .collect();
        let mut hints = super::super::manifest::Hints::default();
        folder_units("r", &tree, &read, &mut |f: &TreeFile| {
            hints.of(basename(&f.path), &f.blob, manifest_bytes)
        })
    }

    fn dirs(units: &[FolderUnit]) -> Vec<&str> {
        units.iter().map(|u| u.dir.as_str()).collect()
    }

    /// **One unit per folder holding a file**, in path order — a folder that
    /// only holds folders has none, and a repository's root is `repo/`. A
    /// listing shows the folder's subfolders as well as its files.
    #[test]
    fn one_unit_per_folder_that_holds_a_file() {
        let units = units(&[("a/b/c/y.rs", A), ("a/x.rs", A), ("top.rs", A)]);
        assert_eq!(dirs(&units), ["r/", "r/a/", "r/a/b/c/"]);
        assert_eq!(units[0].listed, ["r/a/", "r/top.rs"]);
        assert_eq!(units[1].listed, ["r/a/b/", "r/a/x.rs"]);
        assert!(units.iter().all(|u| u.repo == "r"));
    }

    /// **The listing is what the turn shows, not what the layer reads**: a
    /// file it does not read and a new subfolder both move the key.
    #[test]
    fn what_the_layer_does_not_read_is_still_in_the_listing() {
        let reads = |p: &str| p.ends_with(".rs");
        let base = units_reading(&[("a/x.rs", A)], reads);
        let with_license = units_reading(&[("a/x.rs", A), ("a/LICENSE", A)], reads);
        let with_subfolder = units_reading(&[("a/x.rs", A), ("a/kernels/k.cu", A)], reads);
        let key = |u: &[FolderUnit]| u.iter().find(|u| u.dir == "r/a/").unwrap().key.clone();
        assert_eq!(with_license[0].listed, ["r/a/LICENSE", "r/a/x.rs"]);
        assert_ne!(key(&base), key(&with_license));
        assert_ne!(key(&base), key(&with_subfolder));
    }

    /// **Every line the listing shows is in the key**: a file renamed at the
    /// end of a long listing moves it, as one at its start does.
    #[test]
    fn every_line_the_listing_shows_is_listed() {
        let names: Vec<String> = (0..80).map(|i| format!("a/f{i:03}.rs")).collect();
        let files: Vec<(&str, &str)> = names.iter().map(|n| (n.as_str(), A)).collect();
        let before = units(&files);
        assert_eq!(before[0].listed.len(), 80);
        assert_eq!(before[0].listed[79], "r/a/f079.rs");

        let mut renamed = files.clone();
        renamed[79] = ("a/zz.rs", A);
        let after = units(&renamed);
        assert_eq!(after[0].total, 80);
        assert_eq!(after[0].listed[79], "r/a/zz.rs");
        assert_ne!(after[0].key, before[0].key);
    }

    /// **A crowded folder is keyed by its summary lines**: one more file of a
    /// crowded extension moves the run's count, and so the key.
    #[test]
    fn a_crowded_folder_is_keyed_by_its_run_lines() {
        let names: Vec<String> = (0..120).map(|i| format!("a/n{i:03}.md")).collect();
        let files: Vec<(&str, &str)> = names.iter().map(|n| (n.as_str(), A)).collect();
        let before = units(&files);
        assert_eq!(before[0].listed, ["r/a/*.md 120 files"]);
        assert_eq!(before[0].total, 120);

        let mut more = files.clone();
        more.push(("a/n999.md", A));
        let after = units(&more);
        assert_eq!(after[0].listed, ["r/a/*.md 121 files"]);
        assert_ne!(after[0].key, before[0].key);
    }

    /// **Only a change to what the turns show moves the key.** An edited file
    /// the folder only names does not — a module root and a README included,
    /// since the turns never read a file of it — and nor does a manifest edit
    /// that leaves its hint as it was: the request reads the same. A manifest
    /// edit that changes the hint does.
    ///
    /// The second case is the one that matters for density: keyed on the
    /// manifest's bytes, every `Cargo.toml` version bump split the folder into
    /// another conversation saying the same thing — `candle/` stood ten times
    /// over seven distinct listings across its branches.
    #[test]
    fn what_the_folder_shows_moves_its_key() {
        let key = |files: &[(&str, &str)]| units(files)[0].key.clone();
        let base = key(&[("a/Cargo.toml", A), ("a/mod.rs", A), ("a/README.md", A)]);
        let module_root_edit = key(&[("a/Cargo.toml", A), ("a/mod.rs", B), ("a/README.md", A)]);
        let readme_edit = key(&[("a/Cargo.toml", A), ("a/mod.rs", A), ("a/README.md", B)]);
        let same_hint = key(&[("a/Cargo.toml", B), ("a/mod.rs", A), ("a/README.md", A)]);
        let new_hint = key(&[("a/Cargo.toml", C), ("a/mod.rs", A), ("a/README.md", A)]);
        assert_eq!(base, module_root_edit);
        assert_eq!(base, readme_edit);
        assert_eq!(base, same_hint, "a version bump gives the same request");
        assert_ne!(base, new_hint);
        assert_eq!(
            units(&[("a/Cargo.toml", A), ("a/x.rs", A)])[0].module_hint,
            Some(ModuleHint::CargoPackage {
                name: "demo".into()
            })
        );
    }
}
