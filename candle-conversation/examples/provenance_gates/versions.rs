//! The knowledge base's selection pool set against the repositories' HEADs,
//! read-only (`versions`).
//!
//! A section's stream is its content address, `shared/files/<path>@<blob>#<range>`,
//! so a file sealed again after it changed holds a second set of sections
//! beside the first. The pool (`Conversation::kb_pool`) takes every section
//! that reads whole, whatever its blob. This sorts the pool's sections by
//! what their blob is against a ref of the repository the path names
//! (`<repos>/<first path component>`): the object the ref holds, another
//! object of a path the ref still holds, or a path the ref no longer holds at
//! all. A folder's section (a path ending `/`) is addressed by a digest of
//! its own rather than a git object, so it is counted apart, by how many
//! addresses each folder holds.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use anyhow::{bail, Context};
use candle_conversation::files::FILES_PREFIX;
use candle_conversation::persistence::content_hash::section_stream_id;
use candle_conversation::persistence::streams::{StreamDecl, StreamId};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::substrate::Substrate;

/// What one pool section's blob is against its repository's HEAD.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Standing {
    /// The blob HEAD holds at the path.
    Current,
    /// HEAD holds the path at another blob.
    Stale,
    /// HEAD holds no file at the path.
    Gone,
    /// A folder's section, addressed by no git object.
    Folder,
    /// The path names no repository under the root.
    NoRepo,
}

/// A section's path and blob, from its stream's debug name.
pub fn path_and_blob(debug_name: &str) -> Option<(&str, &str)> {
    let name = debug_name.strip_prefix("shared/files/")?;
    let (path, rest) = name.split_once('@')?;
    let blob = rest.split('#').next()?;
    Some((path, blob))
}

/// `blob` at `path` against `heads`, each repository's `path → blob` at HEAD
/// keyed by its folder name.
pub fn standing(
    heads: &BTreeMap<String, BTreeMap<String, String>>,
    path: &str,
    blob: &str,
) -> Standing {
    let Some((repo, rel)) = path.split_once('/') else {
        return Standing::NoRepo;
    };
    if path.ends_with('/') {
        return Standing::Folder;
    }
    let Some(tree) = heads.get(repo) else {
        return Standing::NoRepo;
    };
    match tree.get(rel) {
        Some(b) if b == blob => Standing::Current,
        Some(_) => Standing::Stale,
        None => Standing::Gone,
    }
}

/// `git ls-tree -r <ref>`'s blobs as `path → blob`.
pub fn parse_ls_tree(out: &str) -> BTreeMap<String, String> {
    out.lines()
        .filter_map(|l| {
            let (meta, path) = l.split_once('\t')?;
            let mut f = meta.split_whitespace();
            let (_, kind, blob) = (f.next()?, f.next()?, f.next()?);
            (kind == "blob").then(|| (path.to_string(), blob.to_string()))
        })
        .collect()
}

fn git(repo: &Path, args: &[&str]) -> anyhow::Result<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .with_context(|| format!("running git in {}", repo.display()))?;
    if !out.status.success() {
        bail!(
            "git {} in {}: {}",
            args.join(" "),
            repo.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn ref_tree(repo: &Path, rev: &str) -> anyhow::Result<BTreeMap<String, String>> {
    Ok(parse_ls_tree(&git(repo, &["ls-tree", "-r", rev])?))
}

/// The pool's sections and files under each standing.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub sections: BTreeMap<Standing, usize>,
    /// Each path under the best standing any of its sections has.
    pub files: BTreeMap<Standing, usize>,
    /// Paths whose pool sections span more than one blob, by the path's
    /// standing.
    pub multi_blob: BTreeMap<Standing, usize>,
}

/// Tally `pool`, one `(path, blob)` per section.
pub fn tally(
    heads: &BTreeMap<String, BTreeMap<String, String>>,
    pool: &[(String, String)],
) -> Tally {
    let mut t = Tally::default();
    let mut by_path: BTreeMap<&str, (Standing, BTreeSet<&str>)> = BTreeMap::new();
    for (path, blob) in pool {
        let s = standing(heads, path, blob);
        *t.sections.entry(s).or_default() += 1;
        let e = by_path.entry(path.as_str()).or_insert((s, BTreeSet::new()));
        e.0 = e.0.min(s);
        e.1.insert(blob.as_str());
    }
    for (s, blobs) in by_path.values() {
        *t.files.entry(*s).or_default() += 1;
        if blobs.len() > 1 {
            *t.multi_blob.entry(*s).or_default() += 1;
        }
    }
    t
}

/// Tally the pool of `workspace`, opened read-only, against `rev` of each
/// repository under `repos`, and write each stale or gone section's name to
/// `out`.
pub fn run(workspace: &Path, repos: &Path, rev: &str, out: &Path) -> anyhow::Result<()> {
    let t = Instant::now();
    let mut sub = Substrate::new();
    SubstratePersistence::open_in_with_substrate_read_only(workspace, &mut sub)
        .with_context(|| format!("opening {}", workspace.display()))?;
    println!(
        "opened {} read-only in {:.1}s",
        workspace.display(),
        t.elapsed().as_secs_f64()
    );
    let members: HashSet<StreamId> = sub
        .file_records_under(FILES_PREFIX)
        .iter()
        .flat_map(|r| r.chunks.iter().map(|c| section_stream_id(c.member.address)))
        .collect();
    let mut pool: Vec<(String, String)> = Vec::new();
    let mut unrecorded: BTreeMap<Standing, usize> = BTreeMap::new();
    let mut unrecorded_names: Vec<String> = Vec::new();
    for (sid, e) in sub.all_streams() {
        let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
            continue;
        };
        let Some((path, blob)) = path_and_blob(&d.debug_name) else {
            continue;
        };
        if sub.readable_sig_window(sid).is_none() {
            continue;
        }
        if !members.contains(&sid) {
            unrecorded_names.push(d.debug_name.clone());
        }
        pool.push((path.to_string(), blob.to_string()));
    }
    let names: BTreeSet<&str> = pool
        .iter()
        .filter_map(|(p, _)| p.split_once('/').map(|(r, _)| r))
        .collect();
    let mut heads: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    for name in names {
        let dir = repos.join(name);
        if !dir.join(".git").exists() {
            println!("{name}: no repository at {}", dir.display());
            continue;
        }
        heads.insert(name.to_string(), ref_tree(&dir, rev)?);
    }
    let t = tally(&heads, &pool);
    let n = pool.len();
    let files: usize = t.files.values().sum();
    println!("{n} pool sections in {files} files");
    for (s, c) in &t.sections {
        println!(
            "  sections {s:?}: {c} ({:.1}%)",
            100.0 * *c as f64 / n.max(1) as f64
        );
    }
    for (s, c) in &t.files {
        println!(
            "  files {s:?}: {c} ({:.1}%)",
            100.0 * *c as f64 / files.max(1) as f64
        );
    }
    for (s, c) in &t.multi_blob {
        println!("  files {s:?} with sections of more than one blob: {c}");
    }
    for name in &unrecorded_names {
        if let Some((p, b)) = path_and_blob(name) {
            *unrecorded.entry(standing(&heads, p, b)).or_default() += 1;
        }
    }
    println!(
        "{} pool sections are members of no live file record ({} records hold {} members):",
        unrecorded_names.len(),
        sub.file_records_under(FILES_PREFIX).len(),
        members.len()
    );
    for (s, c) in &unrecorded {
        println!("  {s:?}: {c}");
    }
    let lines: String = pool
        .iter()
        .filter_map(|(p, b)| match standing(&heads, p, b) {
            Standing::Stale | Standing::Gone => {
                Some(format!("{:?}\t{p}@{b}\n", standing(&heads, p, b)))
            }
            _ => None,
        })
        .chain(
            unrecorded_names
                .iter()
                .map(|n| format!("Unrecorded\t{n}\n")),
        )
        .collect();
    std::fs::write(out, lines).with_context(|| format!("writing {}", out.display()))?;
    println!(
        "stale, gone and unrecorded sections are in {}",
        out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heads() -> BTreeMap<String, BTreeMap<String, String>> {
        let tree = parse_ls_tree(
            "100644 blob aaa\tsrc/a.rs\n\
             040000 tree ttt\tsrc\n\
             100644 blob bbb\tsrc/b.rs\n",
        );
        BTreeMap::from([("candle".to_string(), tree)])
    }

    /// **A section name splits into its path and blob.**
    #[test]
    fn a_section_name_splits_into_path_and_blob() {
        assert_eq!(
            path_and_blob("shared/files/candle/src/a.rs@aaa#1-206"),
            Some(("candle/src/a.rs", "aaa"))
        );
        assert_eq!(path_and_blob("conv/turn"), None);
    }

    /// **`ls-tree` keeps blobs and drops trees.**
    #[test]
    fn ls_tree_keeps_blobs() {
        let h = heads();
        assert_eq!(h["candle"].len(), 2);
        assert_eq!(h["candle"]["src/b.rs"], "bbb");
    }

    /// **Each blob stands against HEAD**: HEAD's own, another of a path HEAD
    /// holds, a path HEAD lost, a repository not there.
    #[test]
    fn each_blob_stands_against_head() {
        let h = heads();
        assert_eq!(standing(&h, "candle/src/a.rs", "aaa"), Standing::Current);
        assert_eq!(standing(&h, "candle/src/a.rs", "old"), Standing::Stale);
        assert_eq!(standing(&h, "candle/src/gone.rs", "x"), Standing::Gone);
        assert_eq!(standing(&h, "yenbot/src/a.rs", "aaa"), Standing::NoRepo);
        assert_eq!(standing(&h, "candle/src/", "f00d"), Standing::Folder);
        assert_eq!(standing(&h, "candle/", "f00d"), Standing::Folder);
    }

    /// **A file counts once, under its best section's standing**, and a file
    /// of two blobs is counted as one.
    #[test]
    fn a_file_counts_once_under_its_best_standing() {
        let pool: Vec<(String, String)> = [
            ("candle/src/a.rs", "aaa"),
            ("candle/src/a.rs", "old"),
            ("candle/src/a.rs", "old"),
            ("candle/src/b.rs", "older"),
            ("candle/src/gone.rs", "x"),
        ]
        .iter()
        .map(|(p, b)| (p.to_string(), b.to_string()))
        .collect();
        let t = tally(&heads(), &pool);
        assert_eq!(
            t.sections,
            BTreeMap::from([
                (Standing::Current, 1),
                (Standing::Stale, 3),
                (Standing::Gone, 1)
            ])
        );
        assert_eq!(
            t.files,
            BTreeMap::from([
                (Standing::Current, 1),
                (Standing::Stale, 1),
                (Standing::Gone, 1)
            ])
        );
        assert_eq!(t.multi_blob, BTreeMap::from([(Standing::Current, 1)]));
    }
}
