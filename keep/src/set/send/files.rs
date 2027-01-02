//! The files `keep send` was given, read and named as the set has them.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context};
use cluster::upgrade::sum::{file_sha256, hex};

use super::SendArgs;
use crate::set::names::is_commit;
use crate::set::{Declared, SetFile};

/// The set `args` name, and the path of each of its files by SHA-256.
pub fn declare(args: &SendArgs) -> anyhow::Result<(Declared, BTreeMap<String, PathBuf>)> {
    if !is_commit(&args.commit) {
        bail!(
            "`{}` is not a whole commit: give all 40 digits, lower case",
            args.commit
        );
    }
    let mut paths: Vec<(String, PathBuf)> = args
        .files
        .iter()
        .map(|f| (f.name.clone(), f.path.clone()))
        .collect();
    for folder in &args.folders {
        paths.extend(
            directly_in(&folder.path)
                .with_context(|| format!("reading {}", folder.path.display()))?
                .into_iter()
                .map(|(name, path)| (format!("{}/{name}", folder.name), path)),
        );
    }
    let mut files = Vec::new();
    let mut sources = BTreeMap::new();
    for (name, path) in paths {
        let reading = || format!("reading {}", path.display());
        let size = fs::metadata(&path).with_context(reading)?.len();
        let sha256 = hex(&file_sha256(&path).with_context(reading)?);
        sources.insert(sha256.clone(), path.clone());
        files.push(SetFile {
            path: name,
            size,
            sha256,
        });
    }
    let declared = Declared {
        service: args.service.clone(),
        commit: args.commit.clone(),
        files,
        plan: args.plan,
    };
    Ok((declared, sources))
}

/// The files directly in `folder`, by name.
fn directly_in(folder: &Path) -> anyhow::Result<Vec<(String, PathBuf)>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        if entry.path().is_file() {
            let name = entry
                .file_name()
                .into_string()
                .map_err(|name| anyhow::anyhow!("{name:?} is no name a set can have"))?;
            out.push((name, entry.path()));
        }
    }
    out.sort();
    Ok(out)
}
