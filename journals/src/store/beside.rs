//! Files kept beside the journals — the diaries, the memories — written as a
//! commit of their own onto the service's head, and carried across a replay
//! whole: each write is a file's whole content, so the last one stands.

use std::collections::BTreeMap;

use zend_vfs::{ChangeSet, CommitInfo, Oid, Repo, RepoPath, Signature};

use super::diff::Changes;
use super::read::files_at;
use super::{git_time, StoreError};
use crate::time::Stamp;

/// `changes` committed onto `base` with `message`: written by the service, at
/// the time it was made.
pub(super) fn commit_beside(
    repo: &Repo,
    base: &Oid,
    changes: &Changes,
    message: &str,
) -> Result<Oid, StoreError> {
    let mut set = ChangeSet::new();
    for (path, change) in changes {
        let path = RepoPath::parse(path)?;
        match change {
            Some(bytes) => set.write_blob(path, bytes.clone(), None)?,
            None => set.delete(path)?,
        }
    }
    let at = git_time(Stamp::now());
    let service = Signature::new("journal service", "journals@tokera", at)?;
    Ok(repo.commit_changes(base, &set, message, &service, &service)?)
}

/// What commit `c` changed against its first parent among the paths `kept`
/// holds: what a replay carries onto the newer base.
pub(super) fn changed_beside(
    repo: &Repo,
    c: &CommitInfo,
    kept: fn(&str) -> bool,
) -> Result<Changes, StoreError> {
    let only = |files: BTreeMap<String, Vec<u8>>| -> BTreeMap<String, Vec<u8>> {
        files.into_iter().filter(|(p, _)| kept(p)).collect()
    };
    let after = only(files_at(repo, &c.oid)?);
    let before = match c.parents.first() {
        Some(parent) => only(files_at(repo, parent)?),
        None => BTreeMap::new(),
    };
    let mut changes = Changes::new();
    for (path, bytes) in &after {
        if before.get(path) != Some(bytes) {
            changes.insert(path.clone(), Some(bytes.clone()));
        }
    }
    for path in before.keys().filter(|p| !after.contains_key(*p)) {
        changes.insert(path.clone(), None);
    }
    Ok(changes)
}
