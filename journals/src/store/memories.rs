//! The memory files in the store (`docs/memories.md` §2): read from what the
//! store holds, written as one commit onto the service's head carrying
//! [`memories_message`], and carried across a replay whole — each write is a
//! memory's whole file, so the last one stands.

use std::collections::BTreeMap;

use zend_vfs::{CommitInfo, Oid, RefOp, RefTransaction, Repo};

use super::beside::{changed_beside, commit_beside};
use super::diff::{apply_changes, Changes};
use super::message::memories_message;
use super::{journal_ref, Store, StoreError};
use crate::error::Error;
use crate::memories::{is_memory_file, Shelf};
use crate::tree::load::in_memories;

impl Store {
    /// The memories, as the store holds them now.
    pub fn memories(&self) -> Shelf {
        Shelf::of(memory_files(&self.files))
    }

    /// The files beside the journals that `kept` names, as the service's head
    /// holds them — never a working tree, which the service does not move:
    /// what npcd's keepers ingest (`docs/memories.md` §5).
    pub fn files_beside(&self, kept: impl Fn(&str) -> bool) -> BTreeMap<String, Vec<u8>> {
        self.files
            .iter()
            .filter(|(path, _)| kept(path))
            .map(|(path, bytes)| (path.clone(), bytes.clone()))
            .collect()
    }

    /// Write `changes` — every one a memory's file — as one commit onto the
    /// service's head, which the next sync pushes. The tree is unchanged: it
    /// never reads `memories/`.
    pub fn write_memories(&mut self, changes: &Changes) -> Result<(), StoreError> {
        if let Some(path) = changes.keys().find(|p| !is_memory_file(p)) {
            return Err(Error::refused(format!("{path} is no memory's file")).into());
        }
        let changes: Changes = changes
            .iter()
            .filter(|(path, change)| self.files.get(*path) != change.as_ref())
            .map(|(p, c)| (p.clone(), c.clone()))
            .collect();
        if changes.is_empty() {
            return Err(Error::refused("that changes nothing").into());
        }
        let new = commit_memories(&self.repo, &self.head, &changes)?;
        let txn = RefTransaction::new().push(RefOp::Update {
            name: journal_ref(),
            new: new.clone(),
            old: self.head.clone(),
        });
        self.repo.update_refs(&txn)?;
        self.head = new;
        apply_changes(&mut self.files, &changes);
        Ok(())
    }
}

/// The memory files among `files`.
pub fn memory_files(
    files: &BTreeMap<String, Vec<u8>>,
) -> impl Iterator<Item = (&String, &Vec<u8>)> {
    files.iter().filter(|(path, _)| in_memories(path))
}

/// `changes` committed onto `base` as a memories commit.
pub(super) fn commit_memories(
    repo: &Repo,
    base: &Oid,
    changes: &Changes,
) -> Result<Oid, StoreError> {
    commit_beside(repo, base, changes, &memories_message())
}

/// What memories commit `c` changed against its first parent: what a replay
/// carries onto the newer base.
pub(super) fn memories_changed(repo: &Repo, c: &CommitInfo) -> Result<Changes, StoreError> {
    changed_beside(repo, c, in_memories)
}
