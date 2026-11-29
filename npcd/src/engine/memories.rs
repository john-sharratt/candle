//! The household's memories in a keeper's `memory` layer (`docs/memories.md`
//! §5): every memory file of npcd's journals checkout (`memories/<category>/
//! <name>.md`) and every journal imported beside them (`imports/<source>/
//! <name>.md`), one document a file, ingested for each personality whose
//! `reaches:` names `memories` — Zen — as its own memories are, tagged as its
//! own, so no other character recalls them.
//!
//! **Recorded under a key of their own, never a mind path.** A keeper's copy
//! of `memories/people/ben.md` is `journals/zen/memories/people/ben.md` in the
//! ingest ledger and on its conversations. The mind's own retirement judges
//! mind paths against the mind and passes these by; [`missing`] judges them
//! against the checkout, so a file removed there, or a personality that no
//! longer keeps them, retires its conversations at the next start. One key per
//! keeper, so two keepers each hold their own copy.

use std::path::{Path, PathBuf};

use journals::imports::{is_import, IMPORTS};
use journals::memories::{Address, DIR};
use serde_json::Value;

use crate::engine::beyond::{declared, Group};
use crate::engine::ingest::{address, LayerReport, LayerSource, Pending};
use crate::engine::watcher::{Ledger, Reconcile};
use crate::mind::files::MindFiles;

/// The layer a keeper holds them in.
pub const LAYER: &str = "memory";

/// What the loading screen counts them as.
pub const UNIT: &str = "memories";

/// The root of every keeper's record key: `journals/<keeper>/<file>`.
const KEY_ROOT: &str = "journals";

/// The folders of the checkout a keeper holds.
const FOLDERS: [&str; 2] = [DIR, IMPORTS];

/// The household's memories as this member holds them: its journals
/// checkout, and the personalities that keep them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HouseMemories {
    /// The journals checkout, whose `memories/` and `imports/` they are.
    pub dir: PathBuf,
    /// The personalities whose `reaches:` names `memories`.
    pub keepers: Vec<String>,
}

/// The personalities among `personalities` — each an id and its record —
/// whose `reaches:` names `memories`, in order.
pub fn keepers<'a>(personalities: impl IntoIterator<Item = (&'a str, &'a Value)>) -> Vec<String> {
    personalities
        .into_iter()
        .filter(|(_, body)| declared(body).0.contains(&Group::Memories))
        .map(|(id, _)| id.to_string())
        .collect()
}

/// Whether `file`, a path of the checkout, is one a keeper holds: a memory,
/// or an imported journal.
fn held(file: &str) -> bool {
    Address::of_path(file).is_some() || is_import(file)
}

/// Whether `key` is a keeper's record of a held file, not a mind path.
pub fn is_ledger_key(key: &Path) -> bool {
    key.to_string_lossy()
        .replace('\\', "/")
        .starts_with(&format!("{KEY_ROOT}/"))
}

/// `keeper`'s record key for the held file `file`.
fn key(keeper: &str, file: &str) -> PathBuf {
    PathBuf::from(format!("{KEY_ROOT}/{keeper}/{file}"))
}

/// The keeper and the file of the checkout a record key names.
fn file_of(key: &Path) -> Option<(String, String)> {
    let text = key.to_string_lossy().replace('\\', "/");
    let rest = text.strip_prefix(&format!("{KEY_ROOT}/"))?;
    let (keeper, file) = rest.split_once('/')?;
    Some((keeper.to_string(), file.to_string()))
}

/// The source `keeper`'s memories are written as: its own `memory` layer.
pub fn source(keeper: &str) -> LayerSource {
    LayerSource {
        name: LAYER.to_string(),
        dir: PathBuf::from(format!("{KEY_ROOT}/{keeper}")),
        unit: UNIT.to_string(),
        owner: Some(keeper.to_string()),
    }
}

/// What `keeper` still owes the substrate of what `files` — the journals
/// checkout — holds, as the ledger has it: each held file new or moved since
/// it was written, known by its address (`memory/zen/memories/people/ben`).
pub fn pending(files: &MindFiles, keeper: &str, ledger: &Ledger) -> (Vec<Pending>, LayerReport) {
    let mut out = Vec::new();
    let mut report = LayerReport {
        layer: LAYER.to_string(),
        ..Default::default()
    };
    for file in FOLDERS.iter().flat_map(|f| files.walk(f)) {
        if !held(&file) {
            continue;
        }
        let Some(content) = files.read(&file) else {
            report.failed += 1;
            continue;
        };
        let path = key(keeper, &file);
        match ledger.inspect(&path, Some(&content)) {
            Reconcile::Added | Reconcile::Changed => {
                out.push(Pending {
                    addr: address(LAYER, Some(keeper), Path::new(""), Path::new(&file)),
                    body: content,
                    path,
                });
                report.written += 1;
            }
            Reconcile::Unchanged | Reconcile::Removed => report.unchanged += 1,
        }
    }
    (out, report)
}

/// Every keeper's file the ledger records that is no longer held: gone from
/// the checkout `files`, its personality no longer among `keepers`, or no
/// checkout at all.
pub fn missing(ledger: &Ledger, files: Option<&MindFiles>, keepers: &[String]) -> Vec<PathBuf> {
    ledger.missing_where(|p| {
        is_ledger_key(p)
            && !file_of(p).is_some_and(|(keeper, file)| {
                keepers.contains(&keeper) && held(&file) && files.is_some_and(|f| f.is_file(&file))
            })
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const BEN: &str = "---\nname: ben\ndescription: Ben\n---\n\n- [stated] Ben is six.\n";
    const TALK: &str = "---\ncue: the paludarium pump\n---\n\nChose a 12 V pump.\n";

    fn checkout() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let at = |rel: &str, text: &str| {
            let path = dir.path().join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        at("memories/people/ben.md", BEN);
        at("memories/README.md", "# Memories\n");
        at("memories/elsewhere/x.md", "x\n");
        at("imports/claude-ai/2026-05-04-1037-pump.md", TALK);
        at("imports/README.md", "# Imports\n");
        at("groups/zen/group.yaml", "group: zen\n");
        dir
    }

    /// **The keepers are the personalities that reach `memories`**, and no
    /// other.
    #[test]
    fn the_keepers_reach_memories() {
        let zen = json!({"reaches": ["outside", "memories"]});
        let keeper = json!({"reaches": ["memory"]});
        assert_eq!(
            keepers([("zen-moon", &zen), ("keeper", &keeper)]),
            ["zen-moon"]
        );
    }

    /// **A keeper owes each memory and each imported journal once, as its
    /// own**: under its own key and its own address, the READMEs, a folder
    /// that is no category and the journals themselves left out; and nothing
    /// again once the ledger has it.
    #[test]
    fn a_keeper_owes_each_file_once() {
        let dir = checkout();
        let files = MindFiles::folder(dir.path());
        let ledger = Ledger::new();
        let (owed, report) = pending(&files, "zen-moon", &ledger);
        let addrs: Vec<&str> = owed.iter().map(|p| p.addr.as_str()).collect();
        assert_eq!(
            addrs,
            [
                "memory/zen-moon/memories/people/ben",
                "memory/zen-moon/imports/claude-ai/2026-05-04-1037-pump"
            ]
        );
        assert_eq!(owed[0].body, BEN);
        assert_eq!(
            owed[0].path,
            PathBuf::from("journals/zen-moon/memories/people/ben.md")
        );
        assert_eq!(report.written, 2);
        assert!(owed.iter().all(|p| is_ledger_key(&p.path)));
        assert_eq!(
            source("zen-moon").tags(),
            ["memory".to_string(), "memory:zen-moon".to_string()]
        );

        for p in &owed {
            ledger.reconcile(&p.path, Some(&p.body));
        }
        assert!(pending(&files, "zen-moon", &ledger).0.is_empty());
        assert_eq!(
            pending(&files, "other", &ledger).0.len(),
            2,
            "a keeper of its own"
        );
    }

    /// **A file no longer held is missing**: gone from the checkout, its
    /// keeper no longer keeping, or no checkout — and the mind's own check
    /// passes every one by.
    #[test]
    fn a_file_no_longer_held_is_missing() {
        let dir = checkout();
        let files = MindFiles::folder(dir.path());
        let ledger = Ledger::new();
        let ben = key("zen-moon", "memories/people/ben.md");
        let gone = key("zen-moon", "memories/people/ann.md");
        ledger.reconcile(&ben, Some(BEN));
        ledger.reconcile(&gone, Some("ann"));
        let keepers = ["zen-moon".to_string()];
        assert_eq!(
            missing(&ledger, Some(&files), &keepers),
            std::slice::from_ref(&gone)
        );
        assert_eq!(
            missing(&ledger, Some(&files), &[]),
            [gone.clone(), ben.clone()],
            "in order"
        );
        assert_eq!(missing(&ledger, None, &keepers), [gone, ben]);
        assert!(ledger.missing(&files).is_empty(), "no mind path");
    }
}
