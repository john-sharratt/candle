//! The household's memories as a shared layer of the mind (`docs/memories.md`
//! §5): every memory file of npcd's journals checkout (`memories/<category>/
//! <name>.md`) and every journal imported beside them (`imports/<source>/
//! <name>.md`), one document a file, written to the `household` layer's own
//! group.
//!
//! **Shared, and drawn only where a bearing says so.** The group is one of the
//! bearings' shelves (`engine::bearings`): a personality whose bearing names
//! `household` — Zen — is offered its documents, and every other is offered
//! none. A mind that declares no bearings leaves it closed, never open.
//!
//! **Recorded under keys of their own, never a mind path.** `memories/people/
//! ben.md` is `journals/memories/people/ben.md` in the ingest ledger and on its
//! conversation. The mind's own retirement judges mind paths against the mind
//! and passes these by; [`missing`] judges them against the checkout, so a file
//! removed there retires its conversation at the next start.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use journals::imports::is_import;
use journals::memories::Address;

use crate::engine::ingest::{address, LayerReport, LayerSource, Pending};
use crate::engine::watcher::{Ledger, Reconcile};

/// The layer they are written to, by its `name:` in the mind's schema.
pub const LAYER: &str = "household";

/// What the loading screen counts them as.
pub const UNIT: &str = "documents";

/// The root of every record key: `journals/<file>`.
const KEY_ROOT: &str = "journals";

/// The files the layer holds, as the journals checkout's head has them: each
/// path of the repository and its bytes.
pub type Held = BTreeMap<String, Vec<u8>>;

/// Whether `file`, a path of the checkout, is one the layer holds: a memory,
/// or an imported journal.
pub fn held(file: &str) -> bool {
    Address::of_path(file).is_some() || is_import(file)
}

/// Whether `key` is a record of a checkout's file, not a mind path.
pub fn is_ledger_key(key: &Path) -> bool {
    key.to_string_lossy()
        .replace('\\', "/")
        .starts_with(&format!("{KEY_ROOT}/"))
}

/// The record key for the checkout's file `file`.
fn key(file: &str) -> PathBuf {
    PathBuf::from(format!("{KEY_ROOT}/{file}"))
}

/// The checkout's file a record key names.
fn file_of(key: &Path) -> Option<String> {
    let text = key.to_string_lossy().replace('\\', "/");
    text.strip_prefix(&format!("{KEY_ROOT}/"))
        .map(str::to_string)
}

/// The source the layer's documents are written as: shared ground, its own.
pub fn source() -> LayerSource {
    LayerSource {
        name: LAYER.to_string(),
        dir: PathBuf::from(KEY_ROOT),
        unit: UNIT.to_string(),
        owner: None,
    }
}

/// What a held file's document says it is, before its text: the household's
/// memory of something, or a conversation it had elsewhere.
///
/// **Labelled as the dreams are, so a recalled one reads as remembered.** Its
/// turn's user half is its address, which the bearings read; unlabelled, the
/// text after it read as a file somebody showed, and asked which dehumidifier
/// had been bought, Zen held the very conversation that settled it and
/// answered that it had no record. `None` for a file the layer does not hold.
fn label(file: &str) -> Option<String> {
    if let Some(memory) = Address::of_path(file) {
        return Some(format!(
            "What you know now of the household — its memory of {memory}, kept current:"
        ));
    }
    let rest = file.strip_prefix("imports/").filter(|_| is_import(file))?;
    let (source, name) = rest.split_once('/')?;
    let name = name.strip_suffix(".md").unwrap_or(name);
    Some(format!(
        "What you remember of a conversation the household had on {source} ({name}):"
    ))
}

/// What the substrate is still owed of `files`, as the ledger has it: each
/// held file new or moved since it was written, known by its address
/// (`household/memories/people/ben`), whose topic — `memories` or `imports` —
/// is what a bearing may draw by, its text after its [`label`]. A file that is
/// not UTF-8 is counted failed.
pub fn pending(files: &Held, ledger: &Ledger) -> (Vec<Pending>, LayerReport) {
    let mut out = Vec::new();
    let mut report = LayerReport {
        layer: LAYER.to_string(),
        ..Default::default()
    };
    for (file, bytes) in files.iter().filter(|(f, _)| held(f)) {
        let (Ok(text), Some(label)) = (String::from_utf8(bytes.clone()), label(file)) else {
            report.failed += 1;
            continue;
        };
        // The ledger keeps what the turn was written from, label and all, so
        // a start that finds the file unchanged finds the same text.
        let content = format!("{label}\n\n{text}");
        let path = key(file);
        match ledger.inspect(&path, Some(&content)) {
            Reconcile::Added | Reconcile::Changed => {
                out.push(Pending {
                    addr: address(LAYER, None, Path::new(""), Path::new(file)),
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

/// Every record of a checkout's file the ledger keeps that is no longer
/// held: gone from `files`, or no file the layer holds.
pub fn missing(ledger: &Ledger, files: &Held) -> Vec<PathBuf> {
    ledger.missing_where(|p| {
        is_ledger_key(p) && !file_of(p).is_some_and(|f| held(&f) && files.contains_key(&f))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::bearings::topic;
    use crate::mind::files::MindFiles;

    const BEN: &str = "---\nname: ben\ndescription: Ben\n---\n\n- [stated] Ben is six.\n";
    const TALK: &str = "---\ncue: the paludarium pump\n---\n\nChose a 12 V pump.\n";

    /// A checkout's head: what the layer holds, and what it does not.
    fn checkout() -> Held {
        [
            ("memories/people/ben.md", BEN.as_bytes()),
            ("memories/README.md", b"# Memories\n"),
            ("memories/elsewhere/x.md", b"x\n"),
            ("memories/people/bad.md", &[0xff, 0xfe]),
            ("imports/claude-ai/2026-05-04-1037-pump.md", TALK.as_bytes()),
            ("imports/README.md", b"# Imports\n"),
            ("groups/zen/group.yaml", b"group: zen\n"),
        ]
        .into_iter()
        .map(|(p, b)| (p.to_string(), b.to_vec()))
        .collect()
    }

    /// **Each memory and each imported journal is owed once**, under its own
    /// key and an address whose topic a bearing draws by; the READMEs, a
    /// folder that is no category and the journals themselves left out, a
    /// file that is not text counted failed; and nothing again once the
    /// ledger has it.
    #[test]
    fn each_file_is_owed_once() {
        let files = checkout();
        let ledger = Ledger::new();
        let (owed, report) = pending(&files, &ledger);
        let addrs: Vec<&str> = owed.iter().map(|p| p.addr.as_str()).collect();
        assert_eq!(
            addrs,
            [
                "household/imports/claude-ai/2026-05-04-1037-pump",
                "household/memories/people/ben"
            ]
        );
        let topics: Vec<Option<&str>> = addrs.iter().map(|a| topic(a)).collect();
        assert_eq!(topics, [Some("imports"), Some("memories")]);
        assert_eq!(
            owed[0].body,
            format!(
                "What you remember of a conversation the household had on claude-ai \
                 (2026-05-04-1037-pump):\n\n{TALK}"
            )
        );
        assert_eq!(
            owed[1].body,
            format!(
                "What you know now of the household — its memory of people/ben, kept \
                 current:\n\n{BEN}"
            )
        );
        assert_eq!(
            owed[1].path,
            PathBuf::from("journals/memories/people/ben.md")
        );
        assert_eq!((report.written, report.failed), (2, 1));
        assert!(owed.iter().all(|p| is_ledger_key(&p.path)));
        assert_eq!(source().tags(), ["household".to_string()]);

        for p in &owed {
            ledger.reconcile(&p.path, Some(&p.body));
        }
        assert!(pending(&files, &ledger).0.is_empty());
    }

    /// **A record no longer held is missing**: its file gone from the
    /// checkout, or a key that names no file the layer holds — what an older
    /// per-character copy was recorded under — and the mind's own check passes
    /// every one by.
    #[test]
    fn a_record_no_longer_held_is_missing() {
        let files = checkout();
        let mind = tempfile::tempdir().unwrap();
        let ledger = Ledger::new();
        let ben = key("memories/people/ben.md");
        let gone = key("memories/people/ann.md");
        let older = PathBuf::from("journals/zen-moon/memories/people/ben.md");
        for (k, text) in [(&ben, BEN), (&gone, "ann"), (&older, BEN)] {
            ledger.reconcile(k, Some(text));
        }
        assert_eq!(missing(&ledger, &files), [gone.clone(), older.clone()]);
        assert_eq!(missing(&ledger, &Held::new()), [gone, ben, older]);
        assert!(
            ledger.missing(&MindFiles::folder(mind.path())).is_empty(),
            "no mind path"
        );
    }
}
