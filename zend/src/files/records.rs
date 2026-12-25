//! The knowledge base's file records in the substrate
//! (`docs/provenance_system_collection.md` §12 D1, D15): written when a file's
//! members commit, retired when no branch holds the version any more, and read
//! by the planner as the files the knowledge base holds.
//!
//! A record is one keyed object, so it replicates whole: a member that has a
//! record has every member address the file was sealed as, with nothing
//! arriving after it. A record names members by address; whether this process
//! has sealed or restored them is asked of the names they register under
//! ([`placeable`]).

use std::sync::Arc;

use candle_conversation::files::names::chunk_name;
use candle_conversation::files::{files_owner, path_prefix, FileRecord, FILES_PREFIX};
use candle_conversation::persistence::content_hash::section_stream_id;
use candle_conversation::persistence::record::CustomObjectPayload;
use candle_conversation::projection::Conversation;

/// Every live file record.
pub fn all(conversation: &Conversation) -> Vec<FileRecord> {
    under(conversation, FILES_PREFIX)
}

/// Every live record at the folder `folder` and below it — `""` for every
/// record: a range of the key index.
pub fn below(conversation: &Conversation, folder: &str) -> Vec<FileRecord> {
    under(conversation, &format!("{FILES_PREFIX}{folder}"))
}

/// How many live records are folders' listings (`folders`) or files' texts,
/// read from their keys alone: a folder's path, and so its key before the
/// blob, ends with `/`.
pub fn count(conversation: &Conversation, folders: bool) -> usize {
    conversation
        .shared()
        .custom_objects_count_where(FILES_PREFIX, |key| {
            key.rsplit_once('@')
                .is_some_and(|(path, _)| path.ends_with('/') == folders)
        })
}

/// Every live record of `path`, whatever its blob.
pub fn of_path(conversation: &Conversation, path: &str) -> Vec<FileRecord> {
    under(conversation, &path_prefix(path))
}

/// The records under `prefix`, as the substrate holds them decoded.
fn under(conversation: &Conversation, prefix: &str) -> Vec<FileRecord> {
    conversation
        .shared()
        .file_records_under(prefix)
        .into_iter()
        .map(Arc::unwrap_or_clone)
        .collect()
}

/// Write `record`, replacing what its key held.
pub fn put(conversation: &Conversation, record: &FileRecord) -> anyhow::Result<()> {
    conversation
        .shared()
        .put_custom_object(record.to_object())?;
    Ok(())
}

/// Retire `record`: its key ceases, every member reads it as gone.
pub fn retire(conversation: &Conversation, record: &FileRecord) -> anyhow::Result<()> {
    conversation
        .shared()
        .put_custom_object(CustomObjectPayload::ceased(record.object_key()))?;
    Ok(())
}

/// Whether this process holds `record`'s members: its last section
/// registered, which a file's seal does last of its chain, so a record whose
/// chain this process sealed or restored whole, and no member of it ended
/// since. A record that arrived from another member, or survived a restart, is
/// not until the ingest's walk seals its chain here (§12 D15).
///
/// **Only an ended member says no.** A member whose generation a tombstone
/// ended, with none standing after it, is searched by nobody and gone at the
/// next start, whatever copy its name still resolves to; the next pass seals it
/// again. A restore asks more of a member — that its chunks are in the log —
/// and that is not asked here: they are on their way for one just sealed, and
/// for one another member has just sealed again, and a pass that sealed either
/// afresh would set the two sealing it in turn.
pub fn placeable(conversation: &Conversation, record: &FileRecord) -> bool {
    let read = conversation.read();
    record.chunks.last().is_some_and(|last| {
        let name = chunk_name(&record.path, &record.blob, last.lines);
        read.owned_section_named(files_owner(), &name).is_some()
    }) && !record
        .chunks
        .iter()
        .any(|c| read.is_section_tombstoned(section_stream_id(c.member.address)))
}

#[cfg(test)]
mod placeable_tests;

#[cfg(test)]
mod tests {
    use candle_conversation::files::{ChunkRecord, FileUnit, LineSpan, MemberRef};
    use candle_conversation::persistence::content_hash::ContentHash;
    use candle_conversation::persistence::streams::ContentAddress;

    use super::*;

    fn record(path: &str, blob: &str) -> FileRecord {
        let member = MemberRef {
            address: ContentAddress {
                prefix_hash: ContentHash { lo: 1, hi: 0 },
                section_hash: ContentHash { lo: 2, hi: 0 },
            },
            tokens: 10,
        };
        FileRecord {
            content_key: format!("v1:{path}@{blob}"),
            path: path.to_string(),
            blob: blob.to_string(),
            unit: FileUnit::File,
            lines: 3,
            lang: "rs".into(),
            branches: vec!["main".into()],
            chunks: vec![ChunkRecord {
                lines: LineSpan { first: 1, last: 3 },
                member,
            }],
            sealed_by: 0,
            groups: None,
            headers: None,
        }
    }

    /// **A record written reads back under its path, and a retired one is
    /// gone**, while another version of the same path stands.
    #[test]
    fn a_retired_record_is_gone_and_the_other_version_stands() {
        let conversation = Conversation::new();
        let old = record("candle/a.rs", "aa");
        let new = record("candle/a.rs", "bb");
        let other = record("candle/b.rs", "cc");
        for r in [&old, &new, &other] {
            put(&conversation, r).unwrap();
        }
        assert_eq!(all(&conversation).len(), 3);
        retire(&conversation, &old).unwrap();
        assert_eq!(of_path(&conversation, "candle/a.rs"), vec![new.clone()]);
        assert_eq!(all(&conversation).len(), 2);
    }

    /// **A folder's records are its own and its descendants'**, never a
    /// sibling's that only starts with its name; and the files and the folders
    /// count apart, by their keys.
    #[test]
    fn a_folder_reads_below_itself_and_kinds_count_apart() {
        let conversation = Conversation::new();
        for r in [
            record("candle/src/a.rs", "aa"),
            record("candle/src/", "bb"),
            record("candle-extra/b.rs", "cc"),
            record("candle/", "dd"),
        ] {
            put(&conversation, &r).unwrap();
        }
        let paths = |folder: &str| -> Vec<String> {
            below(&conversation, folder)
                .into_iter()
                .map(|r| r.path)
                .collect()
        };
        assert_eq!(paths("candle/src/"), ["candle/src/", "candle/src/a.rs"]);
        assert_eq!(
            paths("candle/"),
            ["candle/", "candle/src/", "candle/src/a.rs"]
        );
        assert_eq!(paths("").len(), 4);
        assert_eq!(count(&conversation, true), 2);
        assert_eq!(count(&conversation, false), 2);
    }

    /// **A record is placeable only once this process has named its last
    /// section**: one read from the substrate alone is not.
    #[test]
    fn a_record_is_placeable_once_its_last_section_is_named_here() {
        let conversation = Conversation::new();
        let r = record("candle/a.rs", "aa");
        put(&conversation, &r).unwrap();
        assert!(!placeable(&conversation, &r));
        let section = conversation.allocate_owned_section().expect("an owned id");
        conversation.register_owned_section(files_owner(), "candle/a.rs@aa#1-3", section);
        assert!(placeable(&conversation, &r));
    }
}
