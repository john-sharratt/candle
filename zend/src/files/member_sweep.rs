//! The knowledge base's member streams that no live file record names,
//! released (`docs/provenance_system_collection.md` D18).
//!
//! A file sealed again — its text changed, or its lead moved its addresses —
//! writes a new record and retires the one it replaced (`code_read::process`),
//! but the replaced version's member streams stay declared: on BlackWorld on
//! 2026-12-12, 9,405 of 32,169 readable sections. The selection pool reads only
//! the live records' members (`Conversation::kb_pool`), so they cost nothing
//! there; this ends their persisted generations, so segment maintenance can
//! reclaim their bytes. Each is retired as a rebuild is
//! ([`Conversation::retire_section_generation`]): a conversation still reading
//! one keeps its resident copy.
//!
//! **What is never swept.** A member is sealed before its record is written,
//! and another member's seal reaches this one before its record does, so a
//! stream declared within [`DECLARED_GRACE`] is left alone. The sweep runs on
//! the ingest worker after a pass, when this member is sealing nothing.
//!
//! **What stops it.** A shared-stream sweep once took every member for
//! superseded and retired the whole knowledge base on the first pass after a
//! restart (2026-11-28, 17,658 members). A record-based sweep fails the same
//! way if the records are missing — not yet replicated, or not decoded — so it
//! refuses to run when no record names a member, or when what it would retire
//! is not a minority of the members ([`sweepable`]).

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use candle_conversation::persistence::streams::StreamId;
use candle_conversation::projection::Conversation;
use candle_conversation::substrate::UnrecordedMembers;

/// How long a member stream is left unrecorded before the sweep takes it: a
/// file's seal and its record's replication finish well inside it.
pub const DECLARED_GRACE: Duration = Duration::from_secs(3_600);

/// Why the sweep released nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// No live record names a member, while unrecorded members exist: the
    /// records are not all here.
    NoRecords { unrecorded: usize },
    /// What would be retired is not a minority of the members.
    NotAMinority { unrecorded: usize, members: usize },
}

/// The streams of `found` the sweep may retire, `recorded` being how many
/// member streams the live records name.
pub fn sweepable(found: &UnrecordedMembers, recorded: usize) -> Result<&[StreamId], Refusal> {
    let unrecorded = found.streams.len();
    if unrecorded == 0 {
        return Ok(&[]);
    }
    if recorded == 0 {
        return Err(Refusal::NoRecords { unrecorded });
    }
    if unrecorded * 2 >= found.members {
        return Err(Refusal::NotAMinority {
            unrecorded,
            members: found.members,
        });
    }
    Ok(&found.streams)
}

/// Release every member stream of `conversation` that no live record names
/// and that was declared before `now_ms` less [`DECLARED_GRACE`]. The
/// streams retired.
pub fn sweep(conversation: &Conversation, now_ms: u64) -> Result<usize, Refusal> {
    let cutoff = now_ms.saturating_sub(DECLARED_GRACE.as_millis() as u64);
    let (found, recorded) = {
        let view = conversation.read();
        (
            view.unrecorded_member_streams(cutoff),
            view.recorded_section_streams().len(),
        )
    };
    let streams = sweepable(&found, recorded)?;
    let mut retired = 0;
    for &stream in streams {
        match conversation.retire_section_generation(stream, "no live file record names it") {
            Ok(()) => retired += 1,
            Err(e) => tracing::warn!(
                target: "zend::files",
                stream = stream.0,
                "an unrecorded member was not released: {e}"
            ),
        }
    }
    if retired > 0 {
        tracing::info!(
            target: "zend::files",
            retired,
            members = found.members,
            "released the member streams no live file record names",
        );
    }
    Ok(retired)
}

/// The wall clock in milliseconds, as the sweep's cutoff reads it.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use candle_conversation::files::{ChunkRecord, FileRecord, FileUnit, LineSpan, MemberRef};
    use candle_conversation::persistence::content_hash::{section_stream_id, ContentHash};
    use candle_conversation::persistence::streams::ContentAddress;

    use super::*;
    use crate::files::records;

    fn found(streams: &[u64], members: usize) -> UnrecordedMembers {
        UnrecordedMembers {
            streams: streams.iter().map(|&s| StreamId(s)).collect(),
            members,
        }
    }

    /// **The sweep takes a minority, and only with records present**: nothing
    /// to take is no refusal; unrecorded members with no record at all are the
    /// records missing; half the members or more is too many to be stale.
    #[test]
    fn the_sweep_takes_a_minority_and_only_with_records() {
        assert_eq!(sweepable(&found(&[], 10), 0), Ok(&[][..]));
        assert_eq!(
            sweepable(&found(&[1, 2], 10), 8),
            Ok(&[StreamId(1), StreamId(2)][..])
        );
        assert_eq!(
            sweepable(&found(&[1], 10), 0),
            Err(Refusal::NoRecords { unrecorded: 1 })
        );
        assert_eq!(
            sweepable(&found(&[1, 2, 3, 4, 5], 10), 5),
            Err(Refusal::NotAMinority {
                unrecorded: 5,
                members: 10
            })
        );
        assert_eq!(
            sweepable(&found(&[1, 2, 3, 4], 10), 6).map(<[_]>::len),
            Ok(4)
        );
    }

    fn record(path: &str, blob: &str, section: u64) -> FileRecord {
        FileRecord {
            content_key: format!("v1:{path}@{blob}"),
            path: path.into(),
            blob: blob.into(),
            unit: FileUnit::File,
            lines: 3,
            lang: "rs".into(),
            branches: vec!["main".into()],
            chunks: vec![ChunkRecord {
                lines: LineSpan { first: 1, last: 3 },
                member: MemberRef {
                    address: ContentAddress {
                        prefix_hash: ContentHash { lo: 1, hi: 0 },
                        section_hash: ContentHash { lo: section, hi: 0 },
                    },
                    tokens: 10,
                },
            }],
        }
    }

    /// **With no member declared, the sweep releases nothing**, records or
    /// not: an empty knowledge base, or one whose records alone have arrived.
    #[test]
    fn a_knowledge_base_with_no_member_streams_releases_nothing() {
        let conversation = Conversation::new();
        assert_eq!(sweep(&conversation, now_ms()), Ok(0));
        let r = record("candle/a.rs", "aa", 2);
        records::put(&conversation, &r).unwrap();
        assert_eq!(sweep(&conversation, now_ms()), Ok(0));
        assert!(conversation
            .read()
            .recorded_section_streams()
            .contains(&section_stream_id(r.chunks[0].member.address)));
    }
}
