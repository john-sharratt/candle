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
//! ([`Conversation::retire_section_generations`]): a conversation still reading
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
//!
//! **Unless the records are whole.** A pass that read the whole workspace,
//! failed and abandoned nothing, and left no backlog has a record for every
//! file it walked: a member none of them names is stale, however many there
//! are. After a full re-seal the replaced members are the majority, and the
//! minority rule alone kept every one of them live — BlackWorld counted 968
//! GB of its 977 GB live on 2026-12-23 ([`super::replaced_members`] releases
//! them as each file is sealed from then on; this reclaims what was left
//! before).

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use candle_conversation::persistence::streams::StreamId;
use candle_conversation::projection::Conversation;
use candle_conversation::substrate::{StandingGeneration, UnrecordedMembers};

use crate::ingest_report::IngestReport;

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
/// member streams the live records name, and `whole` whether the last pass
/// left a record for every file it walked ([`records_whole`]).
pub fn sweepable(
    found: &UnrecordedMembers,
    recorded: usize,
    whole: bool,
) -> Result<&[StreamId], Refusal> {
    let unrecorded = found.streams.len();
    if unrecorded == 0 {
        return Ok(&[]);
    }
    if recorded == 0 {
        return Err(Refusal::NoRecords { unrecorded });
    }
    if !whole && unrecorded * 2 >= found.members {
        return Err(Refusal::NotAMinority {
            unrecorded,
            members: found.members,
        });
    }
    Ok(&found.streams)
}

/// Whether the last reading pass left a record for every file it walked: it
/// ran (`report`), failed and abandoned no file, and nothing of it is still
/// waiting to run (`backlog_empty`).
pub fn records_whole(report: Option<&IngestReport>, backlog_empty: bool) -> bool {
    backlog_empty && report.is_some_and(|r| !r.is_incomplete())
}

/// Release every member stream of `conversation` that no live record names
/// and that was declared before `now_ms` less [`DECLARED_GRACE`], `whole`
/// saying whether the records are whole ([`records_whole`]). The streams
/// retired.
pub fn sweep(conversation: &Conversation, now_ms: u64, whole: bool) -> Result<usize, Refusal> {
    let cutoff = now_ms.saturating_sub(DECLARED_GRACE.as_millis() as u64);
    // One view for what is unrecorded and what it stands as: a member sealed
    // again while the sweep retires keeps its new generation.
    let view = conversation.read();
    let found = view.unrecorded_member_streams(cutoff);
    let recorded = view.recorded_section_streams().len();
    let streams = sweepable(&found, recorded, whole)?;
    let seen: Vec<(StreamId, Vec<StandingGeneration>)> = streams
        .iter()
        .map(|&stream| (stream, view.section_generations(stream)))
        .collect();
    drop(view);
    let mut retired = 0;
    for (stream, generations) in seen {
        match conversation.retire_section_generations(
            stream,
            &generations,
            "no live file record names it",
        ) {
            Ok(ended) => retired += usize::from(ended > 0),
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
        assert_eq!(sweepable(&found(&[], 10), 0, false), Ok(&[][..]));
        assert_eq!(
            sweepable(&found(&[1, 2], 10), 8, false),
            Ok(&[StreamId(1), StreamId(2)][..])
        );
        assert_eq!(
            sweepable(&found(&[1], 10), 0, false),
            Err(Refusal::NoRecords { unrecorded: 1 })
        );
        assert_eq!(
            sweepable(&found(&[1, 2, 3, 4, 5], 10), 5, false),
            Err(Refusal::NotAMinority {
                unrecorded: 5,
                members: 10
            })
        );
        assert_eq!(
            sweepable(&found(&[1, 2, 3, 4], 10), 6, false).map(<[_]>::len),
            Ok(4)
        );
    }

    /// **Whole records take a majority, and still nothing without records**:
    /// eight of ten members unrecorded go once the pass left a record for
    /// every file it walked; with no record at all they stay.
    #[test]
    fn whole_records_take_a_majority() {
        let majority = found(&[1, 2, 3, 4, 5, 6, 7, 8], 10);
        assert_eq!(sweepable(&majority, 2, true).map(<[_]>::len), Ok(8));
        assert_eq!(
            sweepable(&majority, 0, true),
            Err(Refusal::NoRecords { unrecorded: 8 })
        );
    }

    /// **The records are whole only after a complete pass with no backlog**:
    /// no pass yet, a failed file, an abandoned pass, or work still waiting
    /// each says no.
    #[test]
    fn records_are_whole_only_after_a_complete_pass() {
        let report = |n_failed, aborted| IngestReport {
            n_units: 10,
            n_failed,
            aborted,
            failures: Vec::new(),
        };
        assert!(records_whole(Some(&report(0, false)), true));
        assert!(!records_whole(None, true));
        assert!(!records_whole(Some(&report(1, false)), true));
        assert!(!records_whole(Some(&report(0, true)), true));
        assert!(!records_whole(Some(&report(0, false)), false));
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
            sealed_by: 0,
            groups: None,
            headers: None,
        }
    }

    /// **With no member declared, the sweep releases nothing**, records or
    /// not: an empty knowledge base, or one whose records alone have arrived.
    #[test]
    fn a_knowledge_base_with_no_member_streams_releases_nothing() {
        let conversation = Conversation::new();
        assert_eq!(sweep(&conversation, now_ms(), false), Ok(0));
        let r = record("candle/a.rs", "aa", 2);
        records::put(&conversation, &r).unwrap();
        assert_eq!(sweep(&conversation, now_ms(), true), Ok(0));
        assert!(conversation
            .read()
            .recorded_section_streams()
            .contains(&section_stream_id(r.chunks[0].member.address)));
    }
}
