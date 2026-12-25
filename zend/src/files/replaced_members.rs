//! The member streams a file's new seal replaced, released as soon as its
//! record is written (`docs/provenance_system_collection.md` D18).
//!
//! A file sealed again writes a new record over the one it replaced — a new
//! version, or the same version at other addresses because what it is sealed
//! behind moved. The replaced record named member streams the new one may not.
//! The sweep (`member_sweep`) releases unnamed members only while they are a
//! minority of all members, the guard that keeps a sweep with records missing
//! from retiring the whole knowledge base (2026-11-28). After a full re-seal
//! the replaced members are the majority, so the sweep refused every pass and
//! every copy stayed live: BlackWorld held 968 GB of live records on
//! 2026-12-23, its knowledge base re-sealed over and over by two members
//! sealing it behind different prefixes.
//!
//! Here no guess is made about which members are stale. These are exactly the
//! members the records this seal replaced named, and each is released only if
//! no live record names it now, so a member two versions share stays.

use std::collections::HashSet;

use candle_conversation::files::FileRecord;
use candle_conversation::persistence::content_hash::section_stream_id;
use candle_conversation::persistence::streams::StreamId;
use candle_conversation::projection::Conversation;

/// The member streams `replaced` named that no stream of `recorded` — every
/// live record's members — is, each once, in the records' order.
pub fn released(replaced: &[FileRecord], recorded: &HashSet<StreamId>) -> Vec<StreamId> {
    let mut out: Vec<StreamId> = Vec::new();
    for record in replaced {
        for chunk in &record.chunks {
            let stream = section_stream_id(chunk.member.address);
            if !recorded.contains(&stream) && !out.contains(&stream) {
                out.push(stream);
            }
        }
    }
    out
}

/// Retire the member streams of `replaced` that no live record of
/// `conversation` names, once the record replacing them is written. How many
/// were retired.
pub fn retire(conversation: &Conversation, path: &str, replaced: &[FileRecord]) -> usize {
    let recorded = conversation.read().recorded_section_streams();
    let mut retired = 0;
    for stream in released(replaced, &recorded) {
        match conversation.retire_section_generation(stream, "replaced by the file's new seal") {
            Ok(()) => retired += 1,
            Err(e) => tracing::warn!(
                target: "zend::code_read::ingest",
                file = %path,
                stream = stream.0,
                "a replaced member was not released: {e}"
            ),
        }
    }
    retired
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use candle_conversation::files::{ChunkRecord, FileUnit, LineSpan, MemberRef};
    use candle_conversation::persistence::content_hash::ContentHash;
    use candle_conversation::persistence::streams::ContentAddress;

    use super::*;

    fn record(blob: &str, prefix: u64, sections: &[u64]) -> FileRecord {
        FileRecord {
            content_key: format!("v1:candle/a.rs@{blob}"),
            path: "candle/a.rs".into(),
            blob: blob.into(),
            unit: FileUnit::File,
            lines: 3,
            lang: "rs".into(),
            branches: vec!["main".into()],
            chunks: sections
                .iter()
                .map(|&s| ChunkRecord {
                    lines: LineSpan { first: 1, last: 3 },
                    member: MemberRef {
                        address: ContentAddress {
                            prefix_hash: ContentHash { lo: prefix, hi: 0 },
                            section_hash: ContentHash { lo: s, hi: 0 },
                        },
                        tokens: 10,
                    },
                })
                .collect(),
            sealed_by: 0,
            groups: None,
            headers: None,
        }
    }

    fn streams(r: &FileRecord) -> Vec<StreamId> {
        r.chunks
            .iter()
            .map(|c| section_stream_id(c.member.address))
            .collect()
    }

    /// **The same version sealed behind another prefix releases every member
    /// of the old seal**: the new record names none of them.
    #[test]
    fn a_reseal_behind_another_prefix_releases_the_old_members() {
        let old = record("aa", 1, &[2, 3]);
        let new = record("aa", 9, &[2, 3]);
        let recorded: HashSet<StreamId> = streams(&new).into_iter().collect();
        assert_eq!(released(from_ref(&old), &recorded), streams(&old));
    }

    /// **A member a live record still names stays**: a new version that keeps
    /// its first section releases only the second, and a member two replaced
    /// records name is released once.
    #[test]
    fn a_member_still_named_stays() {
        let old = record("aa", 1, &[2, 3]);
        let older = record("a0", 1, &[3]);
        let new = record("bb", 1, &[2, 4]);
        let recorded: HashSet<StreamId> = streams(&new).into_iter().collect();
        assert_eq!(
            released(&[old.clone(), older], &recorded),
            vec![streams(&old)[1]]
        );
        assert!(released(from_ref(&new), &recorded).is_empty());
    }
}
