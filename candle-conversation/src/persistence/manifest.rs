//! The in-RAM manifest — the singleton index a walk reconstructs.
//!
//! The manifest resolves the live state of the log under
//! **last-writer-wins**: ingesting records in append order, a later
//! record for the same key simply overwrites an earlier one. It
//! indexes the latest singleton records; per-entity state (streams,
//! chunks, labels, tree metadata, …) lives on the
//! [`crate::substrate::Substrate`], populated by the same walker pass.
//!
//! All structured metadata payloads in this module are encoded as
//! UTF-8 JSON via serde, with `#[serde(default)]` on every field so
//! older writers can omit fields and newer writers can add new ones
//! without breaking either side. This is the field-level forward
//! compatibility lever; the type-level lever lives in `record.rs`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::log_file::LogSource;
use super::record::{RecordHeader, RecordType};
use super::segment::{SegmentId, FIRST_SEGMENT};
use super::walker::{self, WalkEntry, WalkOutcome};
use super::{PersistenceError, Result};
#[cfg(test)]
use crate::substrate::Substrate;

/// Location of a whole record in the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordLoc {
    /// Which segment file physically holds this record. Reads route to it.
    pub segment: SegmentId,
    pub offset: u64,
    pub payload_len: u64,
    /// Padded on-disk size of the record (header + payload + sector
    /// padding). Captured at write time and at walk-time; with the
    /// NDJSON header framing the padded size depends on the header's
    /// serialized length and can't be recomputed from `payload_len`
    /// alone. Always populated — load-bearing for the batched cold-read
    /// path (one read per stripe, sized exactly from the index).
    pub record_size: u64,
}

/// Location and shape of one chunk record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkLoc {
    /// Which segment file physically holds this record. Reads route to it.
    pub segment: SegmentId,
    pub offset: u64,
    pub payload_len: u64,
    /// Padded on-disk size of the record — see [`RecordLoc::record_size`].
    pub record_size: u64,
    pub token_count: u64,
    pub format: u8,
}

/// The singleton-record index of one log.
///
/// The manifest carries only the singleton fields below. Per-entity
/// state (chunks, tokens locations, signatures locations, stream
/// decls, labels, conv states, tree metadata, debug ids) lives on the
/// [`crate::substrate::Substrate`] directly; the walker dispatches
/// each record through [`crate::substrate::Substrate::apply_walker_entry`]
/// during the same recovery pass that populates these singletons.
/// Compaction bounds the live log to the working set, which bounds
/// reload wall-clock. This is the "atomic per-record entries + walk
/// to reconstruct" pattern.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Manifest {
    /// Latest `ModelKey` record.
    pub model_key: Option<RecordLoc>,
    /// Latest `Template` record.
    pub template: Option<RecordLoc>,
    /// Latest `Tokenizer` record.
    pub tokenizer: Option<RecordLoc>,
}

/// Per-timeline conversation metadata persisted in `RecordType::Label`.
/// `conv_id` is the client-supplied identifier (e.g. the frontend's
/// `Date.now()` string) used as the sidebar's stable id; `label` is
/// the human-readable title, possibly empty during the brief window
/// between first-submit and titler-completion.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvMeta {
    #[serde(default)]
    pub conv_id: String,
    #[serde(default)]
    pub label: String,
    /// Free-form per-conversation key/value metadata. Persisted in the
    /// Label record (forward-compatible: old logs decode to an empty map).
    /// Used as a content-addressed cache index — e.g. zend's `code_read`
    /// and `repo_map` ingests tag each conversation with `kind`, `path`,
    /// `content_sha256`, etc., then skip rebuilding any unit whose hash is
    /// already present after substrate load. Searchable by (key, value)
    /// via `Substrate::timelines_with_metadata`.
    #[serde(default)]
    pub custom: BTreeMap<String, String>,
}

/// A conversation's state, persisted whole in `RecordType::ConvState`.
///
/// Every record carries the complete state, never a delta, so the newest
/// record for a timeline is the whole truth and replay is last-writer-wins.
/// The record's header carries the timeline id as its `stream_id`, so the
/// accounting sees each new record supersede the last the way it does for
/// `Npc` and `Snapshot`; compaction and maintenance re-emit the live state
/// in full from the substrate. Fields added here slot in alongside —
/// `#[serde(default)]` covers both omit-on-write and ignore-on-read.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvState {
    /// Hidden from the sidebar without losing the conversation.
    #[serde(default)]
    pub archived: bool,
    /// The branch this conversation works on in each repository, keyed by
    /// the repository's workspace name — its own line of work, whatever the
    /// developer has checked out.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub branches: BTreeMap<String, String>,
    /// When the conversation was last used, as a rank: stamped from the
    /// substrate's activity counter on every use, so a higher value was used
    /// more recently. `0` for a conversation not used since the rank was
    /// kept. A rank, not a clock — the substrate has no time.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub active: u64,
}

fn is_zero(v: &u64) -> bool {
    *v == 0
}

impl ConvState {
    /// Whether this is the state an untouched conversation has, which needs
    /// no record.
    pub fn is_default(&self) -> bool {
        *self == ConvState::default()
    }
}

/// Wire-format `Label` payload: `{timeline_id, conv_id, label}`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct LabelPayload {
    #[serde(default)]
    timeline_id: u64,
    #[serde(default)]
    conv_id: String,
    #[serde(default)]
    label: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    custom: BTreeMap<String, String>,
}

/// Wire-format `ConvState` payload: `{timeline_id, archived, branches}`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct ConvStatePayload {
    #[serde(default)]
    timeline_id: u64,
    #[serde(flatten)]
    state: ConvState,
}

impl Manifest {
    /// An empty manifest.
    pub fn new() -> Manifest {
        Manifest::default()
    }

    /// Apply one walked record, last-writer-wins.  The manifest only
    /// tracks the singleton record types — every per-entity record
    /// (`StreamDecl`, `Chunk`, `Tokens`, `Commit`,
    /// `Label`, `ConvState`, `TreeMetadata`, `DebugId`) is handled by
    /// the walker's per-record sink, which dispatches into the
    /// substrate via
    /// [`crate::substrate::Substrate::apply_walker_entry`].
    pub fn ingest(&mut self, entry: &WalkEntry) -> Result<()> {
        self.ingest_located(
            &entry.record.header,
            entry.segment,
            entry.offset,
            entry.size,
        )
    }

    /// [`Self::ingest`] without a [`WalkEntry`] — the header and its location are
    /// the whole input.
    ///
    /// The walk path has a `WalkEntry` in hand already and calls `ingest`. The
    /// WRITE path does not: it was building one solely to satisfy that signature,
    /// and the `Record` it needed carries an owned payload, so every appended
    /// record cloned its own payload here and dropped it unread. That is a full
    /// copy per record — and the records include multi-MB snapshots — for a
    /// function that only ever reads the header.
    pub fn ingest_located(
        &mut self,
        header: &RecordHeader,
        segment: SegmentId,
        offset: u64,
        size: u64,
    ) -> Result<()> {
        let h = header;
        let loc = RecordLoc {
            // The segment the walk stamped on this entry — which physical
            // file holds the record (§5.1). A read of this singleton routes
            // there.
            segment,
            offset,
            payload_len: h.payload_len,
            record_size: size,
        };
        match h.record_type {
            RecordType::ModelKey => self.model_key = Some(loc),
            RecordType::Template => self.template = Some(loc),
            RecordType::Tokenizer => self.tokenizer = Some(loc),
            // Per-entity records flow to the substrate via the walker
            // sink — see `Substrate::apply_walker_entry`.  They never
            // enter the manifest.
            RecordType::StreamDecl
            | RecordType::Chunk
            | RecordType::Tokens
            | RecordType::Commit
            | RecordType::Label
            | RecordType::ConvState
            | RecordType::TreeMetadata
            | RecordType::DebugId
            | RecordType::Tombstone
            | RecordType::SectionTombstone
            | RecordType::Distilled
            | RecordType::TurnCoupling
            | RecordType::ProjectionEvents
            | RecordType::TurnIndexPage
            // NPCs belong to whoever holds the registry — `npcd` — not to the
            // manifest's singleton hints. They reach it through the same walker
            // sink every other per-entity record uses.
            | RecordType::Npc
            // A conversation's file events are located by the persistence
            // layer's `VfsIndex`.
            | RecordType::VfsEvent
            | RecordType::VfsTombstone
            // Blobs are located by the persistence layer's `BlobIndex`.
            | RecordType::Blob
            | RecordType::WideQSig
            | RecordType::DedupCodes
            | RecordType::Snapshot
            | RecordType::BranchCheckpoint
            | RecordType::CustomObject
            | RecordType::Deleted
            | RecordType::Replica
            | RecordType::Rebase
            | RecordType::HeaderIndex
            | RecordType::Unknown => {}
        }
        Ok(())
    }

    /// Build a manifest + populated substrate by walking the log from
    /// `start`.  Test helper for callers that need to assert on
    /// per-entity state — production reload goes through
    /// `SubstratePersistence::open_in_with_substrate` which uses the
    /// same walker pass.
    #[cfg(test)]
    pub fn build_with_substrate(
        src: &mut dyn LogSource,
        start: u64,
    ) -> Result<(Manifest, Substrate, WalkOutcome)> {
        let mut manifest = Manifest::new();
        let mut substrate = Substrate::new();
        let mut err: Option<PersistenceError> = None;
        let outcome = walker::walk(src, FIRST_SEGMENT, start, |entry| {
            if err.is_none() {
                if let Err(e) = manifest.ingest(entry) {
                    err = Some(e);
                }
            }
            substrate.apply_walker_entry(entry);
        })?;
        if let Some(e) = err {
            return Err(e);
        }
        Ok((manifest, substrate, outcome))
    }

    /// Build a manifest by walking the log from `start`.
    pub fn build_from_walk(src: &mut dyn LogSource, start: u64) -> Result<(Manifest, WalkOutcome)> {
        let mut manifest = Manifest::new();
        let mut err: Option<PersistenceError> = None;
        let outcome = walker::walk(src, FIRST_SEGMENT, start, |entry| {
            if err.is_none() {
                if let Err(e) = manifest.ingest(entry) {
                    err = Some(e);
                }
            }
        })?;
        if let Some(e) = err {
            return Err(e);
        }
        Ok((manifest, outcome))
    }
}

/// Encode a `Label` record's payload — JSON.
pub fn encode_label_payload(
    timeline_id: u64,
    conv_id: &str,
    label: &str,
    custom: &BTreeMap<String, String>,
) -> Vec<u8> {
    let p = LabelPayload {
        timeline_id,
        conv_id: conv_id.to_string(),
        label: label.to_string(),
        custom: custom.clone(),
    };
    serde_json::to_vec(&p).expect("Label payload JSON encoding is infallible")
}

/// Decode a `Label` record's payload — see [`encode_label_payload`].
/// Returns `(timeline_id, ConvMeta)`.
pub fn decode_label_payload(payload: &[u8]) -> Result<(u64, ConvMeta)> {
    let p: LabelPayload = serde_json::from_slice(payload)
        .map_err(|e| PersistenceError::Corrupt(format!("Label payload JSON decode: {e}")))?;
    Ok((
        p.timeline_id,
        ConvMeta {
            conv_id: p.conv_id,
            label: p.label,
            custom: p.custom,
        },
    ))
}

/// Encode a `ConvState` record's payload — JSON.
pub fn encode_conv_state_payload(timeline_id: u64, state: &ConvState) -> Vec<u8> {
    let p = ConvStatePayload {
        timeline_id,
        state: state.clone(),
    };
    serde_json::to_vec(&p).expect("ConvState payload JSON encoding is infallible")
}

/// Decode a `ConvState` record's payload — see [`encode_conv_state_payload`].
/// Returns `(timeline_id, ConvState)`. Unknown JSON keys are ignored
/// so a future flag (`pinned`, `unread`, …) doesn't fail-load on an
/// older daemon — that's the field-level forward-compat property.
pub fn decode_conv_state_payload(payload: &[u8]) -> Result<(u64, ConvState)> {
    let p: ConvStatePayload = serde_json::from_slice(payload)
        .map_err(|e| PersistenceError::Corrupt(format!("ConvState payload JSON decode: {e}")))?;
    Ok((p.timeline_id, p.state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::log_file::{MemLog, SUPERBLOCK_SIZE};
    use crate::persistence::record::{encode_record, RecordHeader};
    use crate::persistence::streams::{ContentAddress, SectionDecl, StreamDecl, StreamId};
    use crate::projection::{GroupId, LayerId, TimelineId};

    fn record(rt: RecordType, stream_id: u64, chunk_index: u64, payload: &[u8]) -> Vec<u8> {
        encode_record(
            &RecordHeader {
                record_type: rt,
                format: 0,
                payload_len: payload.len() as u64,
                crc: 0, // overwritten by encode_record
                stream_id,
                chunk_index,
                token_count: if rt == RecordType::Chunk { 32 } else { 0 },
                ..RecordHeader::NONE
            },
            payload,
        )
    }

    #[test]
    fn manifest_indexes_a_walk() {
        let decl = StreamDecl::PromptSection(SectionDecl {
            address: ContentAddress::default(),
            debug_name: "sec".to_string(),
        });
        let mut blob = Vec::new();
        blob.extend_from_slice(&record(RecordType::ModelKey, 0, 0, b"model-v1"));
        blob.extend_from_slice(&record(RecordType::StreamDecl, 7, 0, &decl.encode()));
        blob.extend_from_slice(&record(RecordType::Chunk, 7, 0, b"chunk0"));
        blob.extend_from_slice(&record(RecordType::Chunk, 7, 1, b"chunk1"));
        blob.extend_from_slice(&record(RecordType::Commit, 7, 1, b""));
        let mut mem = MemLog::with_records(&blob);

        let (manifest, substrate, outcome) =
            Manifest::build_with_substrate(&mut mem, SUPERBLOCK_SIZE).unwrap();
        assert!(!outcome.torn);
        assert!(manifest.model_key.is_some());
        let s = substrate.stream_of(StreamId(7)).unwrap();
        assert_eq!(s.chunks.len(), 2);
        assert_eq!(s.committed_through, Some(1));
        assert_eq!(s.decl, Some(decl));
        assert_eq!(substrate.live_chunk_count(), 2);
    }

    #[test]
    fn last_writer_wins_supersedes_a_chunk() {
        let mut blob = Vec::new();
        blob.extend_from_slice(&record(RecordType::Chunk, 1, 0, b"twenty-token-partial"));
        blob.extend_from_slice(&record(RecordType::Chunk, 1, 0, b"sealed-final-version"));
        let mut mem = MemLog::with_records(&blob);

        let (_, substrate, _) = Manifest::build_with_substrate(&mut mem, SUPERBLOCK_SIZE).unwrap();
        let loc = substrate.stream_of(StreamId(1)).unwrap().chunks[&0];
        // The winner is the second (later) record — at the higher offset.
        assert_eq!(loc.payload_len, "sealed-final-version".len() as u64);
        assert!(loc.offset > SUPERBLOCK_SIZE);
    }

    #[test]
    fn latest_singleton_wins() {
        let mut blob = Vec::new();
        blob.extend_from_slice(&record(RecordType::ModelKey, 0, 0, b"v1"));
        blob.extend_from_slice(&record(RecordType::ModelKey, 0, 0, b"v2-newer"));
        let mut mem = MemLog::with_records(&blob);
        let (manifest, _) = Manifest::build_from_walk(&mut mem, SUPERBLOCK_SIZE).unwrap();
        assert_eq!(
            manifest.model_key.unwrap().payload_len,
            "v2-newer".len() as u64
        );
    }

    fn state(archived: bool, branches: &[(&str, &str)]) -> ConvState {
        ConvState {
            archived,
            branches: branches
                .iter()
                .map(|(r, b)| (r.to_string(), b.to_string()))
                .collect(),
            active: 0,
        }
    }

    /// **The last-use rank is carried in the same bytes**, after the branches,
    /// and a record written before it existed reads as never used.
    #[test]
    fn conv_state_payload_carries_the_last_use_rank() {
        let used = ConvState {
            active: 17,
            ..state(false, &[("candle", "main")])
        };
        let bytes = encode_conv_state_payload(9, &used);
        assert_eq!(
            bytes,
            br#"{"timeline_id":9,"archived":false,"branches":{"candle":"main"},"active":17}"#
        );
        assert_eq!(decode_conv_state_payload(&bytes).unwrap(), (9, used));
        assert_eq!(
            decode_conv_state_payload(br#"{"timeline_id":9,"archived":false}"#)
                .unwrap()
                .1
                .active,
            0
        );
    }

    /// **The `ConvState` payload is exactly these bytes**, and decodes back
    /// to the state it was made from. An empty branch map is left out.
    #[test]
    fn conv_state_payload_is_exactly_these_bytes() {
        let full = state(true, &[("candle", "main"), ("battle-cities", "master")]);
        let bytes = encode_conv_state_payload(42, &full);
        assert_eq!(
            bytes,
            br#"{"timeline_id":42,"archived":true,"branches":{"battle-cities":"master","candle":"main"}}"#
        );
        assert_eq!(decode_conv_state_payload(&bytes).unwrap(), (42, full));

        let bare = encode_conv_state_payload(7, &ConvState::default());
        assert_eq!(bare, br#"{"timeline_id":7,"archived":false}"#);
        assert_eq!(
            decode_conv_state_payload(&bare).unwrap(),
            (7, ConvState::default())
        );
        // A record written before `branches` existed reads as no branches.
        assert_eq!(
            decode_conv_state_payload(br#"{"timeline_id":7,"archived":true}"#).unwrap(),
            (7, state(true, &[]))
        );
    }

    /// **A record that carried file changes reads as its flag and branches**
    /// — a conversation's files are events of their own now
    /// (`docs/zend_vfs_events.md`), and the old key is ignored.
    #[test]
    fn a_conv_state_with_files_reads_without_them() {
        let bytes = br#"{"timeline_id":3,"archived":false,"branches":{"candle":"main"},"files":{"candle":{"a.txt":{"deltas":[],"size":null}}}}"#;
        assert_eq!(
            decode_conv_state_payload(bytes).unwrap(),
            (3, state(false, &[("candle", "main")]))
        );
    }

    /// Multiple `ConvState` records for the same timeline collapse to the
    /// latest one — last-writer-wins on the WHOLE state, so a branch the
    /// newest record does not name is gone, not merged back from an older
    /// record.
    #[test]
    fn conv_state_last_writer_wins_in_manifest() {
        let mut blob = Vec::new();
        for s in [
            state(true, &[("candle", "old"), ("mind", "main")]),
            state(false, &[]),
            state(true, &[("candle", "zen/work")]),
        ] {
            blob.extend_from_slice(&record(
                RecordType::ConvState,
                99,
                0,
                &encode_conv_state_payload(99, &s),
            ));
        }
        let mut mem = MemLog::with_records(&blob);
        let (_, mut substrate, _) =
            Manifest::build_with_substrate(&mut mem, SUPERBLOCK_SIZE).unwrap();
        // Timeline 99 isn't registered during the walk; the three
        // ConvState records are stashed pending registration.  Drain
        // them by registering the timeline, then verify the
        // last-writer-wins state lands on the TimelineEntry.
        let tl = TimelineId::from_raw(99).unwrap();
        substrate.register_timeline(tl, LayerId::for_test(1), GroupId::for_test(1));
        assert_eq!(
            substrate.conv_state(tl),
            Some(state(true, &[("candle", "zen/work")])),
            "the last ConvState must win whole after registration drains the stash"
        );
    }

    /// A `Tombstone` record in the redo log must propagate
    /// to the substrate via the walker, regardless of whether it
    /// arrives before or after the matching TurnDecls.
    #[test]
    fn timeline_tombstone_walker_replay_applies_to_substrate() {
        use crate::persistence::record::TombstonePayload;

        let mut blob = Vec::new();
        blob.extend_from_slice(&record(
            RecordType::Tombstone,
            0,
            0,
            &TombstonePayload {
                timeline_id: 77,
                turn_index: None,
                turn_writer: 0,
                reason: None,
            }
            .encode(),
        ));
        let mut mem = MemLog::with_records(&blob);
        let (_, substrate, _) = Manifest::build_with_substrate(&mut mem, SUPERBLOCK_SIZE).unwrap();
        let tl = TimelineId::from_raw(77).unwrap();
        // Pending until register_timeline drains, but `is_tombstoned`
        // sees the pending entry immediately.
        assert!(substrate.is_tombstoned(tl));
    }

    /// A future-version writer adds a JSON field we don't model. The
    /// older reader must ignore it and decode the rest normally —
    /// the field-level forward-compatibility property.
    #[test]
    fn conv_state_payload_ignores_unknown_fields() {
        let payload =
            br#"{"timeline_id":12,"archived":true,"pinned":true,"reminder":"someday"}"#.to_vec();
        let (tl, st) = decode_conv_state_payload(&payload).unwrap();
        assert_eq!(tl, 12);
        assert!(st.archived);
    }

    /// An older writer omitted a field (`archived` not present). The
    /// newer reader must use the default rather than fail.
    #[test]
    fn conv_state_payload_defaults_missing_fields() {
        let payload = br#"{"timeline_id":5}"#.to_vec();
        let (tl, st) = decode_conv_state_payload(&payload).unwrap();
        assert_eq!(tl, 5);
        assert!(!st.archived, "missing archived must default to false");
    }

    /// Same forward-compat properties for the Label payload.
    #[test]
    fn label_payload_ignores_unknown_fields() {
        let payload =
            br#"{"timeline_id":3,"conv_id":"abc","label":"My chat","future_field":"x"}"#.to_vec();
        let (tl, meta) = decode_label_payload(&payload).unwrap();
        assert_eq!(tl, 3);
        assert_eq!(meta.conv_id, "abc");
        assert_eq!(meta.label, "My chat");
    }

    #[test]
    fn label_payload_defaults_missing_fields() {
        // No conv_id, no label.
        let payload = br#"{"timeline_id":9}"#.to_vec();
        let (tl, meta) = decode_label_payload(&payload).unwrap();
        assert_eq!(tl, 9);
        assert!(meta.conv_id.is_empty());
        assert!(meta.label.is_empty());
        assert!(
            meta.custom.is_empty(),
            "missing custom must default to empty"
        );
    }

    /// The `custom` key/value bag round-trips through encode → decode.
    #[test]
    fn label_payload_round_trips_custom_metadata() {
        let mut custom = BTreeMap::new();
        custom.insert("kind".to_string(), "code_read".to_string());
        custom.insert("path".to_string(), "src/auth/handler.rs".to_string());
        custom.insert("content_sha256".to_string(), "deadbeef".to_string());
        let bytes = encode_label_payload(7, "cid", "Label", &custom);
        let (tl, meta) = decode_label_payload(&bytes).unwrap();
        assert_eq!(tl, 7);
        assert_eq!(meta.conv_id, "cid");
        assert_eq!(meta.label, "Label");
        assert_eq!(meta.custom, custom);
    }

    /// A Label written by an older binary (no `custom` field at all)
    /// decodes to an empty bag rather than failing — forward compat.
    #[test]
    fn label_payload_without_custom_decodes_empty() {
        let payload = br#"{"timeline_id":4,"conv_id":"c","label":"L"}"#.to_vec();
        let (_, meta) = decode_label_payload(&payload).unwrap();
        assert!(meta.custom.is_empty());
    }

    /// An empty `custom` is omitted from the wire form (skip_serializing_if)
    /// so existing logs/readers are byte-compatible when no metadata is set.
    #[test]
    fn label_payload_omits_empty_custom() {
        let bytes = encode_label_payload(1, "c", "L", &BTreeMap::new());
        let s = String::from_utf8(bytes).unwrap();
        assert!(
            !s.contains("custom"),
            "empty custom must not be serialized: {s}"
        );
    }
}
