//! A file of the knowledge base as the substrate records it: a custom object
//! under `files/{path}@{blob}`, naming the file and every member it was sealed
//! as (`docs/provenance_system_collection.md` §12 D1, D15).
//!
//! The record names members by their content address, never by a section id:
//! ids are this process's, handed out when a member is sealed or restored, so
//! a record read back after a restart or arriving from another member resolves
//! its members by address.

use serde::{Deserialize, Serialize};

use super::groups::SectionGroups;
use super::key::{FileKey, LineSpan, SectionKey};
use crate::persistence::record::CustomObjectPayload;
use crate::persistence::streams::ContentAddress;

/// Where every file record's key starts.
pub const FILES_PREFIX: &str = "files/";

/// What a record describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileUnit {
    /// A file's text.
    File,
    /// A folder's listing.
    Folder,
}

/// A member a record names: where it is sealed, and its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemberRef {
    pub address: ContentAddress,
    pub tokens: u32,
}

/// One chunk of the file and the member it is sealed as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRecord {
    pub lines: LineSpan,
    pub member: MemberRef,
}

/// The header a section opens on (`docs/section_scaffold.md` §3): the leading
/// tokens of its member, read live when the section is placed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectionHeader {
    /// The tokens the header takes at the member's start.
    pub tokens: u32,
    /// What the model wrote of the section, which the header says; empty for
    /// a section short enough to say it itself.
    pub summary: String,
}

/// A file of the knowledge base.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRecord {
    /// `v{N}:{path}@{blob}`, whose digest is the file's [`FileKey`].
    pub content_key: String,
    /// The workspace path, repository first.
    pub path: String,
    /// The git blob the text was read from (a folder: its listing's hash).
    pub blob: String,
    pub unit: FileUnit,
    /// The file's line count.
    pub lines: u32,
    /// The language its extension names (`rs`, `md`, …).
    pub lang: String,
    /// The branches the blob was read on.
    pub branches: Vec<String>,
    /// The sections in line order, each sealed behind the ones before it.
    pub chunks: Vec<ChunkRecord>,
    /// The build count of the member that sealed the sections, 0 when not
    /// known. During a rollout two builds can seal the knowledge base behind
    /// different prompts, so a member running an older build than the one
    /// that wrote a record restores the record's sections as they stand
    /// instead of sealing its own (`docs/provenance_system_collection.md` §12
    /// D15).
    #[serde(default)]
    pub sealed_by: u32,
    /// The parts of the file that span more than one section, which promote
    /// together (`docs/placed_section_layout.md` §3.5c); `None` for a record
    /// written before ingest computed them, until the branch pass reads the
    /// file again and writes them in (`zend::code_read::group_records`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub groups: Option<SectionGroups>,
    /// Each section's header, in the order of [`Self::chunks`]; `None` for a
    /// folder's listing, whose sections open on none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headers: Option<Vec<SectionHeader>>,
}

impl FileRecord {
    /// The tokens section `i`'s header takes at its member's start, 0 with
    /// none.
    pub fn header_tokens(&self, i: usize) -> usize {
        self.headers
            .as_ref()
            .and_then(|h| h.get(i))
            .map_or(0, |h| h.tokens as usize)
    }

    /// The file's key.
    pub fn key(&self) -> FileKey {
        FileKey::of(&self.content_key)
    }

    /// The key of section `i` (`docs/placed_section_layout.md` §3.5c).
    pub fn section_key(&self, i: usize) -> SectionKey {
        SectionKey::of(&self.content_key, self.chunks[i].lines)
    }

    /// Every section's key, in line order.
    pub fn section_keys(&self) -> Vec<SectionKey> {
        (0..self.chunks.len())
            .map(|i| self.section_key(i))
            .collect()
    }

    /// The custom-object key the record is stored under.
    pub fn object_key(&self) -> String {
        object_key(&self.path, &self.blob)
    }

    /// The record as the custom object that stores it.
    pub fn to_object(&self) -> CustomObjectPayload {
        CustomObjectPayload::new(
            self.object_key(),
            serde_json::to_value(self).expect("a file record serializes"),
        )
    }

    /// The record a custom object stores, or `None` for one that is not a
    /// live file record. Read from the stored blob in place: every projection
    /// reads every record of the knowledge base, and copying each blob first
    /// copied the whole knowledge base's JSON per read.
    pub fn from_object(obj: &CustomObjectPayload) -> Option<FileRecord> {
        if obj.ceased || !obj.key.starts_with(FILES_PREFIX) {
            return None;
        }
        FileRecord::deserialize(&obj.blob).ok()
    }

    /// The tokens every section of the record holds.
    pub fn tokens(&self) -> u32 {
        self.chunks.iter().map(|c| c.member.tokens).sum::<u32>()
    }

    /// The sections that enter with section `i` under `cap` tokens, in line
    /// order, `i` among them ([`SectionGroups::with`]); `i` alone for a
    /// record that carries no groups.
    pub fn group_of(&self, i: usize, cap: usize) -> Vec<usize> {
        match &self.groups {
            Some(g) => {
                let tokens: Vec<usize> = self
                    .chunks
                    .iter()
                    .map(|c| c.member.tokens as usize)
                    .collect();
                g.with(i, &tokens, cap)
            }
            None => vec![i],
        }
    }

    /// Whether section `i` is its file's head, kept while any other section
    /// of the file is placed: a code file's first section, when the file has
    /// more than one.
    pub fn is_head(&self, i: usize) -> bool {
        i == 0 && self.chunks.len() > 1 && self.groups.as_ref().is_some_and(|g| g.head)
    }
}

/// The custom-object key of the record of `path` at `blob`.
pub fn object_key(path: &str, blob: &str) -> String {
    format!("{FILES_PREFIX}{path}@{blob}")
}

/// The prefix every record of `path` sits under, whatever its blob.
pub fn path_prefix(path: &str) -> String {
    format!("{FILES_PREFIX}{path}@")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::content_hash::ContentHash;

    fn address(lo: u64) -> ContentAddress {
        ContentAddress {
            prefix_hash: ContentHash { lo, hi: 0 },
            section_hash: ContentHash { lo: lo + 1, hi: 0 },
        }
    }

    fn member(lo: u64, tokens: u32) -> MemberRef {
        MemberRef {
            address: address(lo),
            tokens,
        }
    }

    fn record() -> FileRecord {
        FileRecord {
            content_key: "v1:candle/a.rs@ab12".into(),
            path: "candle/a.rs".into(),
            blob: "ab12".into(),
            unit: FileUnit::File,
            lines: 260,
            lang: "rs".into(),
            branches: vec!["main".into()],
            chunks: vec![
                ChunkRecord {
                    lines: LineSpan {
                        first: 1,
                        last: 200,
                    },
                    member: member(3, 2900),
                },
                ChunkRecord {
                    lines: LineSpan {
                        first: 201,
                        last: 260,
                    },
                    member: member(5, 700),
                },
            ],
            sealed_by: 6540,
            groups: Some(SectionGroups {
                head: true,
                runs: vec![],
            }),
            headers: None,
        }
    }

    /// **A file record round-trips as its custom object**, under
    /// `files/{path}@{blob}`, its JSON pinned.
    #[test]
    fn a_file_record_round_trips_as_its_custom_object() {
        let r = record();
        let obj = r.to_object();
        assert_eq!(obj.key, "files/candle/a.rs@ab12");
        let json = serde_json::to_string(&obj.blob).unwrap();
        let address = |lo: u64| serde_json::to_string(&address(lo)).unwrap();
        assert_eq!(
            json,
            format!(
                r#"{{"content_key":"v1:candle/a.rs@ab12","path":"candle/a.rs","blob":"ab12","unit":"file","lines":260,"lang":"rs","branches":["main"],"chunks":[{{"lines":{{"first":1,"last":200}},"member":{{"address":{},"tokens":2900}}}},{{"lines":{{"first":201,"last":260}},"member":{{"address":{},"tokens":700}}}}],"sealed_by":6540,"groups":{{"head":true,"runs":[]}}}}"#,
                address(3),
                address(5)
            )
        );
        assert_eq!(FileRecord::from_object(&obj), Some(r.clone()));
        assert_eq!(r.tokens(), 2900 + 700);
        assert_eq!(r.key(), FileKey::of("v1:candle/a.rs@ab12"));
        assert_eq!(
            r.section_keys(),
            vec![
                SectionKey::of("v1:candle/a.rs@ab12", r.chunks[0].lines),
                SectionKey::of("v1:candle/a.rs@ab12", r.chunks[1].lines),
            ]
        );
    }

    /// A record read from a copy of its blob, for a live object under the
    /// prefix: the reference the in-place read is checked against.
    fn read_from_a_copy(obj: &CustomObjectPayload) -> Option<FileRecord> {
        if obj.ceased || !obj.key.starts_with(FILES_PREFIX) {
            return None;
        }
        serde_json::from_value(obj.blob.clone()).ok()
    }

    /// **Read in place, a blob gives what a copy of it gave**: a record, one
    /// with a field it does not know, and blobs that are no record — a field
    /// missing, one of the wrong type, a null, an array.
    #[test]
    fn read_in_place_gives_what_a_copy_gave() {
        let r = record();
        let mut extra = r.to_object();
        extra
            .blob
            .as_object_mut()
            .unwrap()
            .insert("unknown".into(), serde_json::json!(7));
        let mut missing = r.to_object();
        missing.blob.as_object_mut().unwrap().remove("lang");
        let mut wrong = r.to_object();
        wrong.blob["lines"] = serde_json::json!("many");
        let mut null = r.to_object();
        null.blob = serde_json::Value::Null;
        let mut array = r.to_object();
        array.blob = serde_json::json!([1, 2]);
        for obj in [r.to_object(), extra, missing, wrong, null, array] {
            assert_eq!(
                FileRecord::from_object(&obj),
                read_from_a_copy(&obj),
                "{:?}",
                obj.blob
            );
        }
        assert_eq!(FileRecord::from_object(&r.to_object()), Some(r));
    }

    /// The knowledge base's size on BlackWorld (2026-11-29): ~8,900 files.
    const BENCH_RECORDS: usize = 9_000;

    /// `cargo test --release -p candle-conversation --lib read_in_place_bench
    /// -- --ignored --nocapture`: every record read in place against read
    /// from a copy, as every projection reads them.
    #[test]
    #[ignore = "a timing, not a check"]
    fn read_in_place_bench() {
        use std::time::Instant;
        let objects: Vec<CustomObjectPayload> = (0..BENCH_RECORDS)
            .map(|i| {
                let mut r = record();
                r.path = format!("candle/crate{}/src/file{i}.rs", i % 40);
                r.content_key = format!("v1:{}@ab{i}", r.path);
                r.to_object()
            })
            .collect();
        let time = |f: &dyn Fn(&CustomObjectPayload) -> Option<FileRecord>| {
            let t = Instant::now();
            let mut n = 0;
            for _ in 0..5 {
                n += objects.iter().filter_map(f).count();
            }
            assert_eq!(n, 5 * BENCH_RECORDS);
            t.elapsed().as_secs_f64() * 1000.0 / 5.0
        };
        let copy = time(&read_from_a_copy);
        let in_place = time(&FileRecord::from_object);
        println!("{BENCH_RECORDS} records: from a copy {copy:.2} ms, in place {in_place:.2} ms");
    }

    /// **A record written before builds were named reads as sealed by build
    /// 0**, which every build is newer than.
    #[test]
    fn a_record_without_its_builder_reads_as_build_zero() {
        let mut obj = record().to_object();
        obj.blob.as_object_mut().unwrap().remove("sealed_by");
        assert_eq!(FileRecord::from_object(&obj).unwrap().sealed_by, 0);
    }

    /// **A record written before groups were computed reads as carrying
    /// none**, writes no `groups` field, and each of its sections enters
    /// alone; one that carries them names its head.
    #[test]
    fn a_record_without_groups_places_each_section_alone() {
        let mut obj = record().to_object();
        obj.blob.as_object_mut().unwrap().remove("groups");
        let bare = FileRecord::from_object(&obj).unwrap();
        assert_eq!(bare.groups, None);
        assert!(!serde_json::to_string(&bare.to_object().blob)
            .unwrap()
            .contains("groups"));
        assert_eq!(bare.group_of(1, 10_000), vec![1]);
        assert!(!bare.is_head(0));
        let r = record();
        assert_eq!(r.group_of(1, 10_000), vec![0, 1]);
        assert_eq!(r.group_of(1, 3_000), vec![1], "the head does not fit");
        assert!(r.is_head(0));
        assert!(!r.is_head(1));
    }

    /// A tombstone, or another prefix's object, is no record.
    #[test]
    fn a_ceased_or_foreign_object_is_no_record() {
        assert_eq!(
            FileRecord::from_object(&CustomObjectPayload::ceased("files/candle/a.rs@ab12")),
            None
        );
        let mut obj = record().to_object();
        obj.key = "journal/x".into();
        assert_eq!(FileRecord::from_object(&obj), None);
        assert_eq!(path_prefix("candle/a.rs"), "files/candle/a.rs@");
    }

    /// **A section's header is its record's**: its tokens where the record
    /// keeps one for it, none for a record without headers or a section past
    /// them; and a record written before headers reads as one with none.
    #[test]
    fn a_sections_header_is_its_records() {
        let mut r = record();
        assert_eq!(r.header_tokens(0), 0);
        r.headers = Some(vec![SectionHeader {
            tokens: 96,
            summary: "Reads a queue.".into(),
        }]);
        assert_eq!(r.header_tokens(0), 96);
        assert_eq!(r.header_tokens(1), 0);
        let back = FileRecord::from_object(&r.to_object()).unwrap();
        assert_eq!(back, r);
        r.headers = None;
        assert!(!serde_json::to_string(&r.to_object().blob)
            .unwrap()
            .contains("headers"));
    }
}
