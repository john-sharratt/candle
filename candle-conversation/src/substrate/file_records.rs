//! The knowledge base's file records, read straight from the objects the
//! substrate holds them as (`docs/provenance_system_collection.md` §12 D1).
//!
//! Every projection reads every record — the files splice indexes them, the
//! held sections walk them — so they are read in place: no copy of an object,
//! and none of its blob ([`FileRecord::from_object`]).

use super::*;
use crate::files::{FileRecord, FILES_PREFIX};

impl Substrate {
    /// Every live file record, in key order.
    pub(crate) fn file_records(&self) -> Vec<FileRecord> {
        self.live_under(FILES_PREFIX)
            .filter_map(|(_, obj)| FileRecord::from_object(obj))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::{ChunkRecord, FileUnit, LineSpan, MemberRef};
    use crate::persistence::content_hash::ContentHash;
    use crate::persistence::record::CustomObjectPayload;
    use crate::persistence::streams::ContentAddress;

    fn record(path: &str) -> FileRecord {
        FileRecord {
            content_key: format!("v1:{path}@b"),
            path: path.into(),
            blob: "b".into(),
            unit: FileUnit::File,
            lines: 10,
            lang: "rs".into(),
            branches: vec![],
            chunks: vec![ChunkRecord {
                lines: LineSpan { first: 1, last: 10 },
                member: MemberRef {
                    address: ContentAddress {
                        prefix_hash: ContentHash::ZERO,
                        section_hash: ContentHash::ZERO,
                    },
                    tokens: 100,
                },
            }],
        }
    }

    /// **The records read in place are the ones a copy of every object
    /// gave**, in key order: live records under the prefix, never a ceased
    /// one, a foreign key, or a blob that is no record.
    #[test]
    fn records_read_in_place_are_the_copies_records() {
        let mut sub = Substrate::new();
        for path in ["candle/b.rs", "candle/a.rs", "candle/c.rs"] {
            sub.apply_custom_object(record(path).to_object(), RecordIdentity::NONE);
        }
        sub.apply_custom_object(
            CustomObjectPayload::ceased("files/candle/c.rs@b"),
            RecordIdentity::NONE,
        );
        sub.apply_custom_object(
            record("x").to_object_under("journal/x"),
            RecordIdentity::NONE,
        );
        let mut broken = record("candle/d.rs").to_object();
        broken.blob = serde_json::json!({ "path": "candle/d.rs" });
        sub.apply_custom_object(broken, RecordIdentity::NONE);

        let copied: Vec<FileRecord> = sub
            .custom_objects_under(FILES_PREFIX)
            .into_iter()
            .filter_map(|(obj, _)| FileRecord::from_object(&obj))
            .collect();
        assert_eq!(sub.file_records(), copied);
        assert_eq!(
            sub.file_records()
                .iter()
                .map(|r| r.path.as_str())
                .collect::<Vec<_>>(),
            vec!["candle/a.rs", "candle/b.rs"]
        );
    }

    /// `cargo test --release -p candle-conversation --lib file_records_bench
    /// -- --ignored --nocapture`: the knowledge base's records read in place,
    /// against every object copied and each blob copied again to read it — the
    /// read every projection made before. 9,000 files, BlackWorld's ~8,900.
    #[test]
    #[ignore = "a timing, not a check"]
    fn file_records_bench() {
        use std::time::Instant;
        let mut sub = Substrate::new();
        for i in 0..9_000 {
            let mut r = record(&format!("candle/crate{}/src/file{i}.rs", i % 40));
            r.chunks = (0..3)
                .map(|c| ChunkRecord {
                    lines: LineSpan {
                        first: c * 100 + 1,
                        last: c * 100 + 100,
                    },
                    ..r.chunks[0]
                })
                .collect();
            sub.apply_custom_object(r.to_object(), RecordIdentity::NONE);
        }
        let copied = || -> Vec<FileRecord> {
            sub.custom_objects_under(FILES_PREFIX)
                .into_iter()
                .filter_map(|(obj, _)| serde_json::from_value(obj.blob.clone()).ok())
                .collect()
        };
        let time = |f: &dyn Fn() -> Vec<FileRecord>| {
            let t = Instant::now();
            for _ in 0..5 {
                assert_eq!(f().len(), 9_000);
            }
            t.elapsed().as_secs_f64() * 1000.0 / 5.0
        };
        let before = time(&copied);
        let after = time(&|| sub.file_records());
        println!("9000 records: copied {before:.2} ms, in place {after:.2} ms");
    }

    impl FileRecord {
        /// This record's object stored under `key` instead of its own.
        fn to_object_under(&self, key: &str) -> CustomObjectPayload {
            CustomObjectPayload {
                key: key.into(),
                ..self.to_object()
            }
        }
    }
}
