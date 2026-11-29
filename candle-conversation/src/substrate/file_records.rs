//! The knowledge base's file records, decoded once as the substrate takes the
//! objects they are stored as (`docs/provenance_system_collection.md` §12 D1).
//!
//! Every projection reads every record — the files splice indexes them, the
//! held sections walk them, the kinds' scans assemble them — so each is
//! decoded when its object is taken and read from there: one decode per
//! write, none per reading.

use super::*;
use crate::files::FILES_PREFIX;

impl Substrate {
    /// Every live file record, in key order.
    pub(crate) fn file_records(&self) -> Vec<Arc<FileRecord>> {
        self.file_records.values().cloned().collect()
    }

    /// Every live file record whose object key starts with `prefix`, in key
    /// order: a range of the held records.
    pub fn file_records_under(&self, prefix: &str) -> Vec<Arc<FileRecord>> {
        self.file_records
            .range(prefix.to_string()..)
            .take_while(|(k, _)| k.starts_with(prefix))
            .map(|(_, r)| Arc::clone(r))
            .collect()
    }

    /// Hold `obj`'s record, decoded, when it is a live file record under
    /// [`FILES_PREFIX`]; drop the one held under its key when it is not — a
    /// ceased object, or a blob that is no record.
    pub(super) fn index_file_record(&mut self, obj: &CustomObjectPayload) {
        if !obj.key.starts_with(FILES_PREFIX) {
            return;
        }
        match FileRecord::from_object(obj) {
            Some(record) => {
                self.file_records.insert(obj.key.clone(), Arc::new(record));
            }
            None => {
                self.file_records.remove(&obj.key);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::{ChunkRecord, FileUnit, LineSpan, MemberRef};
    use crate::persistence::content_hash::ContentHash;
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

    fn stamp(hlc: u64) -> RecordIdentity {
        RecordIdentity {
            origin: 7,
            oseq: hlc,
            gen: 0,
            epoch: 0,
            hlc,
        }
    }

    /// Every live record under the prefix, decoded from a copy of every
    /// object — the read every projection made before the records were held.
    fn copied(sub: &Substrate) -> Vec<FileRecord> {
        sub.custom_objects_under(FILES_PREFIX)
            .into_iter()
            .filter_map(|(obj, _)| FileRecord::from_object(&obj))
            .collect()
    }

    fn held(sub: &Substrate) -> Vec<FileRecord> {
        sub.file_records().iter().map(|r| (**r).clone()).collect()
    }

    /// **The records held are the ones a copy of every object gave**, in key
    /// order, through every way an object changes: a write, a newer write, an
    /// older one the stamps refuse, a ceased key, a blob that is no record, a
    /// foreign key, a ceased key a compaction let go, and that key written
    /// again.
    #[test]
    fn records_held_are_the_copies_records() {
        let mut sub = Substrate::new();
        for (i, path) in ["candle/b.rs", "candle/a.rs", "candle/c.rs", "candle/e.rs"]
            .into_iter()
            .enumerate()
        {
            sub.apply_custom_object(record(path).to_object(), stamp(i as u64 + 1));
        }
        assert_eq!(held(&sub), copied(&sub));

        let mut newer = record("candle/a.rs");
        newer.lines = 20;
        sub.apply_custom_object(newer.to_object(), stamp(10));
        let mut older = record("candle/b.rs");
        older.lines = 30;
        sub.apply_custom_object(older.to_object(), stamp(0));
        sub.apply_custom_object(
            CustomObjectPayload::ceased("files/candle/c.rs@b"),
            stamp(11),
        );
        sub.apply_custom_object(record("x").to_object_under("journal/x"), stamp(12));
        let mut broken = record("candle/d.rs").to_object();
        broken.blob = serde_json::json!({ "path": "candle/d.rs" });
        sub.apply_custom_object(broken, stamp(13));
        let mut broken_later = record("candle/e.rs").to_object();
        broken_later.blob = serde_json::json!([1, 2]);
        sub.apply_custom_object(broken_later, stamp(14));
        assert_eq!(held(&sub), copied(&sub));
        assert_eq!(
            held(&sub)
                .iter()
                .map(|r| (r.path.as_str(), r.lines))
                .collect::<Vec<_>>(),
            vec![("candle/a.rs", 20), ("candle/b.rs", 10)]
        );

        let mut expired = Expired::default();
        expired
            .keys
            .insert(CustomObjectPayload::stream_id_for("files/candle/c.rs@b"));
        sub.forget_expired_tombstones(&expired);
        assert_eq!(held(&sub), copied(&sub));
        sub.apply_custom_object(record("candle/c.rs").to_object(), stamp(15));
        assert_eq!(held(&sub), copied(&sub));
        assert_eq!(held(&sub).len(), 3);
    }

    /// **A prefix reads the records a copy of its objects gave**, in key
    /// order: a folder and below, a path whatever its blob, never a sibling
    /// that only starts with the same name, nor a ceased key.
    #[test]
    fn records_under_a_prefix_are_the_copies_records() {
        let mut sub = Substrate::new();
        let paths = [
            "candle/src/a.rs",
            "candle/src/",
            "candle-extra/b.rs",
            "candle/",
            "candle/src/b.rs",
        ];
        for (i, path) in paths.into_iter().enumerate() {
            sub.apply_custom_object(record(path).to_object(), stamp(i as u64 + 1));
        }
        let mut other_blob = record("candle/src/a.rs");
        other_blob.blob = "c".into();
        other_blob.content_key = "v1:candle/src/a.rs@c".into();
        sub.apply_custom_object(other_blob.to_object(), stamp(10));
        sub.apply_custom_object(
            CustomObjectPayload::ceased("files/candle/src/b.rs@b"),
            stamp(11),
        );
        for prefix in [
            "files/",
            "files/candle/",
            "files/candle/src/",
            "files/candle/src/a.rs@",
            "files/candle-extra/",
            "files/none/",
            "",
        ] {
            let copied: Vec<FileRecord> = sub
                .custom_objects_under(prefix)
                .into_iter()
                .filter_map(|(obj, _)| FileRecord::from_object(&obj))
                .collect();
            let held: Vec<FileRecord> = sub
                .file_records_under(prefix)
                .iter()
                .map(|r| (**r).clone())
                .collect();
            assert_eq!(held, copied, "{prefix:?}");
        }
        assert_eq!(sub.file_records_under("files/candle/src/a.rs@").len(), 2);
        assert_eq!(sub.file_records_under("files/candle/").len(), 4);
    }

    /// **A version keeps the records it was taken with**: a write to a later
    /// version changes nothing an earlier one reads.
    #[test]
    fn an_earlier_version_keeps_its_records() {
        let mut sub = Substrate::new();
        sub.apply_custom_object(record("candle/a.rs").to_object(), stamp(1));
        let earlier = sub.clone();
        let mut newer = record("candle/a.rs");
        newer.lines = 20;
        sub.apply_custom_object(newer.to_object(), stamp(2));
        assert_eq!(earlier.file_records()[0].lines, 10);
        assert_eq!(sub.file_records()[0].lines, 20);
    }

    /// `cargo test --release -p candle-conversation --lib file_records_bench
    /// -- --ignored --nocapture`: the knowledge base's records as held, against
    /// every object copied and each blob copied again to decode it — the read
    /// every projection made before. 9,000 files, BlackWorld's ~8,900.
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
        let copied = || -> usize {
            sub.custom_objects_under(FILES_PREFIX)
                .into_iter()
                .filter_map(|(obj, _)| serde_json::from_value::<FileRecord>(obj.blob.clone()).ok())
                .count()
        };
        let time = |f: &dyn Fn() -> usize| {
            let t = Instant::now();
            for _ in 0..5 {
                assert_eq!(f(), 9_000);
            }
            t.elapsed().as_secs_f64() * 1000.0 / 5.0
        };
        let before = time(&copied);
        let after = time(&|| sub.file_records().len());
        // What a host that wants the records to own pays: each held one
        // copied out.
        let owned = time(&|| {
            sub.file_records_under(FILES_PREFIX)
                .into_iter()
                .map(Arc::unwrap_or_clone)
                .count()
        });
        println!(
            "9000 records: copied {before:.2} ms, held {after:.3} ms, held then owned {owned:.2} ms"
        );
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
