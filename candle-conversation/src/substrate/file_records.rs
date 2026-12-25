//! The knowledge base's file records, decoded once as the substrate takes the
//! objects they are stored as (`docs/provenance_system_collection.md` §12 D1).
//!
//! Every projection reads every record — the files splice indexes them, the
//! held sections walk them, the kinds' scans assemble them — so each is
//! decoded when its object is taken and read from there: one decode per
//! write, none per reading.

use super::*;
use crate::files::{is_member_stream_name, SectionKey, FILES_PREFIX};
use crate::persistence::content_hash::section_stream_id;
use crate::persistence::identity::wall_ms;

/// What [`Substrate::unrecorded_member_streams`] found.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct UnrecordedMembers {
    /// The member streams no live record names, declared before the cutoff,
    /// by id.
    pub streams: Vec<StreamId>,
    /// Every member stream declared, recorded or not.
    pub members: usize,
}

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

    /// The streams of every live record's members: the knowledge base's
    /// sections as its records name them. A stream sealed for a version whose
    /// record was retired, or at addresses its record no longer names, is
    /// not among them.
    pub fn recorded_section_streams(&self) -> HashSet<StreamId> {
        self.file_records
            .values()
            .flat_map(|r| r.chunks.iter().map(|c| section_stream_id(c.member.address)))
            .collect()
    }

    /// The knowledge base's member streams no live record names
    /// ([`Self::recorded_section_streams`]), of those declared before
    /// `declared_before_ms` (wall-clock milliseconds) — what the sweep of
    /// `docs/provenance_system_collection.md` D18 releases — beside how many
    /// member streams are declared in all. A member is sealed before its record
    /// is written, and another member's seal arrives here before its record
    /// does, so a stream declared since `declared_before_ms` is never one.
    pub fn unrecorded_member_streams(&self, declared_before_ms: u64) -> UnrecordedMembers {
        let recorded = self.recorded_section_streams();
        let mut found = UnrecordedMembers::default();
        for (sid, e) in self.all_streams() {
            let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
                continue;
            };
            if !is_member_stream_name(&d.debug_name) {
                continue;
            }
            found.members += 1;
            if !recorded.contains(&sid) && wall_ms(e.ids.decl.hlc) < declared_before_ms {
                found.streams.push(sid);
            }
        }
        found.streams.sort_unstable_by_key(|s| s.0);
        found
    }

    /// The section `key` names: the record holding it and its place there —
    /// of every record holding it, the one whose object key sorts last, and
    /// within it the last chunk, as an index collected over the records in key
    /// order kept.
    pub(crate) fn file_section(&self, key: SectionKey) -> Option<(Arc<FileRecord>, usize)> {
        self.file_section_last
            .get(&key)
            .map(|(r, i)| (Arc::clone(r), *i))
    }

    /// [`Self::file_section`] among the records `keep` accepts: of those
    /// holding `key`, the one whose object key sorts last.
    pub(crate) fn file_section_where(
        &self,
        key: SectionKey,
        keep: impl Fn(&FileRecord, usize) -> bool,
    ) -> Option<(Arc<FileRecord>, usize)> {
        // The last holder first: nearly every section has no other.
        let (r, i) = self.file_section_last.get(&key)?;
        if keep(r, *i) {
            return Some((Arc::clone(r), *i));
        }
        self.file_sections
            .get(&key)?
            .values()
            .rev()
            .find(|(r, i)| keep(r, *i))
            .map(|(r, i)| (Arc::clone(r), *i))
    }

    /// Hold `obj`'s record, decoded, when it is a live file record under
    /// [`FILES_PREFIX`], with its sections; drop the one held under its key
    /// when it is not — a ceased object, or a blob that is no record.
    pub(super) fn index_file_record(&mut self, obj: &CustomObjectPayload) {
        if !obj.key.starts_with(FILES_PREFIX) {
            return;
        }
        self.drop_file_record(&obj.key);
        if let Some(record) = FileRecord::from_object(obj) {
            let record = Arc::new(record);
            for i in 0..record.chunks.len() {
                let section = record.section_key(i);
                self.file_sections
                    .entry(section)
                    .or_default()
                    .insert(obj.key.clone(), (Arc::clone(&record), i));
                self.settle_file_section(section);
            }
            self.file_records.insert(obj.key.clone(), record);
        }
    }

    /// `section`'s last holder, kept beside its holders for
    /// [`Self::file_section`] to read in one look.
    fn settle_file_section(&mut self, section: SectionKey) {
        match self
            .file_sections
            .get(&section)
            .and_then(|of| of.values().next_back().cloned())
        {
            Some(last) => {
                self.file_section_last.insert(section, last);
            }
            None => {
                self.file_section_last.remove(&section);
            }
        }
    }

    /// Drop the record held under object key `key`, with its sections.
    pub(super) fn drop_file_record(&mut self, key: &str) {
        let Some(record) = self.file_records.remove(key) else {
            return;
        };
        for i in 0..record.chunks.len() {
            let section = record.section_key(i);
            if let Some(of) = self.file_sections.get_mut(&section) {
                of.remove(key);
                if of.is_empty() {
                    self.file_sections.remove(&section);
                }
            }
            self.settle_file_section(section);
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
            sealed_by: 0,
            groups: None,
            headers: None,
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
    /// object: the reference the held records are checked against.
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

    /// Every section of the copied records, by key, as the files splice
    /// indexed them: collected over the records in key order, so the last
    /// record — and in it the last chunk — holding a key is the one kept.
    fn copied_index(sub: &Substrate) -> HashMap<SectionKey, (FileRecord, usize)> {
        copied(sub)
            .into_iter()
            .flat_map(|r| {
                (0..r.chunks.len())
                    .map(|i| (r.section_key(i), (r.clone(), i)))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn assert_sections_as_copied(sub: &Substrate, also: &[SectionKey]) {
        let index = copied_index(sub);
        for (&key, (record, i)) in &index {
            let (held, at) = sub.file_section(key).expect("a copied section is held");
            assert_eq!((&*held, at), (record, *i));
        }
        for &key in also {
            assert_eq!(
                sub.file_section(key).map(|(r, i)| ((*r).clone(), i)),
                index.get(&key).cloned()
            );
        }
    }

    /// **A section is found as the copied records' index found it**, through
    /// every way the records change: written, two records holding the same
    /// sections under different object keys (the later key's kept), the later
    /// one rewritten to other lines, ceased, made undecodable, forgotten by a
    /// compaction, and written again; a section no record holds is none.
    #[test]
    fn sections_are_found_as_the_copies_index_found_them() {
        let mut sub = Substrate::new();
        let mut two = record("candle/b.rs");
        two.chunks.push(ChunkRecord {
            lines: LineSpan {
                first: 11,
                last: 20,
            },
            ..two.chunks[0]
        });
        sub.apply_custom_object(record("candle/a.rs").to_object(), stamp(1));
        sub.apply_custom_object(two.to_object(), stamp(2));
        let twin_key = "files/candle/zz.rs@b";
        sub.apply_custom_object(two.to_object_under(twin_key), stamp(3));
        let gone = SectionKey(0x1234);
        let a0 = record("candle/a.rs").section_key(0);
        let b0 = two.section_key(0);
        let b1 = two.section_key(1);
        let probe = [gone, a0, b0, b1];
        assert_sections_as_copied(&sub, &probe);

        let mut moved = two.clone();
        moved.chunks[1].lines = LineSpan {
            first: 11,
            last: 30,
        };
        sub.apply_custom_object(moved.to_object_under(twin_key), stamp(4));
        assert_sections_as_copied(&sub, &probe);
        sub.apply_custom_object(CustomObjectPayload::ceased(twin_key), stamp(5));
        assert_sections_as_copied(&sub, &probe);
        let mut broken = two.to_object();
        broken.blob = serde_json::json!({ "path": "candle/b.rs" });
        sub.apply_custom_object(broken, stamp(6));
        assert_sections_as_copied(&sub, &probe);
        assert!(sub.file_section(b0).is_none());

        let mut expired = Expired::default();
        expired
            .keys
            .insert(CustomObjectPayload::stream_id_for(twin_key));
        sub.forget_expired_tombstones(&expired);
        assert_sections_as_copied(&sub, &probe);
        sub.apply_custom_object(two.to_object_under(twin_key), stamp(7));
        assert_sections_as_copied(&sub, &probe);
        assert!(sub.file_sections.get(&gone).is_none());
    }

    /// **A section is the last holder `keep` accepts**: the twin under the
    /// later key while it is accepted, the earlier record when it is not.
    #[test]
    fn a_section_is_the_last_holder_accepted() {
        let mut sub = Substrate::new();
        sub.apply_custom_object(record("candle/a.rs").to_object(), stamp(1));
        sub.apply_custom_object(
            record("candle/a.rs").to_object_under("files/candle/zz.rs@b"),
            stamp(2),
        );
        let key = record("candle/a.rs").section_key(0);
        let lines = |sub: &Substrate, keep: &dyn Fn(&FileRecord) -> bool| {
            sub.file_section_where(key, |r, _| keep(r))
                .map(|(r, _)| r.lines)
        };
        assert_eq!(lines(&sub, &|_| true), Some(10));
        let mut later = record("candle/a.rs");
        later.lines = 99;
        sub.apply_custom_object(later.to_object_under("files/candle/zz.rs@b"), stamp(3));
        assert_eq!(lines(&sub, &|_| true), Some(99));
        assert_eq!(lines(&sub, &|r| r.lines != 99), Some(10));
        assert_eq!(lines(&sub, &|_| false), None);
    }

    /// `path`'s record at `blob`, its one member at `section`.
    fn versioned(path: &str, blob: &str, section: u64) -> FileRecord {
        let mut r = record(path);
        r.blob = blob.into();
        r.content_key = format!("v1:{path}@{blob}");
        r.chunks[0].member.address.section_hash = ContentHash { lo: section, hi: 0 };
        r
    }

    fn stream_of(r: &FileRecord) -> StreamId {
        section_stream_id(r.chunks[0].member.address)
    }

    /// **The recorded streams are the live records' members**: a version
    /// whose record is retired leaves them, the version that replaced it and
    /// another file's stay, and a record rewritten at other addresses names
    /// only its new member.
    #[test]
    fn recorded_streams_are_the_live_records_members() {
        let mut sub = Substrate::new();
        let old = versioned("candle/a.rs", "aa", 1);
        let new = versioned("candle/a.rs", "bb", 2);
        let other = versioned("candle/b.rs", "cc", 3);
        for (i, r) in [&old, &new, &other].into_iter().enumerate() {
            sub.apply_custom_object(r.to_object(), stamp(i as u64 + 1));
        }
        assert_eq!(
            sub.recorded_section_streams(),
            HashSet::from([stream_of(&old), stream_of(&new), stream_of(&other)])
        );

        sub.apply_custom_object(CustomObjectPayload::ceased(old.object_key()), stamp(4));
        let moved = versioned("candle/b.rs", "cc", 4);
        sub.apply_custom_object(moved.to_object(), stamp(5));
        assert_eq!(
            sub.recorded_section_streams(),
            HashSet::from([stream_of(&new), stream_of(&moved)])
        );
    }

    /// Declare section `stream` under `debug_name` at wall-clock `ms`.
    fn declare_at(sub: &mut Substrate, stream: StreamId, debug_name: &str, ms: u64) {
        use crate::persistence::streams::SectionDecl;
        sub.apply_stream_decl(
            stream,
            StreamDecl::PromptSection(SectionDecl {
                address: ContentAddress::default(),
                debug_name: debug_name.to_string(),
            }),
            stamp(ms << 16),
        );
    }

    /// **The sweep's streams are the members no live record names, declared
    /// before the cutoff**: a recorded member stays, as does one declared
    /// since (a seal whose record is still to come) and a stream that is no
    /// member; a retired one is not found again.
    #[test]
    fn unrecorded_members_are_the_old_members_no_record_names() {
        let mut sub = Substrate::new();
        let live = versioned("candle/a.rs", "bb", 2);
        sub.apply_custom_object(live.to_object(), stamp(1));
        let old = StreamId(901);
        let sealing = StreamId(902);
        declare_at(
            &mut sub,
            stream_of(&live),
            "shared/files/candle/a.rs@bb#1-10",
            1_000,
        );
        declare_at(&mut sub, old, "shared/files/candle/a.rs@aa#1-10", 1_000);
        declare_at(&mut sub, sealing, "shared/files/candle/a.rs@cc#1-10", 5_000);
        declare_at(&mut sub, StreamId(903), "shared/journal/1", 1_000);
        assert_eq!(
            sub.unrecorded_member_streams(2_000),
            UnrecordedMembers {
                streams: vec![old],
                members: 3,
            }
        );
        assert_eq!(
            sub.unrecorded_member_streams(6_000).streams,
            vec![old, sealing],
            "past its seal, an unrecorded stream is one"
        );

        sub.retire_section_generation(old);
        assert_eq!(
            sub.unrecorded_member_streams(2_000),
            UnrecordedMembers {
                streams: vec![],
                members: 2,
            }
        );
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
    /// every object copied and each blob copied again to decode it. 9,000
    /// files, BlackWorld's ~8,900.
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
        // The files splice's sections: every section indexed from the held
        // records on each call, against 9,300 sections looked up where they
        // are held — a kind's ranked members and the placed range.
        let keys: Vec<SectionKey> = sub
            .file_records()
            .iter()
            .flat_map(|r| r.section_keys())
            .take(9_300)
            .collect();
        let time_ms = |f: &dyn Fn() -> usize, want: usize| {
            let t = Instant::now();
            for _ in 0..5 {
                assert_eq!(f(), want);
            }
            t.elapsed().as_secs_f64() * 1000.0 / 5.0
        };
        let indexed = time_ms(
            &|| {
                let all = sub.file_records();
                let index: HashMap<SectionKey, (&FileRecord, usize)> = all
                    .iter()
                    .flat_map(|r| (0..r.chunks.len()).map(move |i| (r.section_key(i), (&**r, i))))
                    .collect();
                keys.iter().filter(|k| index.contains_key(k)).count()
            },
            9_300,
        );
        let looked_up = time_ms(
            &|| {
                keys.iter()
                    .filter(|&&k| sub.file_section(k).is_some())
                    .count()
            },
            9_300,
        );
        println!("9300 sections: indexed {indexed:.2} ms, looked up {looked_up:.2} ms");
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
