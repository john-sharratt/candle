//! A knowledge-base member's write order: chunks, then signatures, then the
//! `Commit`, so a stop at any point leaves either no selectable section or a
//! whole one.
//!
//! A member is found by its signatures and read through its stored K/V. Its
//! seal holds the signatures here rather than writing them, and the persistence
//! pass writes them once the member's chunks are appended
//! ([`Conversation::persist_section_chunks`]). The log is a prefix of what was
//! appended, so a stop leaves one of:
//!
//! - **no signatures** — nothing selects the stream, and with no `Commit` no
//!   restore accepts it, so the member's next seal fills it under the same
//!   address;
//! - **chunks and signatures, no `Commit`** — the signatures cover chunks that
//!   are all there; no restore accepts the stream, and the next seal writes it
//!   again;
//! - **the whole section.**
//!
//! Written at seal time, the signatures reached the log ahead of the chunks,
//! and a stop between the two left a section every nearby question shortlisted
//! and none could read.
//!
//! A read-only substrate makes nothing durable, so its members' signatures are
//! held in memory at the seal, as its other values are.

use std::sync::{Mutex, MutexGuard, PoisonError};

use super::*;
use crate::provenance::dedup_codes::SealedCodes;

/// A sealed member's encoded signatures, and the dedup codes its seal named
/// them by (`docs/gallery_dedup.md` §2.2), written after them.
type Held = (Vec<u8>, Option<SealedCodes>);

/// The encoded signatures of sealed members whose chunks the persistence pass
/// has not yet written, by stream.
#[derive(Default)]
pub(super) struct HeldSectionSigs(Mutex<HashMap<StreamId, Held>>);

impl HeldSectionSigs {
    fn map(&self) -> MutexGuard<'_, HashMap<StreamId, Held>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Hold `stream`'s signatures; a later seal of the stream replaces an
    /// earlier one's.
    fn hold(&self, stream: StreamId, held: Held) {
        self.map().insert(stream, held);
    }

    /// Take `stream`'s held signatures to write them.
    fn take(&self, stream: StreamId) -> Option<Held> {
        self.map().remove(&stream)
    }

    /// Hold again signatures whose write failed, unless a later seal of the
    /// stream has held its own meanwhile.
    fn restore(&self, stream: StreamId, held: Held) {
        self.map().entry(stream).or_insert(held);
    }

    /// Whether `stream` has signatures held.
    fn holds(&self, stream: StreamId) -> bool {
        self.map().contains_key(&stream)
    }
}

impl Conversation {
    /// Keep a sealed member's encoded signatures, and the dedup codes its seal
    /// named them by, until its chunks are written:
    /// [`Self::persist_section_chunks`] writes them between the chunks and the
    /// `Commit`. Until then no scan sees the member.
    pub fn hold_section_sigs(
        &self,
        stream_id: StreamId,
        payload: Vec<u8>,
        codes: Option<SealedCodes>,
    ) {
        if self.read_only {
            let identity = self.minter.mint_for(RecordType::WideQSig, stream_id.0);
            self.update(|s| s.apply_wide_q_sigs(stream_id, payload.clone(), identity));
            if let Some(codes) = codes {
                let id = self.minter.mint_for(RecordType::DedupCodes, stream_id.0);
                self.update(|s| s.apply_dedup_codes(stream_id, codes.payload_for(identity), id));
            }
            return;
        }
        self.held_section_sigs.hold(stream_id, (payload, codes));
    }

    /// Whether a sealed member's signatures still wait on its chunks.
    pub fn section_sigs_held(&self, stream_id: StreamId) -> bool {
        self.held_section_sigs.holds(stream_id)
    }

    /// Write a sealed section to the log in the order that makes it whole or
    /// absent: its chunks, then the signatures its seal held, then the `Commit`
    /// through its last chunk. Returns the per-layer references to install as
    /// its cold copy — empty on a read-only substrate, which writes nothing.
    ///
    /// On an error nothing is committed and the signatures are held again, so
    /// the next pass writes the section again from its chunks.
    pub fn persist_section_chunks(
        &self,
        stream_id: StreamId,
        grid: &TurnChunkGrid,
    ) -> candle::Result<Vec<StoredSequence>> {
        let stored = self.persist_turn_chunks_capture(stream_id, grid)?;
        if stored.is_empty() {
            return Ok(stored);
        }
        self.write_held_section_sigs(stream_id)?;
        let total_chunks: usize = stored.iter().map(|s| s.chunks.len()).sum();
        let through = (total_chunks.max(1) - 1) as u64;
        self.commit_stream_through(stream_id, through)?;
        Ok(stored)
    }

    /// Append `stream_id`'s held signatures and record where they are. The
    /// identity is minted here, at the append, so a record held back for its
    /// chunks holds back no other record's replication.
    fn write_held_section_sigs(&self, stream_id: StreamId) -> candle::Result<()> {
        let Some((payload, codes)) = self.held_section_sigs.take(stream_id) else {
            return Ok(());
        };
        let identity = self.minter.mint_for(RecordType::WideQSig, stream_id.0);
        let written = self.persistence.call(|p| {
            let at = p.append_wide_q_sigs(stream_id, &payload, identity);
            if at.is_err() {
                p.mark_unwritten(identity);
            }
            at
        });
        match written {
            Ok(loc) => {
                self.update(|s| s.apply_wide_q_sigs_loc(stream_id, loc, identity));
                // The codes follow the window they name, under its identity;
                // one that never lands leaves the readers naming the member.
                if let Some(codes) = codes {
                    self.persist_dedup_codes(stream_id, codes.payload_for(identity));
                }
                Ok(())
            }
            Err(e) => {
                self.held_section_sigs.restore(stream_id, (payload, codes));
                Err(candle::Error::Msg(format!(
                    "persist section signatures: {e}"
                )))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::files::{ChunkRecord, FileRecord, FileUnit, LineSpan, MemberRef};
    use crate::persistence::content_hash::ContentHash;
    use crate::persistence::record::ChunkPayload;
    use crate::persistence::resume::ChunkImage;
    use crate::persistence::Admit;
    use crate::provenance::sig_v2::fixtures::{history, record};

    fn tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "candle-conv-section-sigs-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn open(dir: &Path) -> Conversation {
        Conversation::from_shared(SharedSubstrate::open_in(dir, Admit::Unbound).unwrap())
    }

    fn address() -> ContentAddress {
        ContentAddress {
            prefix_hash: ContentHash { lo: 0x21, hi: 0x22 },
            section_hash: ContentHash { lo: 0x23, hi: 0x24 },
        }
    }

    const NAME: &str = "shared/files/candle/src/lib.rs#1-40";

    fn chunk(seed: u8, token_count: u16) -> ChunkImage {
        let kv_bytes: Vec<u8> = (0..64u32).map(|i| (i as u8) ^ seed).collect();
        ChunkImage {
            token_count,
            golden: candle::fletcher::fletcher32(&kv_bytes),
            payload: ChunkPayload {
                offset: 0,
                k_formats: vec![4, 4, 4, 4],
                v_formats: vec![5, 5, 5, 5],
                k_pal: vec![seed; 3],
                v_pal: vec![seed ^ 0xFF; 3],
                k_scale: vec![seed as f32, seed as f32 + 0.5],
                v_scale: vec![seed as f32 - 0.25],
                kv_bytes,
            },
        }
    }

    /// Two layers of one chunk of 3 tokens — the member's whole K/V.
    fn grid() -> TurnChunkGrid {
        TurnChunkGrid::new(vec![vec![chunk(1, 3)], vec![chunk(2, 3)]])
    }

    /// A signature window over the member's 3 tokens.
    fn sigs() -> Vec<u8> {
        history(&[record(1), record(2), record(3)])
    }

    /// The seal of a member: declared, tokens queued, signatures held.
    fn seal(conv: &Conversation) -> StreamId {
        let stream = conv.declare_section_stream(address(), NAME).unwrap();
        conv.enqueue_tokens(stream, vec![7, 8, 9]);
        conv.hold_section_sigs(stream, sigs(), None);
        stream
    }

    /// **A seal stopped before its chunks leaves nothing selectable.** The
    /// declaration and tokens reach the log; the signatures, held for the
    /// chunks, do not, so after a restart the stream has no window, no chunk
    /// and no commit — no scan shortlists it and no restore accepts it.
    #[test]
    fn a_seal_stopped_before_its_chunks_leaves_no_signatures() {
        let dir = tmp_dir("stopped");
        let stream = {
            let conv = open(&dir);
            let stream = seal(&conv);
            assert!(conv.section_sigs_held(stream));
            assert!(
                conv.read().wide_sig_window(stream).is_none(),
                "held signatures are seen by no scan"
            );
            conv.flush_writer();
            stream
        };

        let reopened = open(&dir);
        let view = reopened.read();
        let s = view.stream_of(stream).expect("the declaration landed");
        assert!(matches!(s.decl, Some(StreamDecl::PromptSection(_))));
        assert!(s.tokens.is_some());
        assert!(s.wide_q_sigs.is_none());
        assert!(s.chunks.is_empty());
        assert_eq!(s.committed_through, None);
        assert!(view.wide_sig_window(stream).is_none());
        drop(view);
        assert!(!reopened.section_stream_is_persisted(stream));
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **The persistence pass writes chunks, then signatures, then the
    /// commit**, read back from the records' own stamps, and the member
    /// reloads whole: readable, and restorable.
    #[test]
    fn a_member_is_written_chunks_then_signatures_then_commit() {
        let dir = tmp_dir("ordered");
        let stream = {
            let conv = open(&dir);
            let stream = seal(&conv);
            let stored = conv.persist_section_chunks(stream, &grid()).unwrap();
            assert_eq!(stored.len(), 2);
            assert!(!conv.section_sigs_held(stream));
            assert!(conv.read().readable_sig_window(stream).is_some());
            conv.flush_writer();
            stream
        };

        let reopened = open(&dir);
        let view = reopened.read();
        let s = view.stream_of(stream).unwrap();
        let last_chunk = s.ids.chunks.values().map(|id| id.oseq).max().unwrap();
        assert_eq!(s.ids.chunks.len(), 2);
        assert!(
            last_chunk < s.ids.wide_q_sigs.oseq,
            "signatures after chunks"
        );
        assert!(s.ids.wide_q_sigs.oseq < s.ids.commit.oseq, "commit last");
        assert_eq!(s.committed_through, Some(1));
        assert_eq!(view.readable_sig_window(stream).unwrap().len(), 3);
        assert_eq!(
            &view.stream_wide_q_sigs(stream).unwrap().unwrap()[..],
            &sigs()[..]
        );
        drop(view);
        assert!(reopened.section_stream_is_persisted(stream));
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **A member's dedup codes follow its signatures into the log, naming
    /// them.** Sealed with codes 5, 6 and 7 under codebook 0xB00C, the member
    /// is written and reopened: its window reads those codes back under that
    /// codebook — from the log, by the window record they name — and none
    /// under another. A member sealed without codes reads none.
    #[test]
    fn a_members_codes_follow_its_signatures_and_name_them() {
        let dir = tmp_dir("codes");
        let codes = SealedCodes {
            book: 0xB00C,
            codes: vec![5, 6, 7],
        };
        let stream = {
            let conv = open(&dir);
            let stream = conv.declare_section_stream(address(), NAME).unwrap();
            conv.enqueue_tokens(stream, vec![7, 8, 9]);
            conv.hold_section_sigs(stream, sigs(), Some(codes.clone()));
            conv.persist_section_chunks(stream, &grid()).unwrap();
            assert_eq!(
                conv.read()
                    .wide_sig_window(stream)
                    .unwrap()
                    .codes_under(0xB00C),
                Some(vec![5, 6, 7]),
                "held until the append settles them"
            );
            conv.flush_writer();
            stream
        };

        let reopened = open(&dir);
        let view = reopened.read();
        let window = view.wide_sig_window(stream).unwrap();
        assert_eq!(window.codes_under(0xB00C), Some(vec![5, 6, 7]));
        assert_eq!(window.codes_under(0xB00D), None, "another codebook's");
        let s = view.stream_of(stream).unwrap();
        assert!(
            s.ids.wide_q_sigs.oseq < s.ids.dedup_codes.oseq,
            "codes after the window"
        );
        drop(view);
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);

        let dir = tmp_dir("no-codes");
        let conv = open(&dir);
        let stream = seal(&conv);
        conv.persist_section_chunks(stream, &grid()).unwrap();
        assert_eq!(
            conv.read()
                .wide_sig_window(stream)
                .unwrap()
                .codes_under(0xB00C),
            None
        );
        drop(conv);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **A window written again leaves its old codes stale.** A member sealed
    /// with codes and then sealed again without them holds a new window
    /// record; the codes still name the first, so they read as none.
    #[test]
    fn a_rewritten_window_leaves_its_codes_stale() {
        let dir = tmp_dir("stale");
        let conv = open(&dir);
        let stream = conv.declare_section_stream(address(), NAME).unwrap();
        conv.enqueue_tokens(stream, vec![7, 8, 9]);
        let codes = SealedCodes {
            book: 1,
            codes: vec![1, 2, 3],
        };
        conv.hold_section_sigs(stream, sigs(), Some(codes));
        conv.persist_section_chunks(stream, &grid()).unwrap();
        assert!(conv
            .read()
            .wide_sig_window(stream)
            .unwrap()
            .codes_under(1)
            .is_some());
        conv.hold_section_sigs(stream, sigs(), None);
        conv.persist_section_chunks(stream, &grid()).unwrap();
        assert_eq!(
            conv.read().wide_sig_window(stream).unwrap().codes_under(1),
            None
        );
        drop(conv);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **A member sealed again after its generation is retired is read by the
    /// scan again.** Retired, it has no window; declared, sealed and written
    /// again, its window is the new seal's, in this process and in the next.
    #[test]
    fn a_retired_member_sealed_again_is_scanned_again() {
        let dir = tmp_dir("resealed");
        let stream = {
            let conv = open(&dir);
            let stream = seal(&conv);
            conv.persist_section_chunks(stream, &grid()).unwrap();
            assert_eq!(conv.read().wide_sig_window(stream).unwrap().len(), 3);

            conv.retire_section_generation(stream, "test").unwrap();
            assert!(conv.read().wide_sig_window(stream).is_none());

            assert_eq!(seal(&conv), stream);
            conv.persist_section_chunks(stream, &grid()).unwrap();
            assert_eq!(conv.read().readable_sig_window(stream).unwrap().len(), 3);
            conv.flush_writer();
            stream
        };
        let reopened = open(&dir);
        assert_eq!(
            reopened.read().readable_sig_window(stream).unwrap().len(),
            3
        );
        assert!(reopened.section_stream_is_persisted(stream));
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **As above, for a member an earlier process sealed**: the generation
    /// retired is one read back from the log.
    #[test]
    fn a_reloaded_member_retired_and_sealed_again_is_scanned_again() {
        let dir = tmp_dir("reloaded-resealed");
        let stream = {
            let conv = open(&dir);
            let stream = seal(&conv);
            conv.persist_section_chunks(stream, &grid()).unwrap();
            conv.flush_writer();
            stream
        };
        {
            let conv = open(&dir);
            assert!(conv.section_stream_is_persisted(stream));
            conv.retire_section_generation(stream, "test").unwrap();
            assert!(!conv.section_stream_is_persisted(stream));
            assert_eq!(seal(&conv), stream);
            conv.persist_section_chunks(stream, &grid()).unwrap();
            assert_eq!(conv.read().readable_sig_window(stream).unwrap().len(), 3);
            conv.flush_writer();
        }
        let reopened = open(&dir);
        assert!(reopened.section_stream_is_persisted(stream));
        assert_eq!(
            reopened.read().readable_sig_window(stream).unwrap().len(),
            3
        );
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Write the record of the one file whose one member is [`address`]'s.
    fn record_the_file(conv: &Conversation) {
        let record = FileRecord {
            content_key: "v1:candle/src/lib.rs@b".into(),
            path: "candle/src/lib.rs".into(),
            blob: "b".into(),
            unit: FileUnit::File,
            lines: 40,
            lang: "rs".into(),
            branches: vec![],
            chunks: vec![ChunkRecord {
                lines: LineSpan { first: 1, last: 40 },
                member: MemberRef {
                    address: address(),
                    tokens: 3,
                },
            }],
            sealed_by: 0,
            groups: None,
            headers: None,
        };
        conv.update(|s| s.apply_custom_object(record.to_object(), RecordIdentity::NONE));
    }

    /// **A retire decided before a re-seal leaves the re-seal searched.** The
    /// caller read the member's generation, the member was retired and sealed
    /// again, and the caller then retires what it read: the selection pool
    /// holds the member still, here and after a restart.
    #[test]
    fn a_stale_retire_leaves_the_resealed_member_searched() {
        let dir = tmp_dir("stale-retire");
        let searched = |conv: &Conversation| -> Vec<StreamId> {
            conv.kb_pool(None).turns.iter().map(|t| t.sid).collect()
        };
        let stream = {
            let conv = open(&dir);
            let stream = seal(&conv);
            conv.persist_section_chunks(stream, &grid()).unwrap();
            record_the_file(&conv);
            assert_eq!(searched(&conv), vec![stream]);
            let seen = conv.read().section_generations(stream);
            assert_eq!(seen.len(), 1);

            assert_eq!(
                conv.retire_section_generation(stream, "resealed").unwrap(),
                1
            );
            assert_eq!(searched(&conv), Vec::<StreamId>::new());
            seal(&conv);
            conv.persist_section_chunks(stream, &grid()).unwrap();

            assert_eq!(
                conv.retire_section_generations(stream, &seen, "stale")
                    .unwrap(),
                0
            );
            assert_eq!(searched(&conv), vec![stream]);
            conv.flush_writer();
            stream
        };
        let reopened = open(&dir);
        assert!(reopened.section_stream_is_persisted(stream));
        record_the_file(&reopened);
        assert_eq!(searched(&reopened), vec![stream]);
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **The held map keeps a later seal's signatures over a failed write's.**
    #[test]
    fn a_failed_write_does_not_displace_a_later_seal() {
        let held = HeldSectionSigs::default();
        let s = StreamId(5);
        held.hold(s, (vec![1], None));
        let taken = held.take(s).unwrap();
        assert_eq!(taken, (vec![1], None));
        assert!(!held.holds(s));
        held.hold(s, (vec![2], None));
        held.restore(s, taken);
        assert_eq!(held.take(s), Some((vec![2], None)));
        held.restore(s, (vec![3], None));
        assert_eq!(held.take(s), Some((vec![3], None)));
        assert_eq!(held.take(s), None);
    }
}
