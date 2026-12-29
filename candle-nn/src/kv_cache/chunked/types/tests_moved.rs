//! Tests that a piece a compaction moved leaves no decode buffer naming the
//! address it left: not a live slot's, whose entries the pass marks, and not one
//! parked between two sequences, which no pass knows of.
//!
//! The pieces are a pool's, so they move as a pass moves them. The buffer has no
//! device, so its host copy is serialised and nothing is uploaded: the tests open
//! no card.

use super::*;

use crate::kv_cache::arena_table::{ArenaLocation, N_PALETTE};
use crate::kv_cache::chunked::arena::ArenaKey;
use crate::kv_cache::chunked::compact::advance_epoch;
use crate::kv_cache::chunked::gid_pool::{ChunkGidPool, MovedPieces};
use crate::kv_cache::chunked::size_class::SizeClass;

const N_KV_HEAD: usize = 1;
const HEAD_DIM: usize = 32;

/// A pool with two arenas of bands and two of records.
struct Ground {
    pool: ChunkGidPool,
    bands: (ArenaKey, [usize; 2]),
    records: (ArenaKey, [usize; 2]),
}

impl Ground {
    fn new() -> Self {
        let pool = ChunkGidPool::new();
        let two = |key: ArenaKey| {
            let arenas = [(); 2].map(|()| {
                let a = pool.register_arena(key);
                pool.finish_creation(key, a);
                a
            });
            (key, arenas)
        };
        let bands = two(ArenaKey::new(SizeClass::at(5), ArenaLocation::Gpu));
        let records = two(ArenaKey::for_records(ArenaLocation::Gpu, 512));
        Self {
            pool,
            bands,
            records,
        }
    }

    /// Where a place stands, as a header would name it.
    fn address(place: i64) -> u64 {
        0x100_0000 + place as u64 * 0x100
    }

    /// A sealed full chunk, its bands one piece and its record another, or none.
    fn sealed(&self, record: bool) -> ChunkWindow {
        let claim = |(key, arenas): (ArenaKey, [usize; 2])| {
            self.pool.allocate_from_arena(key, arenas[0]).unwrap()
        };
        let gids = HeadGids::uniform(claim(self.bands), N_KV_HEAD);
        let meta = record.then(|| {
            let slot = claim(self.records);
            let at = Self::address(slot.raw());
            MetaGid::from_slot(slot, gids.clone(), at)
        });
        ChunkWindow {
            gids,
            usage: CHUNK_SIZE as u32,
            lead: 0,
            offset: 0,
            k_pal: Arc::new(Vec::new()),
            v_pal: Arc::new(Vec::new()),
            k_scale: Arc::new(Vec::new()),
            v_scale: Arc::new(Vec::new()),
            k_fmt: Arc::new(vec![ArenaFormatTag::Q8_0.as_u8(); N_PALETTE]),
            v_fmt: Arc::new(vec![ArenaFormatTag::Q8_0.as_u8(); N_PALETTE]),
            meta,
            sig_parts: None,
        }
    }

    /// Move `piece` to the second arena of its pool, as a pass does.
    fn move_up(&self, piece: &ChunkGid, moved: &mut MovedPieces) {
        let (key, arenas) = match piece.record_address() {
            0 => self.bands,
            _ => self.records,
        };
        let to = self.pool.claim_slot_in(key, arenas[1]).unwrap();
        let at = Self::address(to.raw());
        self.pool.move_piece(piece, to, at);
        moved.insert(piece);
    }
}

fn arenas() -> Vec<ResolvedArenaInfo> {
    let one = ResolvedArenaInfo {
        base_ptr: 0x10_0000,
        chunk_byte_stride: 64,
        chunk_capacity: u32::MAX,
    };
    vec![one; 8]
}

fn sync(s: &mut SequenceState) -> DecodeGpuChunksSyncKind {
    let tokens = s.block_count() * CHUNK_SIZE;
    s.sync_decode_gpu_chunks(N_KV_HEAD, HEAD_DIM, tokens, &arenas())
        .unwrap()
        .1
}

/// Which entries' headers name where their chunk's record stands now.
fn right(s: &SequenceState) -> Vec<bool> {
    let chunks = s.chunks_slice().iter().enumerate();
    chunks
        .map(|(i, c)| s.gpu_chunks.names_ground_of(i, c))
        .collect()
}

/// **A pass marks the entries that hold an address that moved, and no other**: a
/// block whose record moved, and one without a record whose band did. A block whose
/// band moved under a record that stayed is left as it is, since its header names the
/// record. The next sync serialises the marked ones, and every header is right.
#[test]
fn a_move_marks_what_names_an_address() {
    let ground = Ground::new();
    let mut s = SequenceState::new(None);
    for record in [true, true, true, false, false, true] {
        s.push_chunk(ground.sealed(record));
    }
    s.set_writer_start_idx(6);
    assert_eq!(sync(&mut s), DecodeGpuChunksSyncKind::Rebuild);
    assert_eq!(right(&s), [true, true, true, false, false, true]);

    let piece = |s: &SequenceState, i: usize, record: bool| -> ChunkGid {
        let c = &s.chunks_slice()[i];
        match record {
            true => c.meta.as_ref().unwrap().gid().clone(),
            false => c.gids.as_slice()[0].clone(),
        }
    };
    let mut moved = MovedPieces::default();
    ground.move_up(&piece(&s, 0, true), &mut moved);
    ground.move_up(&piece(&s, 1, false), &mut moved);
    ground.move_up(&piece(&s, 4, false), &mut moved);
    assert_eq!(right(&s)[..3], [false, true, true]);

    let places = s.moved_places(&moved);
    assert_eq!(places, [0, 4]);
    s.mark_moved(&places);
    // The two marked, and the last chunk, which an extend always writes.
    assert_eq!(sync(&mut s), DecodeGpuChunksSyncKind::Extend { entries: 3 });
    assert_eq!(right(&s), [true, true, true, false, false, true]);
}

/// **A buffer parked while a record moved is not taken up as it stands.** Its chunks
/// are the adopting list's own by every handle, so nothing about them says that the
/// header beside one of them names ground another chunk has since been given.
#[test]
fn a_parked_buffer_names_no_ground_a_pass_moved() {
    let ground = Ground::new();
    let chunks: Vec<ChunkWindow> = (0..6).map(|_| ground.sealed(true)).collect();
    let borrowed: Vec<&ChunkWindow> = chunks.iter().collect();
    let mut old = SequenceState::new(None);
    drop(old.borrow_windows(&borrowed, None));
    assert_eq!(sync(&mut old), DecodeGpuChunksSyncKind::Rebuild);
    let (table, _) = old.into_decode_table();

    let mut moved = MovedPieces::default();
    ground.move_up(chunks[2].meta.as_ref().unwrap().gid(), &mut moved);
    advance_epoch();

    let mut new = SequenceState::new(None);
    drop(new.borrow_windows(&borrowed, table));
    assert_eq!(right(&new), [true, true, false, true, true, true]);
    assert_eq!(
        sync(&mut new),
        DecodeGpuChunksSyncKind::Extend { entries: 2 },
        "the one that moved, and the last"
    );
    assert_eq!(right(&new), [true; 6]);
}
