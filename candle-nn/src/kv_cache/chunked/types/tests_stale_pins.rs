//! Tests that an edit which drops chunks from a sequence lets go of the cached
//! decode buffer's pins on them at the edit, not at the next sync.
//!
//! A sequence can stand edited and unsynced for as long as another decodes in
//! its place. A dropped chunk that only the buffer's pin holds is then live
//! ground no compaction can find a holder for, which every pass copies and none
//! reclaims. The buffer here has no device, so its host copy is serialised and
//! nothing is uploaded: the tests open no card.

use super::*;

use crate::kv_cache::chunked::compact_map::{CompactionMap, Sweep};

const N_KV_HEAD: usize = 1;
const HEAD_DIM: usize = 32;

/// The arena every chunk's bands stand in, and the one their records do.
const BANDS: usize = 5;
const RECORDS: usize = 9;

fn raw(arena: usize, slot: usize) -> i64 {
    (arena * GID_STRIDE + slot) as i64
}

/// Sealed full chunk `k`, its bands all of slot `k`, naming a resident record.
/// Handed back with a handle on its band slot and one on its record's, whose
/// counts say who else holds them.
fn sealed(k: usize) -> (ChunkWindow, ChunkGid, ChunkGid) {
    let band = ChunkGid::detached(raw(BANDS, k));
    let record = ChunkGid::detached(raw(RECORDS, k));
    let gids = HeadGids::uniform(band.clone(), N_KV_HEAD);
    let window = ChunkWindow {
        gids: gids.clone(),
        usage: CHUNK_SIZE as u32,
        lead: 0,
        offset: 0,
        k_pal: Arc::new(Vec::new()),
        v_pal: Arc::new(Vec::new()),
        k_scale: Arc::new(Vec::new()),
        v_scale: Arc::new(Vec::new()),
        k_fmt: Arc::new(Vec::new()),
        v_fmt: Arc::new(Vec::new()),
        meta: Some(MetaGid::from_slot(
            record.clone(),
            gids,
            0x1000 + k as u64 * 0x100,
        )),
        sig_parts: None,
    };
    (window, band, record)
}

/// Serialise `s` as a decode step at its own length would.
fn sync(s: &mut SequenceState) -> DecodeGpuChunksSyncKind {
    let arenas = vec![
        ResolvedArenaInfo {
            base_ptr: 0x10_0000,
            chunk_byte_stride: 64,
            chunk_capacity: 1024,
        };
        RECORDS + 1
    ];
    let tokens = s.block_count() * CHUNK_SIZE;
    s.sync_decode_gpu_chunks(N_KV_HEAD, HEAD_DIM, tokens, &arenas)
        .unwrap()
        .1
}

/// A sequence of `n` sealed chunks, serialised, with the handles on their
/// bands and records.
fn synced(n: usize) -> (SequenceState, Vec<ChunkGid>, Vec<ChunkGid>) {
    let mut s = SequenceState::new(None);
    let (mut bands, mut records) = (Vec::new(), Vec::new());
    for k in 0..n {
        let (window, band, record) = sealed(k);
        s.push_chunk(window);
        bands.push(band);
        records.push(record);
    }
    s.set_writer_start_idx(n);
    assert_eq!(sync(&mut s), DecodeGpuChunksSyncKind::Rebuild);
    (s, bands, records)
}

/// Which of `handles` name a slot nothing else holds — one that goes back to
/// its pool as the handle drops.
fn freed(handles: &[ChunkGid]) -> Vec<usize> {
    (0..handles.len())
        .filter(|&k| handles[k].strong_count() == 1)
        .collect()
}

/// **A chunk an edit drops is freed at the edit**, its bands and its record
/// both, for each edit that drops one: a splice of the middle, a truncate, a
/// split-off. The buffer keeps its prefix — the next sync extends it from the
/// first chunk the edit changed, or the last chunk, which it always writes —
/// and every chunk the list still holds stays held throughout.
#[test]
fn a_dropped_chunk_is_freed_at_the_edit() {
    type Edit = fn(&mut SequenceState);
    let edits: [(&str, Edit, &[usize], usize); 3] = [
        (
            "splice",
            |s| s.splice_sealed_chunks(2, 4, Vec::new()).unwrap(),
            &[2, 3],
            2,
        ),
        ("truncate", |s| s.truncate_chunks(4), &[4, 5], 1),
        ("split off", |s| drop(s.split_off_chunks(4)), &[4, 5], 1),
    ];
    for (name, edit, dropped, entries) in edits {
        let (mut s, bands, records) = synced(6);
        assert!(freed(&bands).is_empty() && freed(&records).is_empty());

        edit(&mut s);
        assert_eq!(freed(&bands), dropped, "{name}: bands, before any sync");
        assert_eq!(freed(&records), dropped, "{name}: records, before any sync");
        assert!(s.has_decode_gpu_chunks(), "{name}: the buffer stands");

        assert_eq!(
            sync(&mut s),
            DecodeGpuChunksSyncKind::Extend { entries },
            "{name}: the prefix is kept"
        );
        assert_eq!(freed(&bands), dropped, "{name}: bands, after the sync");
        assert_eq!(s.gpu_chunk_pins().len(), 4, "{name}: a pin an entry");
    }
}

/// **A compaction over a sequence edited and not yet synced names every slot it
/// moves.** The pass plans from which slots are live: the four the list holds,
/// and none of the two the splice dropped. Were a pin still holding those, they
/// would be planned, copied, and named by no holder the sweep reaches.
#[test]
fn a_pass_over_an_unsynced_edit_leaves_nothing_unwitnessed() {
    let (mut s, bands, _records) = synced(6);
    s.splice_sealed_chunks(2, 4, Vec::new()).unwrap();

    // The census and the claims: every slot something else holds, moved to
    // the same slot of arena 0.
    let mut map = CompactionMap::new();
    for band in bands.iter().filter(|b| b.strong_count() > 1) {
        let to = ChunkGid::detached(raw(0, band.chunk_idx()));
        map.insert(band.raw(), to, 0x4000);
    }
    let mut sweep = Sweep::new(&map);
    let places = s.compaction_places(&map);
    assert_eq!(places, [0, 1, 2, 3]);
    assert!(s.rewrite_for_compaction(&places, &mut sweep).unwrap().moved);
    assert_eq!(sweep.unwitnessed(&map), Vec::<i64>::new());
    assert_eq!(map.len(), 4, "only what the list holds was live to move");
    let now: Vec<i64> = s
        .chunks_slice()
        .iter()
        .map(|c| c.gids.as_slice()[0].raw())
        .collect();
    assert_eq!(now, [raw(0, 0), raw(0, 1), raw(0, 4), raw(0, 5)]);
}
