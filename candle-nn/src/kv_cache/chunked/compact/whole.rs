//! Moves mostly full arenas to lower regions whole, by their base address.
//!
//! A gid names an arena and a slot in it, and an arena's address is read from
//! its region at each use. So an arena whose bytes are copied to another region
//! keeps every gid that names it: only its region changes, and no holder is
//! visited. What holds raw band addresses is followed separately: the resident
//! `KvHead` records by one launch over the record arenas
//! (`kv_record_rebase.cu`), and the cached decode buffers of live writer
//! windows, whose heads are serialised inline, by dropping them.
//!
//! **Every band of a moved arena moves, for every holder at once.** That is what
//! makes writing a shared record in place sound here where it is not for a slot
//! that moves alone: no holder is left naming the old ground (`compact_mint`).
//!
//! Only an arena at the frontier with a hole below it is moved
//! (`region_pool::frontier_relocations`), and only one at least half full:
//! a sparse one is emptied into its pool's gaps by the slot moves that follow,
//! which returns its region instead of standing it somewhere else. Record arenas
//! stay with the slot moves, since every slice header holds a record's address.

use std::collections::{HashMap, HashSet};

use candle::cuda_backend::cudarc::driver::result::memcpy_dtod_async;
use candle::cuda_backend::kernels::simple::kv_record_rebase::{run_kv_record_rebase, REBASE_WORDS};
use candle::cuda_backend::staged::segment;
use candle::{Device, Result, Tensor};

use super::super::arena::ArenaKey;
use super::super::backing::ChunkedKvBacking;
use super::super::migrate_flight::held_arenas;
use super::super::region_pool::{RegionHandle, REGION_BYTES};
use super::super::size_class::SizeClass;
use crate::kv_cache::ArenaLocation;

/// The most arenas one pass moves whole: 1 GiB of copies.
const MOST: usize = 64;

/// An arena worth moving whole rather than emptying: at least half its slots live.
pub(super) fn moves_whole(live: usize, capacity: usize) -> bool {
    live * 2 >= capacity
}

/// One arena on its way to a lower region.
struct Move {
    arena_idx: usize,
    key: ArenaKey,
    from: u64,
    region: RegionHandle,
    data: Tensor,
}

/// The table `run_kv_record_rebase` reads: each `(from, to)` as its base before the
/// move and the difference, ascending by the first.
fn rebase_words(moves: impl Iterator<Item = (u64, u64)>) -> Vec<i64> {
    let mut words: Vec<[i64; REBASE_WORDS]> = moves
        .map(|(from, to)| [from as i64, to.wrapping_sub(from) as i64])
        .collect();
    words.sort_unstable_by_key(|w| w[0]);
    words.concat()
}

impl ChunkedKvBacking {
    /// Move the mostly full arenas at the frontier into the holes below them, and
    /// answer how many moved. The caller holds the arena window and the chunk
    /// locations, with the device drained; everything launched here has retired on
    /// return.
    ///
    /// `worth` says of an arena's live slots and its capacity whether it is moved
    /// ([`moves_whole`]). An error leaves every arena where it stood: nothing is
    /// published until the copies and the records' rewrite are done.
    pub(in super::super) fn move_whole_arenas(
        &self,
        backings: &[ChunkedKvBacking],
        worth: fn(usize, usize) -> bool,
    ) -> Result<usize> {
        let Device::Cuda(cuda) = self.device() else {
            return Ok(0);
        };
        let records = match self.records_are_resident() {
            true => Some(self.record_layout()?),
            false => None,
        };
        // Every KV arena's region: what holds the frontier, and which arena stands
        // on each region a move would empty.
        let mut held: HashSet<usize> = HashSet::new();
        let mut bands = HashMap::new();
        for class in SizeClass::all() {
            let key = ArenaKey::new(class, ArenaLocation::Gpu);
            for load in self.compaction_load(key)? {
                held.insert(load.rank);
                bands.insert(load.rank, (key, load));
            }
        }
        let mut record_arenas = Vec::new();
        if let Some(layout) = &records {
            for load in self.compaction_load(layout.key)? {
                held.insert(load.rank);
                record_arenas.push(load.arena_idx);
            }
        }
        let relocate = self.regions_to_relocate(&held);
        if relocate.is_empty() {
            return Ok(0);
        }
        // A migrate group keeps the addresses it gathered: its arenas stay put.
        let pinned = held_arenas();
        let info = self.resolve_arena_info()?;
        let stream = cuda.cuda_stream();
        let mut moves: Vec<Move> = Vec::new();
        for rank in relocate {
            if moves.len() == MOST {
                break;
            }
            let Some((key, load)) = bands.get(&rank) else {
                continue;
            };
            if !worth(load.live, load.capacity) || pinned.contains(&load.arena_idx) {
                continue;
            }
            // The holes are used up: whatever is claimed next stands no lower.
            let Some((region, data)) = self.inner.claim_region_below(*key, rank)? else {
                break;
            };
            let from = info[load.arena_idx].base_ptr;
            // SAFETY: both ends are whole regions of the reservation. The source is this
            // arena's, which nothing writes while the caller holds the window and the
            // locations; the destination was just claimed and only `region` names it.
            unsafe {
                memcpy_dtod_async(
                    region.base(),
                    from,
                    key.chunks() * key.slot_stride(),
                    stream.cu_stream(),
                )
            }
            .map_err(candle::Error::wrap)?;
            moves.push(Move {
                arena_idx: load.arena_idx,
                key: *key,
                from,
                region,
                data,
            });
        }
        if moves.is_empty() {
            return Ok(0);
        }

        if let Some(layout) = records.filter(|_| !record_arenas.is_empty()) {
            let bases: Vec<u64> = record_arenas.iter().map(|&a| info[a].base_ptr).collect();
            let words = rebase_words(moves.iter().map(|m| (m.from, m.region.base())));
            cuda.with_staged_segments(&[segment(&bases), segment(&words)], |at| {
                candle::set_kernel_breadcrumb("run_kv_record_rebase", file!(), line!());
                // SAFETY: `at` names the two uploaded tables; every base is a live record
                // arena of this geometry, and no launch is in flight to read a record.
                unsafe {
                    run_kv_record_rebase(
                        at[0] as *const u64,
                        at[1] as *const std::ffi::c_void,
                        bases.len() as i32,
                        moves.len() as i32,
                        layout.key.chunks() as i32,
                        layout.key.slot_stride() as i32,
                        REGION_BYTES as u64,
                        layout.n_kv_head as i32,
                        layout.head_dim as i32,
                        layout.n_palette as i32,
                        stream.cu_stream() as *mut std::ffi::c_void,
                    );
                }
                Ok(())
            })?;
        }
        // **Fatal from here.** The records name the new ground, so the host must too, and
        // a copy not known to have landed cannot be read through either.
        if let Err(e) = self.device().synchronize() {
            panic!(
                "compaction moved {} arenas whole and could not fence the copies: {e}. The \
                 resident records already name their new ground.",
                moves.len()
            );
        }
        let moved: HashSet<usize> = moves.iter().map(|m| m.arena_idx).collect();
        // The regions left, let go of once nothing names them.
        let mut left = Vec::with_capacity(moves.len());
        for m in moves {
            let rank = m.region.index();
            let old = self
                .with_arenas_mut(|s| s.move_arena(m.arena_idx, m.region, m.data))
                .unwrap_or_else(|e| {
                    panic!("arena {} moved and its storage was lost: {e}", m.arena_idx)
                });
            self.inner.pool.set_arena_rank(m.key, m.arena_idx, rank);
            left.push(old);
        }
        for b in backings {
            if let Err(e) = b.invalidate_inline_heads_in(&moved) {
                panic!(
                    "compaction moved {} arenas whole and could not drop the decode buffers \
                     that name them: {e}",
                    moved.len()
                );
            }
        }
        drop(left);
        Ok(moved.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Half full is moved, less is emptied.**
    #[test]
    fn half_an_arena_is_the_line() {
        assert!(moves_whole(4096, 8192));
        assert!(!moves_whole(4095, 8192));
        assert!(!moves_whole(0, 8192));
    }

    /// **The table ascends by the old base**, whatever order the moves were made in,
    /// and a move down is a negative difference.
    #[test]
    fn the_table_ascends_by_where_each_arena_stood() {
        let words = rebase_words([(0x3000, 0x1000), (0x2000, 0x500)].into_iter());
        assert_eq!(words, vec![0x2000, -0x1B00, 0x3000, -0x2000]);
    }

    /// **The kernel adds each arena's difference to the addresses inside it and leaves
    /// every other byte alone.** Two record arenas of three slots, two heads of four
    /// bands: every address cycles over one below the first moved arena, the first and
    /// last byte of each moved arena, one just past the first, one in the arena whose
    /// old base is where the first moved to, and null. Each is followed once.
    #[test]
    fn the_kernel_follows_moved_arenas_and_nothing_else() {
        use candle::cuda_backend::cudarc::driver::DevicePtr;

        let _gpu = super::super::super::gpu_test_lock::gpu_serial();
        let dev = Device::new_cuda(0).unwrap();
        let Device::Cuda(cuda) = &dev else {
            unreachable!()
        };
        let (heads, head_dim, bands, slots, stride) = (2usize, 128usize, 4usize, 3usize, 512usize);
        let head_sz = head_dim / 2 + bands * 26;
        const EXTENT: u64 = 0x1000;
        // The second moves to where the first stood.
        let moved = [(0x5_0000u64, 0x1_0000u64), (0x8_0000, 0x5_0000)];
        let cases = [
            (0x4_FFFFu64, 0x4_FFFFu64),
            (0x5_0000, 0x1_0000),
            (0x5_0FFF, 0x1_0FFF),
            (0x5_1000, 0x5_1000),
            (0x8_0000, 0x5_0000),
            (0x8_0FFF, 0x5_0FFF),
            (0x8_1000, 0x8_1000),
            (0, 0),
        ];
        let arena = |seed: usize, after: bool| -> Vec<u8> {
            let mut bytes: Vec<u8> = (0..slots * stride).map(|i| (i * 31 + seed) as u8).collect();
            for i in 0..slots * heads * bands * 2 {
                let (slot, rest) = (i / (heads * bands * 2), i % (heads * bands * 2));
                let (h, p) = (rest / (bands * 2), rest % (bands * 2));
                let at = slot * stride + h * head_sz + head_dim / 2 + p * 8;
                let (was, is) = cases[(i + seed) % cases.len()];
                let v = if after { is } else { was };
                bytes[at..at + 8].copy_from_slice(&v.to_le_bytes());
            }
            bytes
        };
        let on_device = [0, 3].map(|s| cuda.memcpy_stod(&arena(s, false)).unwrap());
        let stream = cuda.cuda_stream();
        let bases: Vec<u64> = on_device.iter().map(|a| a.device_ptr(&stream).0).collect();
        let words = rebase_words(moved.into_iter());
        cuda.with_staged_segments(&[segment(&bases), segment(&words)], |at| {
            // SAFETY: two arenas of `slots * stride` bytes and two moves.
            unsafe {
                run_kv_record_rebase(
                    at[0] as *const u64,
                    at[1] as *const std::ffi::c_void,
                    2,
                    2,
                    slots as i32,
                    stride as i32,
                    EXTENT,
                    heads as i32,
                    head_dim as i32,
                    bands as i32,
                    stream.cu_stream() as *mut std::ffi::c_void,
                );
            }
            Ok(())
        })
        .unwrap();
        for (a, seed) in on_device.iter().zip([0, 3]) {
            assert_eq!(cuda.memcpy_dtov(a).unwrap(), arena(seed, true), "seed {seed}");
        }
    }
}
