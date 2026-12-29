//! Moves mostly full arenas to lower regions whole, by their base address.
//!
//! A gid names an arena and a slot in it, and an arena's address is read from
//! its region at each use. So an arena whose bytes are copied to another region
//! keeps every gid that names it: only its region changes, and no holder is
//! visited. What holds raw band addresses is followed separately: the resident
//! `KvHead` records on the card (`follow`), and the cached decode buffers of live
//! writer windows, whose heads are serialised inline, by dropping them.
//!
//! Only an arena at the frontier with a hole below it is moved
//! (`region_pool::frontier_relocations`), and only one at least half full:
//! a sparse one is emptied into its pool's gaps by the slot moves that follow,
//! which returns its region instead of standing it somewhere else. Record arenas
//! stay with the slot moves, since every slice header holds a record's address.

use std::collections::{HashMap, HashSet};

use candle::cuda_backend::cudarc::driver::result::memcpy_dtod_async;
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
        if self.records_are_resident() {
            let key = self.record_layout()?.key;
            held.extend(self.compaction_load(key)?.iter().map(|load| load.rank));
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

        self.follow_in_records(
            moves.iter().map(|m| (m.from, m.region.base())),
            REGION_BYTES as u64,
        )?;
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
}
