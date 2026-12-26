//! The heads held on the card, by what each was computed from.
//!
//! A slot names its placed sections' heads by key ([`PlacedHeads`]); the K/V is
//! here, once however many slots read it. Heads no slot places are kept for
//! the next conversation that opens on the same files, the least recently used
//! let go of past [`UNPLACED_BYTES`].
//!
//! **A holder like any other**: a compaction that did not visit it would copy
//! its chunks and find nobody naming the copies.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use candle_nn::kv_cache::{rewrite_sealed, SealedSequence, Sweep};

use super::chain::HeadKey;
use super::overlay::laid;
use crate::projection::SectionId;

/// The head each of a slot's placed sections is read under.
pub(in super::super) type PlacedHeads = HashMap<SectionId, HeadKey>;

/// What the heads no slot at work places may hold: nearly two whole ranges'
/// at C5.
pub(super) const UNPLACED_BYTES: u64 = 512 << 20;

struct Head {
    /// Live rows of the lowest layers, layer `i` the head's KV layer `i`.
    layers: Vec<SealedSequence>,
    /// The section's tokens they are, in order.
    spans: Vec<Range<usize>>,
    bytes: u64,
    /// The store's clock when a plan last named it.
    used: u64,
}

/// See the module documentation.
#[derive(Default)]
pub(in super::super) struct HeadStore {
    heads: HashMap<HeadKey, Head>,
    clock: u64,
}

impl HeadStore {
    /// `sealed`, a section's layers, under the head held as `key`; as they are
    /// when none is held.
    pub(in super::super) fn over(
        &self,
        key: HeadKey,
        sealed: &Arc<Vec<SealedSequence>>,
    ) -> Result<Arc<Vec<SealedSequence>>, String> {
        match self.heads.get(&key) {
            Some(h) => laid(sealed, &h.layers, &h.spans, true).map(Arc::new),
            None => Ok(Arc::clone(sealed)),
        }
    }

    /// `sealed` under the head held as `key`, as a run lays it: with its body, or its
    /// live rows alone.
    pub(super) fn laid(
        &self,
        key: HeadKey,
        sealed: &[SealedSequence],
        bodies: bool,
    ) -> Result<Vec<SealedSequence>, String> {
        let h = self.heads.get(&key).ok_or("a head no longer held")?;
        laid(sealed, &h.layers, &h.spans, bodies)
    }

    pub(super) fn holds(&self, key: HeadKey) -> bool {
        self.heads.contains_key(&key)
    }

    /// Hold `layers` under `key`, the section's tokens `spans`.
    pub(super) fn insert(
        &mut self,
        key: HeadKey,
        layers: Vec<SealedSequence>,
        spans: Vec<Range<usize>>,
    ) {
        let bytes = layers
            .iter()
            .flat_map(|l| l.chunks.iter())
            .map(|c| c.byte_size)
            .sum();
        self.clock += 1;
        self.heads.insert(
            key,
            Head {
                layers,
                spans,
                bytes,
                used: self.clock,
            },
        );
    }

    /// `keys` were named by a slot's plan now.
    pub(super) fn touch(&mut self, keys: impl IntoIterator<Item = HeadKey>) {
        self.clock += 1;
        for k in keys {
            if let Some(h) = self.heads.get_mut(&k) {
                h.used = self.clock;
            }
        }
    }

    /// Let go of the least recently used heads `placed` does not name until
    /// the rest of those hold at most `bytes`; the bytes let go of.
    pub(in super::super) fn trim(&mut self, placed: &HashSet<HeadKey>, bytes: u64) -> u64 {
        let mut idle: Vec<(u64, HeadKey, u64)> = self
            .heads
            .iter()
            .filter(|(k, _)| !placed.contains(k))
            .map(|(&k, h)| (h.used, k, h.bytes))
            .collect();
        idle.sort_unstable();
        let mut held: u64 = idle.iter().map(|&(_, _, b)| b).sum();
        let mut freed = 0;
        for (_, key, b) in idle {
            if held <= bytes {
                break;
            }
            self.heads.remove(&key);
            held -= b;
            freed += b;
        }
        freed
    }

    /// The heads held and their bytes.
    pub(super) fn census(&self) -> (usize, u64) {
        (self.heads.len(), self.heads.values().map(|h| h.bytes).sum())
    }

    /// Install a compaction's replacement for every chunk held that moved.
    pub(in super::super) fn rewrite_for_compaction(
        &mut self,
        sweep: &mut Sweep<'_>,
    ) -> candle::Result<usize> {
        let mut moved = 0;
        for h in self.heads.values_mut() {
            if let Some(next) = rewrite_sealed(&h.layers, sweep)? {
                h.layers = next;
                moved += 1;
            }
        }
        Ok(moved)
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use candle_nn::kv_cache::{ArenaLocation, ChunkGid, CompactionMap, SealedChunk, GID_STRIDE};

    use super::*;
    use crate::substrate::residence::own_device_frees;

    fn head(raw: i64, bytes: u64) -> Vec<SealedSequence> {
        vec![SealedSequence {
            chunks: vec![SealedChunk {
                byte_size: bytes,
                ..SealedChunk::for_test(raw, 32)
            }],
            token_count: 32,
            chunk_size: 32,
            location: ArenaLocation::Gpu,
        }]
    }

    /// **The least recently used unplaced heads go first, and a placed one
    /// never**: 1 is placed, 2 was named since 3 was made, so 3 goes and 2
    /// fits what is left.
    #[test]
    fn the_least_used_unplaced_heads_go_first() {
        own_device_frees();
        let mut s = HeadStore::default();
        for k in 1..=3u64 {
            s.insert(HeadKey(k), head(k as i64, 100), vec![0..32]);
        }
        s.touch([HeadKey(2)]);
        assert_eq!(s.trim(&HashSet::from([HeadKey(1)]), 100), 100);
        assert!(s.holds(HeadKey(1)) && s.holds(HeadKey(2)) && !s.holds(HeadKey(3)));
        assert_eq!(s.census(), (2, 200));
        assert_eq!(s.trim(&HashSet::from([HeadKey(1)]), 0), 100);
        assert_eq!(s.census(), (1, 100));
    }

    /// **The store is a holder a compaction reaches.**
    #[test]
    fn a_held_head_is_swept() {
        own_device_frees();
        let (src, dst) = ((5 * GID_STRIDE + 2) as i64, (GID_STRIDE + 1) as i64);
        let mut s = HeadStore::default();
        s.insert(HeadKey(1), head(src, 100), vec![0..32]);
        let mut map = CompactionMap::new();
        map.insert(src, ChunkGid::detached(dst), 0x4000);
        let mut sweep = Sweep::new(&map);
        assert_eq!(s.rewrite_for_compaction(&mut sweep).unwrap(), 1);
        let held = &s.heads[&HeadKey(1)].layers;
        assert_eq!(held[0].chunks[0].gids.as_slice()[0].raw(), dst);
    }
}
