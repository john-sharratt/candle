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
use super::overlay::{aligned, laid};
use crate::projection::SectionId;

/// The head each of a slot's placed sections is read under.
pub(in super::super) type PlacedHeads = HashMap<SectionId, HeadKey>;

/// What the heads no slot at work places may hold: four ranges' of a hundred sections,
/// their live rows in Q8. Relief lets go of them when the card is short.
pub(super) const UNPLACED_BYTES: u64 = 1536 << 20;

struct Head {
    /// Its live rows, a sequence a KV layer.
    layers: Vec<SealedSequence>,
    /// The section's tokens they are, in order.
    spans: Vec<Range<usize>>,
    bytes: u64,
    /// The store's clock when a plan last named it.
    used: u64,
    /// It has every live token its section is to have (`settle`).
    settled: bool,
}

fn bytes_of(layers: &[SealedSequence]) -> u64 {
    let chunks = layers.iter().flat_map(|l| &l.chunks);
    chunks.map(|c| c.byte_size).sum()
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
            Some(h) => {
                // As the run laid it: a layer's trailing empty chunk is none of its rows.
                let sealed = aligned(Arc::clone(sealed))?;
                laid(&sealed, &h.layers, &h.spans, true).map(Arc::new)
            }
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
        let bytes = bytes_of(&layers);
        self.clock += 1;
        self.heads.insert(
            key,
            Head {
                layers,
                spans,
                bytes,
                used: self.clock,
                settled: false,
            },
        );
    }

    /// The live tokens the head `key` holds.
    pub(super) fn live_tokens(&self, key: HeadKey) -> usize {
        let spans = self.heads.get(&key).map(|h| h.spans.as_slice());
        spans.unwrap_or_default().iter().map(|s| s.len()).sum()
    }

    /// The section's tokens the head `key` holds, in order.
    pub(super) fn spans(&self, key: HeadKey) -> Vec<Range<usize>> {
        self.heads.get(&key).map_or(Vec::new(), |h| h.spans.clone())
    }

    /// Whether nothing more is to be read of the section `key` is the head of.
    pub(super) fn settled(&self, key: HeadKey) -> bool {
        self.heads.get(&key).is_none_or(|h| h.settled)
    }

    pub(super) fn settle(&mut self, key: HeadKey) {
        if let Some(h) = self.heads.get_mut(&key) {
            h.settled = true;
        }
    }

    /// A head some of whose rows are held as they were written, the ground short when they
    /// were to be quantized.
    pub(super) fn native(&self) -> Option<(HeadKey, Vec<SealedSequence>)> {
        let native = |h: &Head| {
            h.layers
                .iter()
                .flat_map(|l| &l.chunks)
                .any(|c| c.is_native())
        };
        self.heads
            .iter()
            .find(|(_, h)| native(h))
            .map(|(&k, h)| (k, h.layers.clone()))
    }

    /// Hold `layers` in place of what the head `key` holds, the same rows.
    pub(super) fn replace(&mut self, key: HeadKey, layers: Vec<SealedSequence>) {
        if let Some(h) = self.heads.get_mut(&key) {
            h.bytes = bytes_of(&layers);
            h.layers = layers;
        }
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

    /// **A section some of whose layers end in an empty chunk is laid under its head as
    /// any is**: on BlackWorld (2026-12-27) such a section, its layers then said to be
    /// cut apart, failed every turn that placed it.
    #[test]
    fn a_layer_that_ends_in_an_empty_chunk_is_laid_as_any() {
        own_device_frees();
        let layer = |raw: i64, widths: &[u16]| SealedSequence {
            chunks: widths
                .iter()
                .enumerate()
                .map(|(i, &w)| SealedChunk::for_test(raw + i as i64, w))
                .collect(),
            token_count: widths.iter().map(|&w| usize::from(w)).sum(),
            chunk_size: 32,
            location: ArenaLocation::Gpu,
        };
        let mut s = HeadStore::default();
        let live = vec![layer(900, &[32]), layer(800, &[32])];
        s.insert(HeadKey(1), live, vec![0..32]);
        let sealed = Arc::new(vec![layer(1, &[32, 5]), layer(9, &[32, 5, 0])]);
        let out = s.over(HeadKey(1), &sealed).unwrap();
        let read = |l: &SealedSequence| -> Vec<(i64, u16)> {
            l.chunks
                .iter()
                .map(|c| (c.gids.as_slice()[0].raw(), c.token_count))
                .collect()
        };
        assert_eq!(read(&out[0]), [(900, 32), (2, 5)]);
        assert_eq!(read(&out[1]), [(800, 32), (10, 5)]);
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
