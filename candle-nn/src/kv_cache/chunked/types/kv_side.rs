//! A chunk's two sides, K and V, and a chunk made of one side of each of two
//! chunks over the same window.
//!
//! The reading adapter's patching run (`docs/archived/kv_reading_adapter.md` §4) reads
//! a prompt with one side of its K/V from one slot and the other from another,
//! to tell the damage K carries from the damage V carries. A mixed chunk takes
//! the gids, palette maps, outer scales and format tags of the side it takes
//! from that chunk, and the rest from the other.

use super::*;
use crate::kv_cache::arena_table::N_PALETTE;

/// Which of a chunk's two sides an operation takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvSide {
    K,
    V,
}

impl SealedChunk {
    /// This chunk with its `side` taken from `other`, a chunk of the same
    /// window and heads: that side's bands, palette maps, outer scales and
    /// formats, and — `side` K — the signature parts read from K's bands.
    ///
    /// The chunk's device metadata record names both sides' bands, so the mix
    /// has none and the attention reads it through host-built heads; its byte
    /// size is its own bands', `elems_per_chunk` a band's elements.
    pub fn with_side_of(
        &self,
        other: &SealedChunk,
        side: KvSide,
        elems_per_chunk: usize,
    ) -> candle::Result<SealedChunk> {
        let n_kv_head = self.gids.n_kv_head();
        if other.gids.n_kv_head() != n_kv_head {
            candle::bail!(
                "with_side_of: {n_kv_head} heads against {}",
                other.gids.n_kv_head()
            );
        }
        if (self.offset, self.token_count) != (other.offset, other.token_count) {
            candle::bail!(
                "with_side_of: window {}+{} against {}+{}",
                self.offset,
                self.token_count,
                other.offset,
                other.token_count
            );
        }
        let mut gids = Vec::with_capacity(self.gids.as_slice().len());
        for h in 0..n_kv_head {
            for p in 0..N_PALETTE {
                let (k, v) = match side {
                    KvSide::K => (other.gids.k_gid_pal(h, p), self.gids.v_gid_pal(h, p)),
                    KvSide::V => (self.gids.k_gid_pal(h, p), other.gids.v_gid_pal(h, p)),
                };
                gids.push(k.clone());
                gids.push(v.clone());
            }
        }
        let (k_src, v_src) = match side {
            KvSide::K => (other, self),
            KvSide::V => (self, other),
        };
        let mut mixed = SealedChunk {
            gids: HeadGids::from_vec(gids),
            offset: self.offset,
            token_count: self.token_count,
            k_pal: k_src.k_pal.clone(),
            v_pal: v_src.v_pal.clone(),
            k_scale: k_src.k_scale.clone(),
            v_scale: v_src.v_scale.clone(),
            k_fmt: k_src.k_fmt.clone(),
            v_fmt: v_src.v_fmt.clone(),
            byte_size: 0,
            meta: None,
            sig_parts: k_src.sig_parts.clone(),
        };
        mixed.byte_size = mixed.byte_size(elems_per_chunk);
        Ok(mixed)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::head_gids::GIDS_PER_HEAD;
    use super::*;

    /// A chunk of two heads whose every band is its own detached gid,
    /// numbered from `base`, with each side's maps, scales and formats
    /// marked by `mark`.
    fn chunk(base: i64, mark: u8) -> SealedChunk {
        let gids = (0..2 * GIDS_PER_HEAD as i64)
            .map(|i| ChunkGid::detached(base + i))
            .collect();
        SealedChunk {
            gids: HeadGids::from_vec(gids),
            offset: 3,
            token_count: 20,
            k_pal: Arc::new(vec![mark; 4]),
            v_pal: Arc::new(vec![mark + 1; 4]),
            k_scale: Arc::new(vec![f32::from(mark); 8]),
            v_scale: Arc::new(vec![f32::from(mark + 1); 8]),
            k_fmt: Arc::new(vec![ArenaFormatTag::F16.as_u8(); 8]),
            v_fmt: Arc::new(vec![ArenaFormatTag::F16.as_u8(); 8]),
            byte_size: 0,
            meta: None,
            sig_parts: Some(Arc::new(vec![mark])),
        }
    }

    fn raws(c: &SealedChunk) -> Vec<i64> {
        c.gids.as_slice().iter().map(ChunkGid::raw).collect()
    }

    /// **A mix takes one side's every band from the other chunk**: K and V
    /// interleave per palette, so the K slots are the even ones.
    #[test]
    fn a_mix_takes_one_sides_bands_from_the_other() {
        let (ours, theirs) = (chunk(0, 10), chunk(100, 20));
        let k = ours.with_side_of(&theirs, KvSide::K, 32).unwrap();
        let want: Vec<i64> = (0..16)
            .map(|i| if i % 2 == 0 { 100 + i } else { i })
            .collect();
        assert_eq!(raws(&k), want);
        assert_eq!((*k.k_pal).clone(), vec![20; 4]);
        assert_eq!((*k.v_pal).clone(), vec![11; 4]);
        assert_eq!((*k.k_scale).clone(), vec![20.0; 8]);
        assert_eq!((*k.v_scale).clone(), vec![11.0; 8]);
        assert_eq!(k.sig_parts.as_deref(), Some(&vec![20]));
        assert!(k.meta.is_none());

        let v = ours.with_side_of(&theirs, KvSide::V, 32).unwrap();
        let want: Vec<i64> = (0..16)
            .map(|i| if i % 2 == 1 { 100 + i } else { i })
            .collect();
        assert_eq!(raws(&v), want);
        assert_eq!((*v.k_pal).clone(), vec![10; 4]);
        assert_eq!((*v.v_pal).clone(), vec![21; 4]);
        assert_eq!(v.sig_parts.as_deref(), Some(&vec![10]));
    }

    /// **Chunks of another window or other heads do not mix.**
    #[test]
    fn chunks_of_another_window_do_not_mix() {
        let ours = chunk(0, 1);
        let mut moved = chunk(100, 2);
        moved.offset = 4;
        assert!(ours.with_side_of(&moved, KvSide::K, 32).is_err());
        let mut narrow = chunk(100, 2);
        narrow.gids = HeadGids::uniform(ChunkGid::detached(7), 1);
        assert!(ours.with_side_of(&narrow, KvSide::V, 32).is_err());
    }
}
