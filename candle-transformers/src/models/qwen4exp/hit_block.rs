//! One conversation's hit tables, in one fixed block (`docs/hit_driven_projection.md`
//! §6.4).
//!
//! What counting hits keeps on the device for a conversation is four kinds of table:
//! the stride's kept queries, the block→round map, the counters, and each sampled
//! layer's row→counter map of the rounds that are pooled but not loaded. They stand
//! end to end in one block of a fixed size ([`HitLayout`]), one slot of an arena of
//! their own ([`SlotTenant::ChatTables`]). The block is taken when a conversation first
//! declares its rounds, between forwards like every slot, and every declaration after
//! it is written in place: a wave never needs ground for one.
//!
//! **Fixed, so there is one thing to claim and one to move.** Each table was a buffer
//! of held ground of its own, wherever there was room when it was made. Held ground
//! moves only when its holder takes afresh, and nothing asked these to: 1.4 MB of row
//! maps in an arena at the top of the span stood for as long as their conversations
//! were loaded, over 29 GB nothing used, with the experts at 22.9 GB of the 31.7 they
//! would have held (BlackWorld, 2026-12-28). A slot is copied down by the pass that
//! packs the span's tenants ([`HitBlock::relocate`]).
//!
//! **What does not fit is not counted.** Each table has its share of the block. Rounds,
//! blocks or rows past it are left out from the end, where the weakest of a pool are:
//! hits advise the fill, and a round nothing counted keeps the score it had.

#[cfg(feature = "cuda")]
use std::collections::HashMap;
#[cfg(feature = "cuda")]
use std::sync::Arc;

use candle::{DType, Device, Result, Tensor};
#[cfg(feature = "cuda")]
use candle_nn::kv_cache::{claim_arena_slots, relocate_tensor, ArenaSlot, SlotTenant};

#[cfg(feature = "cuda")]
use crate::models::wave_buffers::upload_into;

#[cfg(feature = "cuda")]
use super::indexer::u32_ptr;

/// The block on a card of [`LARGE_CARD`] or more: two to a region. A pool there is
/// 2,000,000 tokens, 500,000 rows a layer at four tokens a row.
const LARGE_BLOCK: usize = 8 << 20;

/// The block on a smaller card, whose pool is a quarter of that or less: four to a
/// region.
const SMALL_BLOCK: usize = 4 << 20;

/// The card whose pool is the large one (`working_set::PoolSize::for_card`).
const LARGE_CARD: u64 = 48 << 30;

/// Every table starts on this many words: 256 bytes, the slot arenas' alignment.
const ALIGN: usize = 64;

/// The bytes of a conversation's block on a card of `total` bytes.
pub fn block_bytes(total: u64) -> usize {
    match total >= LARGE_CARD {
        true => LARGE_BLOCK,
        false => SMALL_BLOCK,
    }
}

/// Where each table stands in a block, in words, and the most it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HitLayout {
    /// Words the block spans.
    pub words: usize,
    /// Sampled layers.
    pub layers: usize,
    /// Words of one layer's kept queries; the first layer's are the block's first.
    pub keep_words: usize,
    map_at: usize,
    map_cap: usize,
    counters_at: usize,
    counters_cap: usize,
    rows_at: usize,
    rows_cap: usize,
}

impl HitLayout {
    /// A block of `bytes` for `layers` sampled layers that keep `keep_words` words of
    /// queries each, over a slot of at most `map_blocks` blocks. The map takes no more
    /// than a quarter of it, the counters a thirty-second, and the row maps what is
    /// left, in equal shares.
    pub fn new(layers: usize, keep_words: usize, map_blocks: usize, bytes: usize) -> Result<Self> {
        let words = bytes / 4;
        let map_at = (layers * keep_words).next_multiple_of(ALIGN);
        let map_cap = map_blocks.next_multiple_of(ALIGN).min(words / 4);
        let counters_at = map_at + map_cap;
        let counters_cap = words / 32;
        let rows_at = counters_at + counters_cap;
        let Some(left) = words.checked_sub(rows_at).filter(|&l| l >= layers * ALIGN) else {
            candle::bail!(
                "hit block: {layers} layers of {keep_words} kept words leave no room for \
                 their rows in {bytes} B"
            );
        };
        Ok(Self {
            words,
            layers,
            keep_words,
            map_at,
            map_cap,
            counters_at,
            counters_cap,
            rows_at,
            rows_cap: left / layers.max(1) / ALIGN * ALIGN,
        })
    }

    /// The first word of `layer`'s kept queries.
    pub fn keep_at(&self, layer: usize) -> usize {
        layer * self.keep_words
    }

    /// The first word of the block→round map, and the most blocks it covers.
    pub fn map(&self) -> (usize, usize) {
        (self.map_at, self.map_cap)
    }

    /// The first word of the counters, and the most words they take.
    pub fn counters(&self) -> (usize, usize) {
        (self.counters_at, self.counters_cap)
    }

    /// The first word of `layer`'s row map, and the most rows it covers.
    pub fn rows(&self, layer: usize) -> (usize, usize) {
        (self.rows_at + layer * self.rows_cap, self.rows_cap)
    }
}

/// A conversation's block. Uninitialised where nothing was written: every table is
/// read only as far as its declaration wrote it.
#[derive(Debug)]
pub struct HitBlock {
    layout: HitLayout,
    /// `[layout.words]` U32: the whole slot on CUDA.
    words: Tensor,
}

impl HitBlock {
    /// A block of `layout` on `device`: a slot of the chat tables' arenas on CUDA,
    /// refused inside a forward when no arena has one free.
    pub fn new(layout: HitLayout, device: &Device) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            let slot = claim_arena_slots(device, SlotTenant::ChatTables, layout.words * 4, 1)?
                .pop()
                .ok_or_else(|| candle::Error::Msg("hit block: no slot was claimed".into()))?;
            return Ok(Self {
                words: Arc::new(slot).tensor(0, DType::U32, layout.words, device)?,
                layout,
            });
        }
        Ok(Self {
            words: Tensor::zeros(layout.words, DType::U32, device)?,
            layout,
        })
    }

    pub fn layout(&self) -> &HitLayout {
        &self.layout
    }

    /// Write `data` from word `at` on, behind every launch already issued that reads
    /// what stood there.
    pub fn write(&self, at: usize, data: &[u32]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let part = self.words.narrow(0, at, data.len())?;
        #[cfg(feature = "cuda")]
        if part.device().is_cuda() {
            return upload_into(&part, data);
        }
        part.slice_set(&Tensor::from_slice(data, data.len(), part.device())?, 0, 0)
    }

    /// `n` words from word `at` on, read back.
    pub fn read(&self, at: usize, n: usize) -> Result<Vec<u32>> {
        self.words.narrow(0, at, n)?.to_vec1()
    }

    /// The device address of word `at`, as the block stands now: a pass between
    /// forwards moves it.
    #[cfg(feature = "cuda")]
    pub fn ptr(&self, at: usize) -> Result<u64> {
        Ok(u32_ptr(&self.words)? + at as u64 * 4)
    }

    /// A handle that keeps the block's slot for as long as it lives.
    #[cfg(feature = "cuda")]
    pub fn pin(&self) -> Tensor {
        self.words.clone()
    }

    /// Move the block onto its destination if its slot is one of `moves`' sources,
    /// every table with it; answers whether it moved. Between forwards.
    #[cfg(feature = "cuda")]
    pub fn relocate(&mut self, moves: &mut HashMap<u64, ArenaSlot>) -> Result<bool> {
        relocate_tensor(&mut self.words, moves)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4-35B-A3B on the 72 GB card: three layers of 64 queries of 512 words and
    /// their 4-word cuts, over a million positions of blocks of four.
    fn large() -> HitLayout {
        HitLayout::new(3, 64 * 516, 1 << 18, block_bytes(72 << 30)).unwrap()
    }

    /// **The block holds what the design's largest conversation declares**: a slot of
    /// 1,048,576 positions and a pool of 2,000,000 tokens at the three layers, on the
    /// large card; 500,000 on the 24 GB one.
    #[test]
    fn a_block_holds_the_largest_declaration() {
        let l = large();
        assert_eq!(l.words * 4, 8 << 20);
        assert_eq!(l.map(), (99_072, 262_144));
        assert_eq!(l.counters(), (361_216, 65_536));
        assert_eq!(l.rows(0), (426_752, 556_800));
        assert!(l.rows(0).1 * 4 >= 2_000_000);
        let s = HitLayout::new(3, 64 * 516, 1 << 18, block_bytes(24 << 30)).unwrap();
        assert_eq!(s.words * 4, 4 << 20);
        assert_eq!(s.map().1, 262_144);
        assert!(s.rows(0).1 * 4 >= 500_000);
    }

    /// The tables follow each other on the alignment, none reaching into the next or
    /// past the block.
    #[test]
    fn no_table_reaches_into_another() {
        let l = large();
        let mut spans = vec![(0, 3 * l.keep_words), l.map(), l.counters()];
        spans.extend((0..3).map(|i| l.rows(i)));
        for w in spans.windows(2) {
            assert!(w[0].0 + w[0].1 <= w[1].0, "{w:?}");
        }
        let (at, cap) = l.rows(2);
        assert!(at + cap <= l.words);
        assert!(spans.iter().all(|(at, _)| at % ALIGN == 0));
        assert_eq!(l.keep_at(2), 2 * l.keep_words);
    }

    /// A slot longer than a quarter of the block is mapped as far as the quarter goes,
    /// and kept queries that leave the rows nothing are refused.
    #[test]
    fn a_table_past_its_share_is_held_to_it() {
        let l = HitLayout::new(1, 64, 1 << 30, 1 << 16).unwrap();
        assert_eq!(l.map().1, (1 << 14) / 4);
        assert!(HitLayout::new(2, 1 << 14, 64, 1 << 16).is_err());
    }

    /// What is written is read back where it was written, and nothing beside it.
    #[test]
    fn a_write_lands_at_its_words() -> Result<()> {
        let l = HitLayout::new(1, 64, 64, 1 << 16)?;
        let b = HitBlock::new(l, &Device::Cpu)?;
        b.write(l.map().0, &[7, 8, 9])?;
        b.write(l.map().0 + 1, &[5])?;
        b.write(l.map().0, &[])?;
        assert_eq!(b.read(l.map().0 - 1, 5)?, vec![0, 7, 5, 9, 0]);
        Ok(())
    }
}
