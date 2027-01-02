//! What a seal reads of an index, named before it lands.
//!
//! A sealed layer is its keys — codes and scales, row-major — the width of its last
//! block, and the raw rows of a block still open. On the card those sit in slots of
//! [`PAGE_BLOCKS`] rows, row-major in a live tail and channel-blocked in a page placed
//! from a record. A [`KeysRead`] says which slots, how many rows of each and in which
//! layout; once the [`HostReads`] it was made with have landed, it puts the rows
//! together from their bytes. Nothing is converted: a record holds the stored bytes.
//!
//! A live tail that ends mid-block is sealed with that block closed short, and the
//! sequence it belongs to goes on filling it. [`ShortBlocks`] is where the closed form
//! goes: the key is made there, beside the tail and not in it, and read with the rest.

use std::ops::Range;

use candle::{Device, Result, Tensor};

use super::host_reads::HostReads;
use super::index_keys::{
    alloc_key_pages, bytes_ptr, key_addr, key_page_bytes, scale_plane_offset, scales_of,
    PAGE_BLOCKS,
};
use super::key_q8::{blocks, Q8Keys};
use super::paged_index::SealedIndex;
use super::resident_page::{ChunkLayout, CODE_GROUP};

/// Rows of one key page, in the landed bytes.
#[derive(Debug)]
struct Chunk {
    /// Where the key page begins in the landed bytes.
    at: usize,
    /// The rows of the page that are read.
    rows: Range<usize>,
    layout: ChunkLayout,
}

/// Keys that are being read back, in row order.
#[derive(Debug)]
pub(super) struct KeysRead {
    chunks: Vec<Chunk>,
    dim: usize,
}

impl KeysRead {
    pub(super) fn new(dim: usize) -> Self {
        Self {
            chunks: Vec::new(),
            dim,
        }
    }

    /// Read the first `rows` keys of the key page `page`, which holds them in `layout`:
    /// one copy, codes through the end of the used scales.
    pub(super) fn page(
        &mut self,
        reads: &mut HostReads,
        page: &Tensor,
        rows: usize,
        layout: ChunkLayout,
    ) -> Result<()> {
        let bytes = scale_plane_offset(self.dim) + rows * blocks(self.dim) * 2;
        let at = reads.add(page, bytes)?;
        self.chunks.push(Chunk {
            at,
            rows: 0..rows,
            layout,
        });
        Ok(())
    }

    /// The keys there will be.
    pub(super) fn n_rows(&self) -> usize {
        self.chunks.iter().map(|c| c.rows.len()).sum()
    }

    /// The keys, from the landed bytes of the reads this was made with.
    pub(super) fn keys(&self, landed: &[u8]) -> Q8Keys {
        let (d, nb) = (self.dim, blocks(self.dim));
        let n = self.n_rows();
        let mut out = Q8Keys::empty(d);
        out.codes.reserve(n * d);
        out.scales.reserve(n * nb);
        for c in &self.chunks {
            let page = &landed[c.at..];
            match c.layout {
                ChunkLayout::RowMajor => out
                    .codes
                    .extend_from_slice(&page[c.rows.start * d..c.rows.end * d]),
                // `[d/16, rows, 16]`: group `g` of row `j` sits at `(g·rows + j)·16`.
                ChunkLayout::Blocked => {
                    for j in c.rows.clone() {
                        for g in 0..d / CODE_GROUP {
                            let s = (g * c.rows.len() + j) * CODE_GROUP;
                            out.codes.extend_from_slice(&page[s..s + CODE_GROUP]);
                        }
                    }
                }
            }
            let scales = scale_plane_offset(d);
            let (from, to) = (c.rows.start * nb * 2, c.rows.end * nb * 2);
            out.scales.extend(scales_of(&page[scales + from..scales + to]));
        }
        out
    }
}

/// Raw open rows that are being read back.
#[derive(Debug, Default)]
pub(super) struct OpenRead {
    at: usize,
    values: usize,
}

impl OpenRead {
    /// Read the first `values` of the `F32` buffer `raw`.
    pub(super) fn new(reads: &mut HostReads, raw: &Tensor, values: usize) -> Result<Self> {
        let at = reads.add(raw, values * 4)?;
        Ok(Self { at, values })
    }

    pub(super) fn rows(&self, landed: &[u8]) -> Vec<f32> {
        landed[self.at..self.at + self.values * 4]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }
}

/// One attention layer's part of a seal.
#[derive(Debug)]
pub(super) struct LayerRead {
    pub(super) keys: KeysRead,
    /// Tokens the last row covers.
    pub(super) last_cells: usize,
    pub(super) open: OpenRead,
}

impl LayerRead {
    pub(super) fn sealed(&self, landed: &[u8]) -> SealedIndex {
        SealedIndex {
            keys: self.keys.keys(landed),
            last_cells: self.last_cells,
            open: self.open.rows(landed),
        }
    }
}

/// Key pages holding the short last blocks a pass of seals closed beside their tails, a
/// row apiece.
#[derive(Debug, Default)]
pub(super) struct ShortBlocks {
    /// Where the page in use begins in the landed bytes, and the page.
    page: Option<(usize, Tensor)>,
    used: usize,
}

impl ShortBlocks {
    /// Room for one more `d`-wide key, read as the next row of `keys`. Answers the
    /// addresses of its codes and of its scales, which the caller's launch writes before
    /// `reads` land.
    ///
    /// **Between forwards**, as every slot claim is.
    pub(super) fn next(
        &mut self,
        device: &Device,
        d: usize,
        reads: &mut HostReads,
        keys: &mut KeysRead,
    ) -> Result<(u64, u64)> {
        if self.page.is_none() || self.used == PAGE_BLOCKS {
            let mut made = alloc_key_pages(device, d, 1)?;
            let page = made.pop().expect("one page asked, one answered");
            let at = reads.add(&page, key_page_bytes(d))?;
            self.page = Some((at, page));
            self.used = 0;
        }
        let (at, page) = self.page.as_ref().expect("opened above");
        let row = self.used;
        self.used += 1;
        keys.chunks.push(Chunk {
            at: *at,
            rows: row..row + 1,
            layout: ChunkLayout::RowMajor,
        });
        Ok(key_addr(&[bytes_ptr(page)?], row, d))
    }
}

#[cfg(test)]
mod tests {
    use super::super::index_keys::scale_bytes;
    use super::*;

    fn keys(n: usize, d: usize, seed: usize) -> Q8Keys {
        let vals: Vec<f32> = (0..n * d)
            .map(|i| ((i * 7 + seed * 13) % 253) as f32 - 126.0)
            .collect();
        Q8Keys::quantize(&vals, d)
    }

    /// A key page holding `keys` in `layout`, `0xee` wherever it holds none.
    fn page(keys: &Q8Keys, layout: ChunkLayout) -> Result<Tensor> {
        let (d, rows) = (keys.dim, keys.n_rows());
        let mut bytes = vec![0xeeu8; key_page_bytes(d)];
        for j in 0..rows {
            for g in 0..d / CODE_GROUP {
                let from = j * d + g * CODE_GROUP;
                let to = match layout {
                    ChunkLayout::RowMajor => from,
                    ChunkLayout::Blocked => (g * rows + j) * CODE_GROUP,
                };
                bytes[to..to + CODE_GROUP].copy_from_slice(&keys.codes[from..from + CODE_GROUP]);
            }
        }
        let scales = scale_bytes(&keys.scales);
        let at = scale_plane_offset(d);
        bytes[at..at + scales.len()].copy_from_slice(&scales);
        let n = bytes.len();
        Tensor::from_vec(bytes, (n,), &Device::Cpu)
    }

    /// Two layers' keys, in both layouts and over more than one page, landed together:
    /// each comes back as the rows it was given, its dead rows left behind.
    #[test]
    fn layers_landed_together_hold_their_own_rows() -> Result<()> {
        let d = 32;
        let all = keys(PAGE_BLOCKS + 3, d, 1);
        let (codes, scales) = all.rows(0, PAGE_BLOCKS);
        let first = Q8Keys::from_planes(codes.to_vec(), scales.to_vec(), d).unwrap();
        let other = keys(5, d, 2);
        let open = Tensor::from_vec(vec![1.5f32, -2.0, 9.0, 9.0], (4,), &Device::Cpu)?;

        let mut reads = HostReads::default();
        let mut blocked = KeysRead::new(d);
        let layout = ChunkLayout::Blocked;
        blocked.page(&mut reads, &page(&first, layout)?, PAGE_BLOCKS, layout)?;
        let tail = page(&all.from_row(PAGE_BLOCKS), layout)?;
        blocked.page(&mut reads, &tail, 3, layout)?;
        let mut plain = KeysRead::new(d);
        let layout = ChunkLayout::RowMajor;
        plain.page(&mut reads, &page(&other, layout)?, 5, layout)?;
        let layer = LayerRead {
            keys: plain,
            last_cells: 2,
            open: OpenRead::new(&mut reads, &open, 2)?,
        };
        assert_eq!(blocked.n_rows(), PAGE_BLOCKS + 3);

        let landed = reads.land()?;
        assert_eq!(blocked.keys(&landed), all);
        let sealed = layer.sealed(&landed);
        assert_eq!((sealed.keys, sealed.last_cells), (other, 2));
        assert_eq!(sealed.open, vec![1.5, -2.0]);
        Ok(())
    }

    /// A short block's row is read out of the middle of the page it was closed in, after
    /// the rows of the tail it belongs to.
    #[test]
    fn a_short_block_follows_its_tail() -> Result<()> {
        let d = 32;
        let (tail, shorts) = (keys(2, d, 3), keys(3, d, 4));
        let mut reads = HostReads::default();
        let mut read = KeysRead::new(d);
        let layout = ChunkLayout::RowMajor;
        read.page(&mut reads, &page(&tail, layout)?, 2, layout)?;
        let at = reads.add(&page(&shorts, layout)?, key_page_bytes(d))?;
        read.chunks.push(Chunk {
            at,
            rows: 1..2,
            layout,
        });
        let got = read.keys(&reads.land()?);
        let (codes, scales) = shorts.rows(1, 1);
        assert_eq!(got.codes, [&tail.codes[..], codes].concat());
        assert_eq!(got.scales, [&tail.scales[..], scales].concat());
        Ok(())
    }
}
