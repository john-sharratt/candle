//! Sections' signatures laid out as the gallery's pages, the shape the scan
//! kernels read (`docs/provenance_selection_v2.md` §9.7): each section starts
//! a page of 32 slots; a page holds each signed layer's region (its slots'
//! signs, 64 bytes each, then their level bits, 16 each), then the header
//! strip (16 bytes a slot: the scale bytes).

use candle_conversation::provenance::sig_v2::record::{LEVELS_AT, SIGNS_AT};
use candle_conversation::provenance::sig_v2::{SigRecord, SIG_LAYERS};

/// Slots a page.
pub const PAGE: usize = 32;
/// A page's region for one layer.
pub const REGION: usize = PAGE * 64 + PAGE * 16;
/// A page: every layer's region, then the header strip.
pub const PAGE_BYTES: usize = SIG_LAYERS * REGION + PAGE * 16;

/// The laid-out pages, and where each section's slots are.
pub struct Pages {
    pub bytes: Vec<u8>,
    /// Each page's scanned slots, a bit a slot.
    pub entry_slots: Vec<u32>,
    /// Each section's first slot and its tokens.
    pub sec_slot: Vec<i32>,
    pub sec_len: Vec<i32>,
}

impl Pages {
    /// Its pages.
    pub fn n_pages(&self) -> usize {
        self.entry_slots.len()
    }
}

/// `sections` laid out, each from a fresh page, in order.
pub fn lay_out(sections: &[Vec<SigRecord>]) -> Pages {
    let n_pages: usize = sections.iter().map(|s| s.len().div_ceil(PAGE)).sum();
    let mut pages = Pages {
        bytes: vec![0u8; n_pages * PAGE_BYTES],
        entry_slots: Vec::with_capacity(n_pages),
        sec_slot: Vec::with_capacity(sections.len()),
        sec_len: Vec::with_capacity(sections.len()),
    };
    let mut p = 0usize;
    for toks in sections {
        pages.sec_slot.push((p * PAGE) as i32);
        pages.sec_len.push(toks.len() as i32);
        for chunk in toks.chunks(PAGE) {
            let page = &mut pages.bytes[p * PAGE_BYTES..(p + 1) * PAGE_BYTES];
            for (slot, rec) in chunk.iter().enumerate() {
                let head = SIG_LAYERS * REGION + slot * 16;
                page[head..head + 16].copy_from_slice(&rec.0[..16]);
                for l in 0..SIG_LAYERS {
                    let region = l * REGION;
                    page[region + slot * 64..region + slot * 64 + 64]
                        .copy_from_slice(&rec.0[SIGNS_AT + 64 * l..SIGNS_AT + 64 * (l + 1)]);
                    let lv = region + PAGE * 64 + slot * 16;
                    page[lv..lv + 16]
                        .copy_from_slice(&rec.0[LEVELS_AT + 16 * l..LEVELS_AT + 16 * (l + 1)]);
                }
            }
            pages.entry_slots.push(if chunk.len() == PAGE {
                u32::MAX
            } else {
                (1u32 << chunk.len()) - 1
            });
            p += 1;
        }
    }
    pages
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each section starts a page; a part page scans its first slots**: 40
    /// and 32 tokens take pages 0–1 and 2, slots 0 and 64.
    #[test]
    fn each_section_starts_a_page() {
        let mut a = vec![SigRecord::default(); 40];
        a[33].0[0] = 7; // slot 33: page 1, slot 1's header
        let b = vec![SigRecord::default(); 32];
        let p = lay_out(&[a, b]);
        assert_eq!(p.n_pages(), 3);
        assert_eq!(p.entry_slots, vec![u32::MAX, 0xFF, u32::MAX]);
        assert_eq!((p.sec_slot, p.sec_len), (vec![0, 64], vec![40, 32]));
        assert_eq!(p.bytes[PAGE_BYTES + SIG_LAYERS * REGION + 16], 7);
    }
}
