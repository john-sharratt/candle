//! The reading adapter's arguments to one attention launch
//! (`docs/kv_reading_adapter.md` §3.3, §3.4; `candle-kernels/src/reading_adapter.cuh`).
//!
//! A launch reads the adapter through two things: per slot, the device
//! address of that slot's class table — a byte per slice of its slice table
//! ([`slice_byte`]) — gathered into one device array of `num_slots`
//! addresses; and the layer's weights. Both are raw device addresses, like the
//! slot headers: the caller keeps what they point at alive until the launch
//! has run. A launch without an adapter passes none and runs the base kernels.
//!
//! The classes themselves are defined here, beside the byte the kernels read
//! them from: a corrected token's class is its section's ordinal band among
//! the corrected sections, its offset band in the section and whether the
//! section is a knowledge-base member.

#[cfg(feature = "cuda")]
use candle_kernels::paged_decode::AdapterWeightsFfi;

/// Ordinal bands: the 2nd placed section, the 3rd, the 4th–5th, the 6th–9th,
/// and later (ordinals count the corrected sections from 0).
pub const ORDINAL_EDGES: [usize; 5] = [0, 1, 2, 4, 8];
/// Offset bands: a section's first rows, its next, its body.
pub const OFFSET_EDGES: [usize; 3] = [0, 8, 32];
/// The classes a corrected token falls in (`RA_CLASSES`).
pub const CLASSES: usize = ORDINAL_EDGES.len() * OFFSET_EDGES.len() * 2;

/// `n`'s band among `edges`, the last edge at or below it.
pub fn band(n: usize, edges: &[usize]) -> usize {
    edges.iter().rposition(|&e| e <= n).unwrap_or(0)
}

/// The class, in `0..CLASSES`, of a token at `offset` in the corrected
/// section `ordinal`, of a section that is a member or not.
pub fn class_at(offset: usize, ordinal: usize, member: bool) -> usize {
    let ordinal = band(ordinal, &ORDINAL_EDGES);
    let offset = band(offset, &OFFSET_EDGES);
    (ordinal * OFFSET_EDGES.len() + offset) * 2 + usize::from(member)
}

/// The class table byte of a chunk of the corrected section `ordinal`, a
/// member or not, `first` when it is the section's first chunk:
/// `band(ordinal)·2 + member + 1`, bit 7 set on the first chunk. 0 is a chunk
/// that is not corrected.
pub fn slice_byte(ordinal: usize, member: bool, first: bool) -> u8 {
    let base = band(ordinal, &ORDINAL_EDGES) * 2 + usize::from(member) + 1;
    base as u8 | if first { 0x80 } else { 0 }
}

/// The class (`1..=CLASSES`, 0 for none) the kernels read for row `row` of a
/// chunk whose table byte is `b` (`ra_class`).
pub fn class_of_byte(b: u8, row: usize) -> usize {
    if b == 0 {
        return 0;
    }
    let base = usize::from(b & 0x7f) - 1;
    let (ord, member) = (base >> 1, base & 1);
    let off = if b & 0x80 != 0 {
        usize::from(row >= OFFSET_EDGES[1])
    } else {
        OFFSET_EDGES.len() - 1
    };
    (ord * OFFSET_EDGES.len() + off) * 2 + member + 1
}

/// The most row-splits a split prefill launch at `head_dim` holds on a device
/// of `sm_count` SMs: the launcher splits only a grid narrower than the card,
/// so its rows times its splits is at most its rows a block times its target
/// blocks an SM times the SMs (`i8_m_rows · i8_min_blocks` in
/// `candle-kernels/src/paged-prefill/paged_prefill_int8_kernel/prefill_helpers.cuh`:
/// eight warps over a 4-way output-dim split and 2 blocks an SM at head dim
/// 256, a 2-way split and 4 blocks below it). The reading adapter's prefill
/// scratch is priced at it (`ReadingAdapterWidths::split_rows`).
pub fn prefill_split_rows(head_dim: usize, sm_count: usize) -> usize {
    let (dim_split, min_blocks) = if head_dim >= 256 { (4, 2) } else { (2, 4) };
    (8 / dim_split) * 16 * min_blocks * sm_count
}

/// One attention launch's reading adapter, as device addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdapterLaunch {
    /// Device address of `[num_slots][2]` u64: each slot's class table — its
    /// device address and its length in bytes, a slice past it uncorrected;
    /// address 0 for a slot with none.
    pub slot_cls: u64,
    /// The layer's weights, all BF16 for the launch's head: `w_x` the
    /// full-rank map `[d, d]`, `a` the projection `[rank, d]`, `w_core` the
    /// class cores `[CLASSES, rank, d]`.
    pub w_x: u64,
    pub a: u64,
    pub w_core: u64,
    pub rank: usize,
    /// The class K offsets, BF16 `[n_kv_head, CLASSES, d]`, a corrected key's
    /// score biased by its class's (`docs/kv_placed_unmask_theory.md` §4); 0
    /// for none.
    pub cls_k: u64,
}

/// The kernel arguments of `adapter`: the class tables' array and the
/// weights, or none.
#[cfg(feature = "cuda")]
pub(super) fn adapter_args(adapter: Option<&AdapterLaunch>) -> (*const u64, AdapterWeightsFfi) {
    match adapter {
        Some(a) => (
            a.slot_cls as *const u64,
            AdapterWeightsFfi {
                w_x: a.w_x as *const core::ffi::c_void,
                a: a.a as *const core::ffi::c_void,
                w_core: a.w_core as *const core::ffi::c_void,
                rank: a.rank as i32,
                cls_k: a.cls_k as *const core::ffi::c_void,
            },
        ),
        None => (core::ptr::null(), AdapterWeightsFfi::NONE),
    }
}

#[cfg(test)]
mod tests {
    use candle_nn::kv_cache::READING_ADAPTER_CLASSES;

    use super::*;

    /// **A split launch's rows are its block's rows times its blocks an SM
    /// times the SMs**: 32 × 2 × 82 at head dim 256 on a 3090, 64 × 4 × 82
    /// below it.
    #[test]
    fn a_split_launch_holds_a_devices_rows() {
        assert_eq!(prefill_split_rows(256, 82), 5248);
        assert_eq!(prefill_split_rows(128, 82), 20_992);
    }

    /// **A chunk's byte gives each of its rows the class the token there
    /// has**: the first chunk's rows 0–7 and 8–31 two offset bands, every
    /// later chunk the body's; over every ordinal band and membership.
    #[test]
    fn a_chunks_byte_gives_its_rows_their_class() {
        for ordinal in [0, 1, 2, 3, 5, 9, 40] {
            for member in [false, true] {
                let first = slice_byte(ordinal, member, true);
                for row in 0..32 {
                    assert_eq!(
                        class_of_byte(first, row),
                        class_at(row, ordinal, member) + 1,
                        "first chunk, ordinal {ordinal}, member {member}, row {row}"
                    );
                }
                let body = slice_byte(ordinal, member, false);
                for row in [0, 17, 31] {
                    assert_eq!(
                        class_of_byte(body, row),
                        class_at(32 + row, ordinal, member) + 1
                    );
                }
            }
        }
        assert_eq!(class_of_byte(0, 5), 0);
    }

    /// **The bytes are the kernel's raw values**: the 2nd section's first
    /// chunk, a member, is band 0 · 2 + 1 + 1 with bit 7; the 6th's body, not
    /// a member, band 3 · 2 + 0 + 1.
    #[test]
    fn the_bytes_are_raw() {
        assert_eq!(slice_byte(0, true, true), 0x82);
        assert_eq!(slice_byte(4, false, false), 0x07);
        assert_eq!(CLASSES, 30);
    }

    /// **The plan prices the classes the kernels sum**: the wave plan's class
    /// count, which sizes the prefill scratch, is this one.
    #[test]
    fn the_plan_prices_these_classes() {
        assert_eq!(CLASSES, READING_ADAPTER_CLASSES);
    }
}
