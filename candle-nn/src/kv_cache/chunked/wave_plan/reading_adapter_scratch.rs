//! The bytes a prefill launch's reading-adapter scratch takes
//! (`docs/kv_reading_adapter.md` §3.3; `candle-kernels/src/reading_adapter_pool.cuh`,
//! `ra_prefill_carve`, lays it out region by region in the same order).
//!
//! Per row-split (a row's share of a split launch, one per row unsplit): the
//! running sum's snapshot, a full-width sum per class, each class's max and
//! the open run's snapshot max per thread slot, the classes present, and the
//! split's `(m, l)`. Per row: the merge's projections `A·x_c` per class, the
//! carry a chunked launch hands between key windows, and the union of the
//! row's classes. The merged sums overwrite the class sums of the row's first
//! split, so they take nothing of their own.

use super::*;

/// The classes a corrected token falls in (`prefill_utils::CLASSES`).
pub const READING_ADAPTER_CLASSES: usize = 30;
/// The most threads a kernel spreads one row's dims over (`RA_SLOTS`).
pub const READING_ADAPTER_SLOTS: usize = 32;
/// The widest core rank the kernels take (`RA_RANK_MAX`).
pub const READING_ADAPTER_RANK_MAX: usize = 32;
/// Each region's alignment in the carve.
pub const READING_ADAPTER_ALIGN: usize = 256;

fn region(bytes: usize) -> usize {
    bytes.div_ceil(READING_ADAPTER_ALIGN) * READING_ADAPTER_ALIGN
}

/// The scratch of a launch of `rows` rows and `row_splits` row-splits at
/// `head_dim`, in the kernel's region order.
pub fn reading_adapter_scratch_bytes(rows: usize, row_splits: usize, head_dim: usize) -> usize {
    let (c, s) = (READING_ADAPTER_CLASSES, READING_ADAPTER_SLOTS);
    [
        row_splits * head_dim * 4,               // snap
        row_splits * c * head_dim * 4,           // acc
        row_splits * c * s * 4,                  // cls_m
        row_splits * 4,                          // present
        rows * c * READING_ADAPTER_RANK_MAX * 4, // u
        row_splits * 2 * 4,                      // ml
        rows * 2 * 4,                            // carry
        row_splits * s * 4,                      // snap_m
        rows * 4,                                // cls_union
    ]
    .into_iter()
    .map(region)
    .sum()
}

/// The scratch of the class bias's row biases for a launch of `rows` rows
/// (`candle-kernels/src/reading_adapter_cbias.cuh`): a half per row for the
/// uncorrected class and each of the 30, one region.
pub fn reading_adapter_bias_bytes(rows: usize) -> usize {
    region(rows * (READING_ADAPTER_CLASSES + 1) * 2)
}

/// The scratch the plan prices for a prefill group of `prefill_rows` tokens
/// under `geometry`: one row per token and query head. A class core's rows
/// keep class sums, their row-splits the most a split launch of the device
/// holds when that is more; the class bias's keep their biases alone.
pub fn reading_adapter_prefill_bytes(geometry: &ModelGeometry, prefill_rows: usize) -> usize {
    let rows = prefill_rows * geometry.n_head;
    match geometry.reading_adapter {
        Some(_) if prefill_rows == 0 => 0,
        Some(ra) if ra.class_sums => {
            reading_adapter_scratch_bytes(rows, rows.max(ra.split_rows), geometry.head_dim)
        }
        Some(_) => reading_adapter_bias_bytes(rows),
        None => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests_fixtures::tests::gated_partial_rotary;
    use super::*;

    /// **A stack with an adapter prices its prefill's scratch and its class
    /// tables, and one without prices neither**: 4 tokens over 8 query heads
    /// is 32 rows, split rows 5,248 at most, at head dim 256; the tables are
    /// two `u64` a row and an alignment.
    #[test]
    fn an_installed_adapter_prices_its_buffers() {
        let plain = gated_partial_rotary();
        let g = ModelGeometry {
            reading_adapter: Some(ReadingAdapterWidths {
                split_rows: 5248,
                class_sums: true,
            }),
            ..plain
        };
        let w = WaveWidth::prefill(4, 1);
        assert_eq!(
            WaveBuffer::ReadingAdapterScratch.bytes(&g, w),
            reading_adapter_scratch_bytes(32, 5248, 256)
        );
        assert_eq!(
            WaveBuffer::ReadingClassTables.bytes(&g, w),
            4 * 16 + BUMP_ALIGNMENT
        );
        assert_eq!(WaveBuffer::ReadingAdapterScratch.bytes(&plain, w), 0);
        assert_eq!(WaveBuffer::ReadingClassTables.bytes(&plain, w), 0);
        // A wide prefill's rows are its own row-splits.
        let wide = WaveWidth::prefill(1024, 1);
        assert_eq!(
            WaveBuffer::ReadingAdapterScratch.bytes(&g, wide),
            reading_adapter_scratch_bytes(8192, 8192, 256)
        );
        // The class bias keeps no class sums: 32 rows of 31 halves (1,984 B,
        // to 2,048) and its tables.
        let bias = ModelGeometry {
            reading_adapter: Some(ReadingAdapterWidths {
                split_rows: 0,
                class_sums: false,
            }),
            ..plain
        };
        assert_eq!(WaveBuffer::ReadingAdapterScratch.bytes(&bias, w), 2048);
        assert_eq!(
            WaveBuffer::ReadingClassTables.bytes(&bias, w),
            4 * 16 + BUMP_ALIGNMENT
        );
    }

    /// **The regions, at their alignment, in the kernel's order**: one row of
    /// one split at head dim 256 — 1 KiB of snapshot, 30 KiB of sums, 3,840 B
    /// of maxes (to 3,840), 4 B of mask (to 256), 3,840 B of projections, 8 B
    /// of `(m, l)` (to 256), 8 B of carry (to 256), 128 B of snapshot maxes (to
    /// 256), 4 B of union (to 256).
    #[test]
    fn one_rows_regions_sum_at_their_alignment() {
        assert_eq!(
            reading_adapter_scratch_bytes(1, 1, 256),
            1024 + 30_720 + 3840 + 256 + 3840 + 256 + 256 + 256 + 256
        );
        assert_eq!(reading_adapter_scratch_bytes(1, 1, 256), 40_704);
    }

    /// **The class bias's rows are 62 bytes each, one region**: one row is
    /// 62 B (to 256), 4,096 rows 253,952 B (already a multiple), none zero.
    #[test]
    fn the_class_bias_rows_are_a_half_per_class() {
        assert_eq!(reading_adapter_bias_bytes(1), 256);
        assert_eq!(reading_adapter_bias_bytes(4096), 253_952);
        assert_eq!(reading_adapter_bias_bytes(0), 0);
    }

    /// **Rows and row-splits scale their own regions**: 4,096 rows over 4,096
    /// row-splits at head dim 256 is every region at 4,096 times its row's
    /// bytes, each already a multiple of the alignment.
    #[test]
    fn a_prompts_scratch_is_its_rows_times_a_rows() {
        let rs = 4096 * (1024 + 30_720 + 3840 + 4 + 8 + 128);
        let r = 4096 * (3840 + 8 + 4);
        assert_eq!(reading_adapter_scratch_bytes(4096, 4096, 256), rs + r);
    }
}
