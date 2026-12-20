//! The bytes a prefill launch's class-bias scratch takes
//! (`docs/kv_placed_unmask.md` §9; `candle-kernels/src/reading_adapter_cbias.cuh`):
//! each row's bias per class, written once a launch ahead of the attention
//! that reads it.

use super::*;

/// The classes a corrected token falls in (`prefill_utils::CLASSES`).
pub const READING_ADAPTER_CLASSES: usize = 30;
/// The carve's alignment.
pub const READING_ADAPTER_ALIGN: usize = 256;

fn region(bytes: usize) -> usize {
    bytes.div_ceil(READING_ADAPTER_ALIGN) * READING_ADAPTER_ALIGN
}

/// The scratch of the class bias's row biases for a launch of `rows` rows
/// (`candle-kernels/src/reading_adapter_cbias.cuh`): a half per row for the
/// uncorrected class and each of the 30, one region.
pub fn reading_adapter_bias_bytes(rows: usize) -> usize {
    region(rows * (READING_ADAPTER_CLASSES + 1) * 2)
}

/// The scratch the plan prices for a prefill group of `prefill_rows` tokens
/// under `geometry`: one row per token and query head, on a stack that can
/// bind the class bias.
pub fn reading_adapter_prefill_bytes(geometry: &ModelGeometry, prefill_rows: usize) -> usize {
    if geometry.class_bias {
        reading_adapter_bias_bytes(prefill_rows * geometry.n_head)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests_fixtures::tests::gated_partial_rotary;
    use super::*;

    /// **A stack that can bind the class bias prices its prefill's row biases
    /// and its class tables, and one that cannot prices neither**: 4 tokens
    /// over 8 query heads is 32 rows of 31 halves (1,984 B, to 2,048); the
    /// tables are two `u64` a row and an alignment.
    #[test]
    fn the_class_bias_prices_its_buffers() {
        let plain = gated_partial_rotary();
        let g = ModelGeometry {
            class_bias: true,
            ..plain
        };
        let w = WaveWidth::prefill(4, 1);
        assert_eq!(WaveBuffer::ReadingAdapterScratch.bytes(&g, w), 2048);
        assert_eq!(
            WaveBuffer::ReadingClassTables.bytes(&g, w),
            4 * 16 + BUMP_ALIGNMENT
        );
        assert_eq!(WaveBuffer::ReadingAdapterScratch.bytes(&plain, w), 0);
        assert_eq!(WaveBuffer::ReadingClassTables.bytes(&plain, w), 0);
    }

    /// **The class bias's rows are 62 bytes each, one region**: one row is
    /// 62 B (to 256), 4,096 rows 253,952 B (already a multiple), none zero.
    #[test]
    fn the_class_bias_rows_are_a_half_per_class() {
        assert_eq!(reading_adapter_bias_bytes(1), 256);
        assert_eq!(reading_adapter_bias_bytes(4096), 253_952);
        assert_eq!(reading_adapter_bias_bytes(0), 0);
    }
}
