//! How much host RAM the PLE row cache's arena takes on this machine.
//!
//! §0.1 sized the cache at 2 GB: ~12.6M quantized rows of a 320M-row table,
//! the figure for the 16 GB-class machines the table was first held on. A
//! row the cache does not hold is a direct read off the drive on the forward's
//! thread, and the drive answers scattered reads at tens of thousands a second
//! at best (BlackWorld, 2026-12-22: ~25k a second off its striped Gen5 pair,
//! ~6k off its system drive), so on a machine with RAM to spare every row
//! held is a read the forward does not wait on. The arena is one share of the
//! machine's RAM, never less than §0.1's figure and never more than the table.
//!
//! It is pageable and reserved, like the table's other live bytes, through
//! [`super::loader::offloaded_bytes`]: the host budget counts it out of the
//! warm tiers' pool before the expert tier pins anything.

use candle::vram::total_physical_ram;

/// One part in this many of host RAM is the PLE row cache's.
pub const PLE_CACHE_SHARE: u64 = 12;

/// A table of at most one part in this many of host RAM is held whole
/// (`super::ple_resident`): held, no row is ever read off the drive by a step,
/// which is worth more of the machine than a cache of the same table is.
pub const PLE_RESIDENT_SHARE: u64 = 8;

/// §0.1's figure, the smallest arena: 2 GiB.
pub const PLE_CACHE_MIN: u64 = 2 << 30;

/// The arena on a machine of `total` bytes of host RAM for a table of
/// `table` bytes: the table where the machine holds it whole
/// ([`PLE_RESIDENT_SHARE`]), else [`PLE_CACHE_SHARE`]th of the RAM, at least
/// [`PLE_CACHE_MIN`], at most the table.
pub fn ple_cache_bytes_for(total: u64, table: u64) -> u64 {
    if table <= total / PLE_RESIDENT_SHARE {
        return table;
    }
    (total / PLE_CACHE_SHARE).max(PLE_CACHE_MIN).min(table)
}

/// [`ple_cache_bytes_for`] on this machine; a machine whose RAM cannot be read
/// takes [`PLE_CACHE_MIN`].
pub fn ple_cache_bytes(table: u64) -> u64 {
    ple_cache_bytes_for(total_physical_ram().unwrap_or(0), table)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// **The arena is a twelfth of the machine, floored at §0.1's 2 GiB and
    /// held to the table.** BlackWorld's 186 GiB gives 15.5 GiB; WhiteWorld's
    /// 64 GiB, 5⅓; the 31.5 GiB laptop, 2.625; a 16 GiB box keeps the 2 GiB
    /// floor; a table smaller than its share is held whole and no more.
    #[test]
    fn the_arena_is_a_share_of_the_machine() {
        let table = 54 * GIB;
        assert_eq!(ple_cache_bytes_for(186 * GIB, table), 15 * GIB + GIB / 2);
        assert_eq!(ple_cache_bytes_for(64 * GIB, table), 64 * GIB / 12);
        assert_eq!(
            ple_cache_bytes_for(31 * GIB + GIB / 2, table),
            2 * GIB + 5 * GIB / 8
        );
        assert_eq!(ple_cache_bytes_for(16 * GIB, table), PLE_CACHE_MIN);
        assert_eq!(ple_cache_bytes_for(0, table), PLE_CACHE_MIN);
        assert_eq!(ple_cache_bytes_for(186 * GIB, GIB), GIB);
    }

    /// **BlackWorld holds Qwen4-35B's whole Q8_0 table.** Its 160 million rows
    /// of 136 bytes, 20.3 GiB, are past a twelfth of its RAM and within an
    /// eighth; WhiteWorld caches the same table.
    #[test]
    fn an_eighth_of_the_machine_holds_a_table_whole() {
        let table = 160_000_000 * 136;
        assert_eq!(ple_cache_bytes_for(186 * GIB, table), table);
        assert_eq!(ple_cache_bytes_for(64 * GIB, table), 64 * GIB / 12);
        assert_eq!(ple_cache_bytes_for(8 * table, table), table);
        assert_eq!(
            ple_cache_bytes_for(8 * table - 8, table),
            (8 * table - 8) / 12
        );
    }
}
