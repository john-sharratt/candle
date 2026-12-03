//! The guest block a device's expert zone sets aside at boot
//! (`docs/voice_ground_compaction.md` §3.1).
//!
//! A member that hosts a realtime guest — the voice parasite, on BlackWorld —
//! states the guest's ground in bytes before its model loads, and the expert
//! cache built on that device sets that many slots aside directly above the
//! pinned rows (`WeightZone::with_block`). The figure is the deployment's, read
//! once per load; a device nobody states one for has no block.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

fn blocks() -> &'static Mutex<HashMap<usize, usize>> {
    static BLOCKS: OnceLock<Mutex<HashMap<usize, usize>>> = OnceLock::new();
    BLOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// State the guest block for device `ordinal`: `bytes` of the expert zone the
/// next expert cache built there sets aside. Zero takes it away.
pub fn set_guest_block_bytes(ordinal: usize, bytes: usize) {
    let mut map = blocks().lock().unwrap_or_else(|e| e.into_inner());
    if bytes == 0 {
        map.remove(&ordinal);
    } else {
        map.insert(ordinal, bytes);
    }
}

/// The guest block stated for device `ordinal`, in bytes; zero when none was.
pub(crate) fn guest_block_bytes(ordinal: usize) -> usize {
    let map = blocks().lock().unwrap_or_else(|e| e.into_inner());
    map.get(&ordinal).copied().unwrap_or(0)
}

/// Slots a block of `bytes` takes at `slot_bytes` a slot: rounded up, since
/// the guest's ground must fit whole. Zero for no block, or for a zone with no
/// slot size (no device behind it).
pub(crate) fn guest_block_slots(bytes: usize, slot_bytes: usize) -> usize {
    if slot_bytes == 0 {
        return 0;
    }
    bytes.div_ceil(slot_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block rounds up to whole slots: ~7.6 GiB at Flash-Next's ~2.5 MiB
    /// slot, and a byte over a slot is a second slot.
    #[test]
    fn the_block_is_whole_slots_rounded_up() {
        let slot = 2_621_440;
        assert_eq!(guest_block_slots(0, slot), 0);
        assert_eq!(guest_block_slots(slot, slot), 1);
        assert_eq!(guest_block_slots(slot + 1, slot), 2);
        assert_eq!(guest_block_slots(7_782_000_000, slot), 2_969);
        assert_eq!(
            guest_block_slots(7_782_000_000, 0),
            0,
            "no slot size, no block"
        );
    }

    /// Stated per device, and zero takes it away.
    #[test]
    fn the_block_is_stated_per_device() {
        // An ordinal no other test uses: the map is the process's.
        set_guest_block_bytes(97, 1 << 30);
        assert_eq!(guest_block_bytes(97), 1 << 30);
        assert_eq!(guest_block_bytes(98), 0);
        set_guest_block_bytes(97, 0);
        assert_eq!(guest_block_bytes(97), 0);
    }
}
