//! Turns a reader has let go of: the calibration questions the live scan's
//! ranking cut leaves out (`docs/calibration_ranking.md` §7), given up at the
//! arena's next index build so their ground goes back to the span.
//!
//! A turn the live scan stops reading otherwise stands until its keep time
//! runs out ([`super::eviction::past_keep`]), and with no keep time set — a card
//! under no pressure — that is never: a question cut on the first scan after a
//! rank lands would hold its pages for the life of the process. The scan names
//! what it cut here, and the arena drops each one it holds that nothing has
//! pinned. A reader that wants one again uploads it again, as for any turn not
//! resident.

use std::collections::HashSet;
use std::sync::Mutex;

use super::*;

/// The turns let go of since the arena last looked.
static RELEASED: Mutex<Option<HashSet<StreamId>>> = Mutex::new(None);

/// Let go of `sids`: the arena gives up each it holds unpinned at its next
/// index build.
pub fn release(sids: impl IntoIterator<Item = StreamId>) {
    let mut set = RELEASED.lock().unwrap_or_else(|e| e.into_inner());
    set.get_or_insert_with(HashSet::new).extend(sids);
}

/// Every turn let go of since the last call, emptied.
fn take_released() -> HashSet<StreamId> {
    RELEASED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default()
}

impl GalleryArena {
    /// Give up every turn let go of ([`release`]) that this arena holds and
    /// nothing has pinned or leased. Returns the bytes freed.
    pub(super) fn evict_released(&self) -> u64 {
        let released = take_released();
        if released.is_empty() {
            return 0;
        }
        let mut res = self.residency.lock().unwrap_or_else(|e| e.into_inner());
        let gone: Vec<StreamId> = released
            .iter()
            .copied()
            .filter(|sid| res.get(sid).is_some_and(|rt| rt.pinned == 0) && !self.leased(sid))
            .collect();
        if gone.is_empty() {
            return 0;
        }
        self.note_change();
        let mut freed = 0u64;
        for sid in &gone {
            if let Some(rt) = res.remove(sid) {
                freed += self.run_bytes(&rt);
                self.residency_gen.fetch_add(1, Ordering::Relaxed);
            }
        }
        tracing::info!(
            target: "candle_conversation::provenance",
            turns = gone.len(),
            freed_mib = freed >> 20,
            kept = res.len(),
            "gallery gave up the turns its readers let go of"
        );
        freed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **What is let go of is taken once**: a released turn is in the next
    /// take, and a take after it no longer holds it.
    #[test]
    fn what_is_let_go_of_is_taken_once() {
        let sid = StreamId(0x5eed_0001_dead_beef);
        release([sid, sid]);
        assert!(take_released().contains(&sid));
        assert!(!take_released().contains(&sid));
    }
}
