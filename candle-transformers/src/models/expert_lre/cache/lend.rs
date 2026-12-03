//! Lending the guest block out of the slot tables, and taking it back.
//!
//! The zone set the block aside at boot directly above the pinned rows
//! (`WeightZone::with_block`), inside the part of the zone no retraction reaches.
//! Lending trades the block's experts out by the retraction's own keep key
//! ([`ExpertCacheInner::keep_keys`]): the hottest move onto free or colder slots
//! outside the block, the rest are dropped, and the block becomes a gap the free
//! list and every eviction scan pass over. A pinned expert is never in the block —
//! the startup fill puts the pinned rows at `[0, P)` and nothing moves one — so
//! every expert the lend drops has a copy in the pack or the warm tier.
//!
//! The plan's bytes are the pipeline thread's to move, behind the same quiesce a
//! retraction runs under (`boundary.rs`).

use super::*;
use candle_nn::kv_cache::RetractPlan;

impl ExpertCacheInner {
    /// Plan the lend of the guest block, with the zone's bookkeeping applied.
    /// `None` when the zone has no block or it is already lent.
    pub(crate) fn lend_block(&mut self) -> Option<RetractPlan> {
        debug_assert!(
            self.zone
                .block()
                .all(|i| self.slot_to_key[i].is_none_or(|k| !self.is_pinned(k))),
            "a pinned expert stands in the guest block"
        );
        let (keep, evictable) = self.keep_keys();
        self.zone.lend(|i| keep[i], |i| evictable[i])
    }

    /// Take the lent block back: its slots join the free list again. Answers
    /// whether it was lent.
    pub(crate) fn return_block(&mut self) -> bool {
        debug_assert!(
            !self.zone.is_lent(self.zone.block().start)
                || self.zone.block().all(|i| self.slot_to_key[i].is_none()),
            "a lent slot names an expert"
        );
        self.zone.return_lent()
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests_scores::tests::occupy;
    use super::*;

    /// One model of 48 rows of one expert: two pinned rows at slots `[0, 2)`,
    /// the guest block at `[2, 4)`, ten slots in all.
    fn cache() -> ExpertCacheInner {
        let inner = ExpertCacheInner::new(
            WeightZone::new(1 << 30, 4096, 10, 10, 4).with_block(2, 2),
            CardModels::one(48, 1),
        );
        assert_eq!(
            inner.pinned_slots(),
            2,
            "the fixture prices two pinned rows"
        );
        inner
    }

    /// **The lend keeps the hottest experts wherever they stood.** The block's
    /// hot expert (slot 2, 9.0) displaces the coldest unpinned survivor outside
    /// it (slot 9, 0.1); its cold one (slot 3, 0.05) is colder than every other
    /// survivor and is dropped. The pinned rows, however cold, are never touched.
    #[test]
    fn the_lend_trades_the_block_by_the_retraction_s_key() {
        let mut inner = cache();
        occupy(&mut inner, 0, 0, 0, 0, 0.0); // pinned, coldest of all
        occupy(&mut inner, 1, 1, 0, 1, 0.0); // pinned
        occupy(&mut inner, 2, 10, 0, 2, 9.0); // block, hot
        occupy(&mut inner, 3, 11, 0, 3, 0.05); // block, cold
        for slot in 4..9 {
            occupy(&mut inner, slot, 8 + slot, 0, slot as u32, 5.0);
        }
        occupy(&mut inner, 9, 30, 0, 9, 0.1); // the coldest survivor

        let plan = inner.lend_block().expect("a block to lend");
        assert_eq!(plan.relocate, vec![(2, 9)]);
        assert_eq!(plan.displace, vec![9]);
        assert_eq!(plan.evict, vec![3]);
        assert_eq!(inner.zone.lent(), 2);
        assert!(inner.lend_block().is_none(), "lent once");
    }

    /// **Paused, a concession stops above the block.** The drain's floor is the
    /// pinned rows plus the block, and the zone holds it there lent or not.
    #[test]
    fn a_paused_concession_keeps_the_pinned_rows_and_the_block() {
        let mut inner = cache();
        assert_eq!(inner.paused_floor(), 4);
        inner.retract_zone(0, ZoneFloor::Paused);
        assert_eq!(inner.zone.capacity(), 4);
        assert_eq!(inner.zone.stated_floor(), 6, "serving: four plus the block");
    }

    /// **Return.** The block's slots are free again and the next installs take
    /// them first.
    #[test]
    fn a_returned_block_is_refilled_first() {
        let mut inner = cache();
        for slot in 0..10 {
            occupy(&mut inner, slot, slot, 0, slot as u32, 1.0);
        }
        let plan = inner.lend_block().unwrap();
        for &d in &plan.displace {
            inner.evict(d);
        }
        for &e in &plan.evict {
            inner.evict(e);
        }
        assert!(inner.take_free().is_none(), "the gap is not handed out");
        assert!(inner.return_block());
        assert_eq!(inner.take_free(), Some(2));
        assert_eq!(inner.take_free(), Some(3));
    }
}
