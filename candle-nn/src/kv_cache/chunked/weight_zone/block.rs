//! The block a realtime guest borrows from the zone's fixed prefix.
//!
//! The zone has a part no retraction reaches: a retraction takes a suffix of the
//! index space and stops at a floor, so the slots below the floor never move. A
//! block set aside there ([`WeightZone::with_block`]) is counted in that floor
//! and otherwise is ordinary slots: the free list hands them out, the cache fills
//! them and the temperature gradient sorts them like any other.
//!
//! Lent ([`WeightZone::lend`]), the block's experts are traded out by the same
//! loop a retraction uses — the hottest onto free or colder slots outside it, the
//! rest dropped — and its slots become a gap: occupied, with no expert, off the
//! free list. Allocation, retraction and displacement all pass over the gap, so
//! no algorithm changes while it stands, and its addresses are the same every
//! time it is lent. Returned ([`WeightZone::return_lent`]), the slots are free
//! again, and they are among the lowest indices, so the next misses take them
//! first.
//!
//! `capacity` stays the index space throughout: the boundary the KV side is told
//! is computed from it, so lending moves no boundary. What the zone can hold
//! experts in is `capacity − lent` ([`WeightZoneStats::expert_capacity_bytes`]).

use super::*;

impl WeightZone {
    /// Set aside slots `[start, start + len)` as the block, and raise the floor
    /// by `len`.
    ///
    /// `start` is the first slot above the pinned rows, so the block sits in the
    /// zone's fixed prefix: the pinned rows still fill `[0, start)` first, and
    /// the floor that keeps the pinned rows plus a working layer keeps the
    /// block too. Called once, before anything is allocated.
    pub fn with_block(mut self, start: usize, len: usize) -> Self {
        assert_eq!(
            self.live, 0,
            "the block is set aside before the zone holds anything"
        );
        self.block = start..start + len;
        self.floor += len;
        self
    }

    /// The block's slot indices; empty when none was set aside.
    pub fn block(&self) -> Range<usize> {
        self.block.clone()
    }

    /// Slots lent out: the block's length while it is lent, zero otherwise.
    pub fn lent(&self) -> usize {
        if self.lent {
            self.block.len()
        } else {
            0
        }
    }

    /// Whether slot `i` is part of the lent block.
    pub fn is_lent(&self, i: usize) -> bool {
        self.lent && self.block.contains(&i)
    }

    /// Lend the block: move its experts out and leave its slots a gap.
    ///
    /// The plan has a retraction's shape and is traded by the same loop and the
    /// same `score` and `displaceable`, with the block's occupied slots as the
    /// doomed set and every slot outside it as ground that survives. So the zone
    /// keeps the hottest experts and loses the coldest, wherever they stood —
    /// the set a retraction of the block's length would leave.
    ///
    /// The bookkeeping is applied here; the caller performs the plan on the
    /// bytes. `None` when there is no block, it is already lent, or the zone
    /// does not reach it (a zone that opened below its floor).
    pub fn lend<K: PartialOrd>(
        &mut self,
        score: impl Fn(usize) -> K,
        displaceable: impl Fn(usize) -> bool,
    ) -> Option<RetractPlan> {
        if self.lent || self.block.is_empty() || self.block.end > self.capacity {
            return None;
        }
        let block = self.block.clone();
        let doomed: Vec<usize> = block.clone().filter(|&i| self.occupied[i]).collect();
        let plan = self.trade(doomed, |i| !block.contains(&i), score, displaceable);
        for i in block {
            self.occupied[i] = true;
        }
        self.lent = true;
        self.rebuild_free();
        Some(plan)
    }

    /// Take the block back: its slots are free again, at their own indices.
    /// Answers whether it was lent.
    pub fn return_lent(&mut self) -> bool {
        if !self.lent {
            return false;
        }
        self.lent = false;
        for i in self.block.clone() {
            self.occupied[i] = false;
        }
        self.rebuild_free();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SLOT: usize = 3 * 1024 * 1024;
    const END: u64 = 0x8000_0000;

    /// Two pinned slots `[0, 2)`, the block `[2, 5)`, a serving floor of seven
    /// without it.
    fn zone(capacity: usize) -> WeightZone {
        WeightZone::new(END, SLOT, capacity, capacity, 7).with_block(2, 3)
    }

    fn full(capacity: usize) -> WeightZone {
        let mut z = zone(capacity);
        for _ in 0..capacity {
            z.alloc().unwrap();
        }
        z
    }

    /// **The pinned rows stay first, the block follows them.** Allocation
    /// takes the lowest free index, so a fill in fill order puts the first two
    /// tenants at `[0, 2)` and the next three in the block, exactly as a zone
    /// without a block fills those indices.
    #[test]
    fn the_fill_puts_the_pinned_rows_first_and_the_block_after_them() {
        let mut z = zone(12);
        let taken: Vec<usize> = (0..5).map(|_| z.alloc().unwrap()).collect();
        assert_eq!(taken, vec![0, 1, 2, 3, 4]);
        assert_eq!(z.block(), 2..5);
    }

    /// **Both floors count the block.** The serving floor is the stated floor
    /// plus the block; a paused retraction stated at the pinned rows plus the
    /// block stops there, and one stated below the block still stops at its
    /// end — lent or not.
    #[test]
    fn no_retraction_reaches_the_block_lent_or_not() {
        let mut z = zone(20);
        assert_eq!(z.stated_floor(), 10, "seven plus the block");
        z.retract_to(0, |_| 0.0, |_| true);
        assert_eq!(z.capacity(), 10, "the serving floor");

        let mut z = zone(20);
        z.retract_within(0, 5, |_| 0.0, |_| true);
        assert_eq!(z.capacity(), 5, "the paused floor: pinned rows plus block");

        let mut z = zone(20);
        z.retract_within(0, 2, |_| 0.0, |_| true);
        assert_eq!(
            z.capacity(),
            5,
            "a floor stated below the block stops at it"
        );

        let mut z = zone(20);
        z.lend(|_| 0.0, |_| true).unwrap();
        z.retract_within(0, 0, |_| 0.0, |_| true);
        assert_eq!(z.capacity(), 5, "lent, the block still stands");
        assert_eq!(z.lent(), 3);
    }

    /// **The lend plan, against raw slot indices.** Slots 0 and 1 are pinned
    /// (not displaceable); the block is `[2, 5)`; slot 9 is free.
    ///
    /// Doomed hottest first: 2 (9.0), 4 (5.0), 3 (0.15). Slot 2 takes the free
    /// slot 9. Survivors outside the block coldest first: 11 (0.1), 8 (0.2), ….
    /// 4 (5.0) displaces 11; 3 (0.15) does not outrank 8 (0.2), so it is
    /// evicted and the trade ends.
    #[test]
    fn lending_moves_the_hottest_out_and_drops_the_rest() {
        let mut z = full(12);
        z.release(9);
        let scores = [
            100.0, 100.0, 9.0, 0.15, 5.0, 3.0, 0.5, 4.0, 0.2, 0.0, 6.0, 0.1,
        ];
        let plan = z.lend(|i| scores[i], |i| i >= 2).unwrap();

        assert_eq!(plan.relocate, vec![(2, 9), (4, 11)]);
        assert_eq!(plan.displace, vec![11]);
        assert_eq!(plan.evict, vec![3]);
        for (from, to) in &plan.relocate {
            assert!((2..5).contains(from), "a source outside the block");
            assert!(!(2..5).contains(to), "a destination inside the block");
        }
        assert!(
            !plan.displace.iter().any(|&d| d < 2),
            "a pinned slot was displaced"
        );

        assert_eq!(z.live(), 9, "eleven experts, one displaced, one evicted");
        assert_eq!(z.lent(), 3);
        assert_eq!(z.free_count(), 0);
        assert_eq!(z.live() + z.free_count() + z.lent(), z.capacity());
        for i in 2..5 {
            assert!(z.is_occupied(i) && z.is_lent(i), "slot {i} is not the gap");
        }
    }

    /// **The gap.** While the block is lent, allocation never hands a block
    /// slot out, a retraction neither relocates into one nor displaces one, and
    /// a release of one is ignored.
    #[test]
    fn allocation_and_retraction_pass_over_the_gap() {
        let mut z = zone(16);
        z.lend(|_| 0.0, |_| true).unwrap();
        let taken: Vec<usize> = std::iter::from_fn(|| z.alloc()).collect();
        assert_eq!(taken, [0, 1].into_iter().chain(5..16).collect::<Vec<_>>());

        z.release(3);
        assert!(z.is_lent(3), "a release of a lent slot is ignored");
        assert_eq!(z.free_count(), 0);

        // Free two slots below the frontier, then retract with a hot suffix:
        // the free slots and the coldest survivors take it, never the gap.
        z.release(1);
        z.release(6);
        let scores = |i: usize| if i >= 12 { 10.0 } else { 0.1 };
        let plan = z.retract_to(12, scores, |_| true);
        assert_eq!(plan.relocate[..2], [(12, 1), (13, 6)]);
        for &(_, to) in &plan.relocate {
            assert!(!(2..5).contains(&to), "relocated into the gap");
        }
        assert!(!plan.displace.iter().any(|d| (2..5).contains(d)));
        assert_eq!(z.lent(), 3);
        assert_eq!(z.live() + z.free_count() + z.lent(), z.capacity());
    }

    /// **Return.** The block's slots are free again and, being the lowest free
    /// indices, are the next ones taken.
    #[test]
    fn a_returned_block_is_taken_first() {
        let mut z = full(12);
        z.lend(|_| 0.0, |i| i >= 2).unwrap();
        assert!(z.return_lent());
        assert!(!z.return_lent(), "returned once");
        assert_eq!(z.lent(), 0);
        assert_eq!(z.free_count(), 3);
        assert_eq!(z.alloc(), Some(2));
        assert_eq!(z.alloc(), Some(3));
        assert_eq!(z.alloc(), Some(4));
        assert_eq!(z.alloc(), None);
    }

    /// **Capacity stays physical.** Lending moves no boundary: the index space
    /// and the frontier the KV side is told are as they were, and only the
    /// expert capacity falls, by exactly the block.
    #[test]
    fn lending_leaves_the_capacity_and_the_boundary_alone() {
        let mut z = full(12);
        let (capacity, boundary) = (z.capacity(), z.frontier_for_capacity());
        let before = z.stats();
        z.lend(|_| 0.0, |_| true).unwrap();
        let after = z.stats();
        assert_eq!(z.capacity(), capacity);
        assert_eq!(z.frontier_for_capacity(), boundary);
        assert_eq!(after.lent, 3);
        assert_eq!(after.capacity_bytes(), before.capacity_bytes());
        assert_eq!(
            before.expert_capacity_bytes() - after.expert_capacity_bytes(),
            3 * SLOT
        );
        z.return_lent();
        assert_eq!(z.stats().lent, 0);
        assert_eq!(
            z.stats().expert_capacity_bytes(),
            before.expert_capacity_bytes()
        );
    }

    /// A zone with no block, a block already lent, and a zone that does not
    /// reach its block have nothing to lend.
    #[test]
    fn nothing_to_lend_is_none() {
        let mut plain = WeightZone::new(END, SLOT, 12, 12, 7);
        assert!(plain.lend(|_| 0.0, |_| true).is_none());

        let mut z = zone(12);
        assert!(z.lend(|_| 0.0, |_| true).is_some());
        assert!(z.lend(|_| 0.0, |_| true).is_none(), "already lent");

        let mut short = WeightZone::new(END, SLOT, 4, 12, 7).with_block(2, 3);
        assert!(
            short.lend(|_| 0.0, |_| true).is_none(),
            "the zone stops at 4"
        );
    }

    /// Every slot is live, free or lent, through any mix of allocation,
    /// release, growth, retraction, lending and return — and the gap is never
    /// handed out or retracted.
    #[test]
    fn every_slot_is_live_free_or_lent() {
        let mut z = WeightZone::new(END, SLOT, 16, 32, 6).with_block(2, 4);
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for step in 0..6000 {
            match next() % 7 {
                0 | 1 => {
                    if let Some(i) = z.alloc() {
                        assert!(!z.is_lent(i), "handed out the gap at step {step}");
                    }
                }
                2 => z.release((next() % 32) as usize),
                3 => {
                    let c = (next() % 33) as usize;
                    let plan = z.retract_to(c, |i| (i % 7) as f32, |i| i % 2 == 0);
                    assert!(
                        plan.relocate.iter().all(|&(_, to)| !z.is_lent(to)),
                        "relocated into the gap at step {step}"
                    );
                }
                4 => {
                    z.grow_to((next() % 33) as usize);
                }
                5 => {
                    z.lend(|i| (i % 5) as f32, |i| i >= 2);
                }
                _ => {
                    z.return_lent();
                }
            }
            assert!(
                z.capacity() >= z.block().end,
                "the block was cut at step {step}"
            );
            assert_eq!(
                z.live() + z.free_count() + z.lent(),
                z.capacity(),
                "slot accounting broke at step {step}"
            );
        }
    }
}
