//! A piece moved is moved for every holder, told of it or not.
//!
//! The holders here are clones nobody sweeps: what a move must not depend on is
//! knowing them.

#[cfg(test)]
mod tests {
    use std::thread;

    use super::super::tests_support::tests::{float_key, standing_arena};
    use super::super::*;

    /// Every holder reads the new place after one move, and the slot left is the
    /// next one claimed.
    #[test]
    fn a_move_is_seen_by_every_holder_and_frees_the_slot_it_left() {
        let pool = ChunkGidPool::new();
        let key = float_key();
        let from_arena = standing_arena(&pool, key);
        let to_arena = standing_arena(&pool, key);
        let told = pool.allocate_from_arena(key, from_arena).unwrap();
        let never_told = told.clone();
        let was = told.raw();
        assert_eq!(was, (from_arena * GID_STRIDE) as i64);

        let slot = pool.claim_slot_in(key, to_arena).unwrap();
        let now = slot.raw();
        assert_eq!(now, (to_arena * GID_STRIDE) as i64);
        assert!(pool.move_piece(key, was, slot));

        assert_eq!((told.raw(), never_told.raw()), (now, now));
        assert_eq!(never_told.strong_count(), 2);
        assert_eq!(pool.live_slots(key), 1);
        let next = pool.allocate_from_arena(key, from_arena).unwrap();
        assert_eq!(next.raw(), was);
        assert_eq!((told.raw(), never_told.raw()), (now, now));
    }

    /// The last drop after a move frees the slot moved to, and only that.
    #[test]
    fn the_last_drop_frees_where_the_piece_stands_now() {
        let pool = ChunkGidPool::new();
        let key = float_key();
        let from_arena = standing_arena(&pool, key);
        let to_arena = standing_arena(&pool, key);
        let held = pool.allocate_from_arena(key, from_arena).unwrap();
        let slot = pool.claim_slot_in(key, to_arena).unwrap();
        let now = slot.raw();
        assert!(pool.move_piece(key, held.raw(), slot));
        drop(held);
        assert_eq!(pool.live_slots(key), 0);
        assert_eq!(pool.allocate_from_arena(key, to_arena).unwrap().raw(), now);
    }

    /// A piece let go of between the plan and the move is not moved, and the slot
    /// claimed for it is free again.
    #[test]
    fn a_piece_that_went_first_leaves_the_claimed_slot_free() {
        let pool = ChunkGidPool::new();
        let key = float_key();
        let from_arena = standing_arena(&pool, key);
        let to_arena = standing_arena(&pool, key);
        let held = pool.allocate_from_arena(key, from_arena).unwrap();
        let was = held.raw();
        let slot = pool.claim_slot_in(key, to_arena).unwrap();
        assert_eq!(pool.live_slots(key), 2);
        drop(held);
        assert!(!pool.move_piece(key, was, slot));
        assert_eq!(pool.live_slots(key), 0);
    }

    /// Clones made and dropped on other threads while the piece moves back and
    /// forth: every read is one of its two places, and nothing is left held.
    #[test]
    fn holders_come_and_go_while_a_piece_moves() {
        let pool = ChunkGidPool::new();
        let key = float_key();
        let a = standing_arena(&pool, key);
        let b = standing_arena(&pool, key);
        let held = pool.allocate_from_arena(key, a).unwrap();
        let places = [(a * GID_STRIDE) as i64, (b * GID_STRIDE) as i64];
        thread::scope(|s| {
            for _ in 0..4 {
                let mine = held.clone();
                s.spawn(move || {
                    for _ in 0..20_000 {
                        let c = mine.clone();
                        assert!(places.contains(&c.raw()));
                    }
                });
            }
            for i in 0..2_000 {
                let slot = pool.claim_slot_in(key, [b, a][i % 2]).unwrap();
                assert_eq!(slot.raw(), places[(i + 1) % 2]);
                assert!(pool.move_piece(key, places[i % 2], slot));
            }
        });
        assert_eq!((held.raw(), held.strong_count()), (places[0], 1));
        drop(held);
        assert_eq!(pool.live_slots(key), 0);
    }

    /// The last drops race the moves: each piece ends freed exactly once.
    #[test]
    fn last_drops_racing_moves_free_each_slot_once() {
        let pool = ChunkGidPool::new();
        let key = float_key();
        let a = standing_arena(&pool, key);
        let b = standing_arena(&pool, key);
        for _ in 0..20 {
            let held: Vec<ChunkGid> = (0..500)
                .map(|_| pool.allocate_from_arena(key, a).unwrap())
                .collect();
            let places: Vec<i64> = held.iter().map(ChunkGid::raw).collect();
            thread::scope(|s| {
                s.spawn(move || drop(held));
                for &from in &places {
                    let slot = pool.claim_slot_in(key, b).unwrap();
                    pool.move_piece(key, from, slot);
                }
            });
            assert_eq!(pool.live_slots(key), 0);
        }
    }
}
