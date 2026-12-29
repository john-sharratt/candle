//! The lock-free slot table of one arena.
//!
//! A slot's word is the piece that stands in it while it is occupied and its
//! free-list link while it is free, and a separate occupancy bit says which. The
//! references are counted by the piece (`piece`). Claims are gated to a single
//! popper, which keeps the recycle stack ABA-free, while frees only push and never
//! wait. A reader that sees a slot free never sees a stale piece, and a creation
//! window keeps a tombstoner off an arena whose creator has not yet claimed.

use super::*;

/// Per-arena slot table. Lives behind an `Arc` shared by every piece that stands
/// in this arena. Lock-free: all mutation is via atomics on `words[chunk_idx]`,
/// `occupancy`, and `recycle_head`/`hwm`.
#[derive(Debug)]
pub struct ArenaRefcounts {
    /// Dual-purpose per-slot word, disambiguated by the `occupancy` bit:
    ///   * **occupied** (`occupancy` bit set) → the **piece** that stands in the
    ///     slot, or [`NO_PIECE`] between its claim and its naming.
    ///   * **free** (`occupancy` bit clear) → the intrusive recycle-stack
    ///     **link**: the index of the next free slot, or `arena_chunks` for the
    ///     bottom of the stack.
    ///
    /// A walk that reads the bit and then the word can be passed by a free in
    /// between and read a link for a piece, so whoever takes a piece from here
    /// checks that it stands where it was found (`piece::stand_at`).
    pub(super) words: Vec<AtomicU32>,
    /// Occupancy: one BIT per slot, `set ⟺ slot is allocated`: the
    /// **authoritative** free/occupied discriminator, set on claim, cleared when
    /// the slot is freed, `fetch_or`/`fetch_and` so different bits of a word
    /// compose. Read by [`ArenaRefcounts::occupied_slots`] to enumerate live
    /// slots for a compaction census.
    pub(super) occupancy: Vec<AtomicU64>,
    /// Lock-free intrusive recycle stack of freed slots (Treiber). Links live
    /// in `words` (a free slot's word = next-free index, or `arena_chunks` =
    /// bottom). Packed head: low 32 bits = top slot index (`arena_chunks` ⇒
    /// empty), high 32 bits = ABA version tag. A free pushes its slot; alloc
    /// pops — both O(1), no scan, fragmentation-immune. Allocs are gated
    /// (single popper), so ABA can't actually arise; the tag is belt-and-braces.
    pub(super) recycle_head: AtomicU64,
    /// High-water mark: index of the next never-allocated slot. Fresh capacity
    /// comes from bumping this (so a new arena needs no O(A) free-list init —
    /// the "one range `[0, A)`"); only *freed* slots ride `recycle_head`.
    /// Written only by the gated allocator, so plain relaxed load/store.
    pub(super) hwm: AtomicU32,
    /// Number of currently-allocated slots in this arena. Maintained on each
    /// successful alloc/drop
    /// transition. Used by `try_tombstone` (arena is tombstoneable
    /// when `live == 0`) and diagnostics.
    pub(super) live: AtomicUsize,
    /// Pool-wide live counter, shared with [`ArenaPool::total_live`]
    /// and every other arena in the same per-format pool. Updated on
    /// the same `0 → 1` / `1 → 0` transitions as `live`, so
    /// `ArenaPool::total_live()` is an O(1) atomic load instead of a
    /// per-call sum across arenas.
    pub(super) pool_total_live: Arc<AtomicUsize>,
    /// Total chunk capacity of this arena (constant for the arena's
    /// lifetime, set at `register_arena` time).
    pub(super) arena_chunks: usize,
    /// Format key this arena was registered with, which `ChunkGid::route_key`
    /// answers with.
    pub(super) key: ArenaKey,
    /// Shared pool arena-capacity bitmap. `dec` sets this arena's bit on a
    /// full → non-full transition so the pool's `allocate_any` can find it via
    /// find-first-set instead of scanning every arena.
    pub(super) capacity: Arc<CapacityBitmap>,
    /// This arena's place in its pool's placement order — its region rank once
    /// [`ArenaPool::set_rank`] records it, [`unranked_place`] until then — and
    /// so the bit it owns in `capacity`.
    pub(super) place: AtomicUsize,
    /// Creation window guard: `true` from registration until the arena hands out
    /// its FIRST gid, or until its creator closes it explicitly with
    /// `ChunkGidPool::finish_creation` — which every creator that may not claim does
    /// (a stamp after its by-name claim, a compaction's provisioned arenas once built). `register_arena` releases the metadata lock before
    /// its caller allocates chunks or writes data, so a freshly-registered
    /// arena sits at `live == 0`, unprotected — and `try_tombstone` on another
    /// thread could free it (and recycle its INDEX to a different owner) while
    /// the creator is mid-allocation or mid-write. That is the "arena with
    /// active KV freed under an in-flight kernel" class: an illegal address
    /// when the memory unmaps, or silent cross-context KV contamination when
    /// the index/memory is re-tenanted. This flag closes the window at the
    /// ownership level: an arena is tombstoneable only after its creator has
    /// taken at least one slot (from then on `live > 0` protects it, and a
    /// later genuine drop to `live == 0` is legitimately reclaimable).
    /// Cleared with `Release` after the live increment; checked with `Acquire`
    /// before the live read, so observing `false` implies seeing `live ≥ 1`.
    pub(super) creation_pending: AtomicBool,
}

impl ArenaRefcounts {
    pub(super) fn new(
        arena_chunks: usize,
        arena_idx: usize,
        key: ArenaKey,
        pool_total_live: Arc<AtomicUsize>,
        capacity: Arc<CapacityBitmap>,
    ) -> Self {
        let words = (0..arena_chunks).map(|_| AtomicU32::new(0)).collect();
        // One bit per slot, 64 per word, rounded up. All zero ⇒ all free.
        let n_words = arena_chunks.div_ceil(64);
        let mut occupancy = Vec::with_capacity(n_words);
        for _ in 0..n_words {
            occupancy.push(AtomicU64::new(0));
        }
        Self {
            words,
            occupancy,
            // Empty stack: low 32 bits = `arena_chunks` sentinel, version 0.
            recycle_head: AtomicU64::new(arena_chunks as u64),
            hwm: AtomicU32::new(0),
            live: AtomicUsize::new(0),
            pool_total_live,
            arena_chunks,
            key,
            capacity,
            place: AtomicUsize::new(unranked_place(arena_idx)),
            creation_pending: AtomicBool::new(true),
        }
    }

    /// This arena's place in its pool's placement order.
    #[inline]
    pub(super) fn place(&self) -> usize {
        self.place.load(Ordering::Acquire)
    }

    /// Whether this arena is still inside its creation window (registered but
    /// no gid allocated yet). `Acquire` pairs with the `Release` clear in
    /// [`Self::occupy`]: a `false` here guarantees the first slot's live
    /// increment is visible.
    #[inline]
    pub(super) fn creation_pending(&self) -> bool {
        self.creation_pending.load(Ordering::Acquire)
    }

    /// End the creation window without claiming a slot.
    ///
    /// The window keeps a tombstoner off an arena index whose creator is still
    /// working on it — recycling the index under the creator leaves storage and
    /// pool disagreeing about its format, which is cross-context KV
    /// contamination rather than a clean fault. What closes the window is the
    /// creator *finishing*, and for every allocate-on-demand path that is its
    /// first [`Self::occupy`], so the two coincide and the flag can ride along
    /// with the first claim.
    ///
    /// An arena created **ahead of** demand has no first claim to ride:
    /// `create_deferred_arenas` stamps a slab for a class that asked for one
    /// during a wave, and nothing occupies it until the demand arrives. Left to
    /// `occupy`, its window never closes — and an arena that is empty is
    /// counted by [`ArenaPool::has_reclaimable`] and refused by
    /// [`ArenaPool::try_tombstone`] forever, which is exactly the "pool reports
    /// memory it cannot hand over" wedge. So that creator closes the window
    /// itself, once the slab is in storage and it is done with the index.
    #[inline]
    pub(super) fn end_creation_window(&self) {
        self.creation_pending.store(false, Ordering::Release);
    }

    /// Unpack the recycle head into `(top_slot_idx, version)`; `top == arena_chunks`
    /// means the stack is empty.
    #[inline]
    pub(super) fn head_parts(head: u64) -> (usize, u64) {
        ((head & 0xFFFF_FFFF) as usize, head >> 32)
    }

    /// Pack a `(top_slot_idx, version)` into a recycle-head word.
    #[inline]
    pub(super) fn head_pack(idx: usize, version: u64) -> u64 {
        ((version & 0xFFFF_FFFF) << 32) | (idx as u64 & 0xFFFF_FFFF)
    }

    /// Whether every slot is claimed (`live == arena_chunks`). The authoritative
    /// full check the pool capacity bit mirrors.
    #[inline]
    pub(super) fn is_full(&self) -> bool {
        self.live.load(Ordering::Acquire) >= self.arena_chunks
    }

    /// Occupied slot indices, ascending — the census a compaction plans from.
    ///
    /// Walks the [`Self::occupancy`] bitmap a word at a time and peels set bits
    /// with `trailing_zeros`, so the cost is the bitmap's words plus the live
    /// count rather than the arena's capacity. That matters at the bottom of the
    /// ladder, where one arena holds 52,428 slots and a per-slot loop would
    /// dominate a pass that has only a handful of chunks to move.
    ///
    /// **A snapshot, not a lock.** Each word is read independently, so a claim or
    /// a drop landing mid-walk may or may not be seen. The caller compensates
    /// structurally rather than by locking: a compaction runs inside the arena
    /// window with no forward in flight, and the destination claim
    /// (`allocate_from_arena`) is what finally refuses a slot the census believed
    /// free. A stale *source* is harmless — the move is simply not worth making.
    pub(crate) fn occupied_slots(&self) -> Vec<u32> {
        let live = self.live.load(Ordering::Acquire);
        let mut out = Vec::with_capacity(live);
        for (w, word) in self.occupancy.iter().enumerate() {
            let mut bits = word.load(Ordering::Acquire);
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                let slot = w * 64 + b as usize;
                // The last word is padded past `arena_chunks`; a padding bit is
                // never set, but bounding here means a future change to the
                // padding cannot hand a caller a slot the arena does not have.
                if slot < self.arena_chunks {
                    out.push(slot as u32);
                }
            }
        }
        out
    }

    /// Mark slot `i` occupied in the scan bitmap (set its bit).
    ///
    /// Atomic `fetch_or` so it composes with a concurrent `set_free` on a
    /// *different* bit of the same word without a lost update. Relaxed is
    /// sufficient: this is only read by the (gated) scan, and cross-claimer
    /// visibility is carried by `ArenaPool::alloc_gate`'s lock release/acquire;
    /// same-thread reuse is sequenced.
    #[inline]
    pub(super) fn set_occupied(&self, i: usize) {
        self.occupancy[i / 64].fetch_or(1u64 << (i % 64), Ordering::Relaxed);
    }

    /// Mark slot `i` free in the occupancy discriminator (clear its bit).
    ///
    /// Atomic `fetch_and` so it composes with a concurrent `set_occupied`.
    /// **Release**: [`Self::free_slot`] calls this before overwriting `words[i]`
    /// with the recycle-stack link, so a reader that Acquire-observes the cleared
    /// bit (slot free) never takes the link for a piece.
    #[inline]
    pub(super) fn set_free(&self, i: usize) {
        self.occupancy[i / 64].fetch_and(!(1u64 << (i % 64)), Ordering::Release);
    }

    /// Finish claiming slot `i`: overwrite its word (was a free-list link) with
    /// [`NO_PIECE`], mark it occupied, and bump the live counters. Runs under
    /// `alloc_gate`, and no piece stands in `i` yet, so no one races these writes.
    #[inline]
    pub(super) fn occupy(&self, i: usize) {
        self.words[i].store(NO_PIECE, Ordering::Relaxed);
        self.set_occupied(i);
        self.live.fetch_add(1, Ordering::Relaxed);
        self.pool_total_live.fetch_add(1, Ordering::Relaxed);
        // End the creation window AFTER the live increment (Release), so a
        // tombstoner that Acquire-observes `creation_pending == false` also
        // sees `live ≥ 1` — there is no interleaving where the arena looks
        // both "past creation" and "empty" while its first chunk is in flight.
        self.end_creation_window();
    }

    /// Claim a free slot in O(1): pop the recycle stack, else bump the high-
    /// water mark. No scan — fully fragmentation-immune. Callers serialize this
    /// via `ArenaPool::alloc_gate`, so there is exactly one popper; concurrent
    /// `dec` drops only ever *push*, which is what makes the single-popper
    /// Treiber pop ABA-free (a slot can't be popped and re-pushed under us).
    pub(super) fn try_claim_one(&self) -> Option<usize> {
        // 1) Reuse a freed slot from the recycle stack.
        loop {
            let head = self.recycle_head.load(Ordering::Acquire);
            let (top, version) = Self::head_parts(head);
            if top == self.arena_chunks {
                break; // empty — fall through to the high-water mark.
            }
            // The next-link lives in the free slot's word. Reading it as a link is
            // sound: `top` is on the stack, so the pushing free's `Release` link
            // store happens-before this `Acquire` head load.
            let next = self.words[top].load(Ordering::Acquire) as usize;
            let new_head = Self::head_pack(next, version.wrapping_add(1));
            if self
                .recycle_head
                .compare_exchange_weak(head, new_head, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                self.occupy(top);
                return Some(top);
            }
            // Lost the CAS to a concurrent push — retry with the fresh head.
        }
        // 2) No recycled slot: hand out the next never-used slot. `hwm` is
        //    written only by the gated allocator, so a plain load/store is enough.
        let h = self.hwm.load(Ordering::Relaxed) as usize;
        if h < self.arena_chunks {
            self.hwm.store((h + 1) as u32, Ordering::Relaxed);
            self.occupy(h);
            return Some(h);
        }
        None // full: recycle stack empty and high-water mark exhausted.
    }

    /// Claim `len` CONSECUTIVE slots, returning the first index. High-water
    /// mark only — recycled singleton slots are never consecutive-by-contract.
    /// Contiguous runs give the QREL / fused-select walk better spatial
    /// locality; they are not required for correctness (each band is addressed
    /// through its own gid — `resolve_band_source`). Callers serialize via
    /// `alloc_gate`.
    pub(super) fn try_claim_run(&self, len: usize) -> Option<usize> {
        let h = self.hwm.load(Ordering::Relaxed) as usize;
        if h + len <= self.arena_chunks {
            self.hwm.store((h + len) as u32, Ordering::Relaxed);
            for i in 0..len {
                self.occupy(h + i);
            }
            return Some(h);
        }
        None
    }

    /// Whether the never-used tail can still fit a run of `len` slots.
    #[inline]
    pub(super) fn run_fits(&self, len: usize) -> bool {
        (self.hwm.load(Ordering::Relaxed) as usize) + len <= self.arena_chunks
    }

    /// `name` stands in slot `i`, which its claimer holds.
    #[inline]
    pub(super) fn set_piece(&self, i: usize, name: u32) {
        self.words[i].store(name, Ordering::Release);
    }

    /// The piece that stands in slot `i`, `None` for a free slot or one claimed and
    /// not yet named. See [`Self::words`] for what a free racing this can answer.
    #[inline]
    pub(super) fn piece_in(&self, i: usize) -> Option<u32> {
        let occupied = self.occupancy[i / 64].load(Ordering::Acquire) >> (i % 64) & 1 == 1;
        occupied
            .then(|| self.words[i].load(Ordering::Acquire))
            .filter(|&name| name != NO_PIECE)
    }

    /// Free an occupied slot nothing stands in any more: clear its occupancy bit,
    /// push it onto the recycle stack (its word becomes the next-free link), and
    /// decrement the live counters (per-arena and pool-wide). Called once per claim:
    /// by the drop of its piece's last reference, by the move that stands the piece
    /// elsewhere, or by a claimer that names nothing.
    ///
    /// `place` is the slot's `arena * GID_STRIDE + slot`, in this arena.
    pub(super) fn free_slot(&self, place: i64) {
        #[cfg(feature = "tensor-assert")]
        super::super::release_watch::on_release(place);
        let chunk_idx = place as usize % GID_STRIDE;
        let prev_live = self.live.fetch_sub(1, Ordering::Relaxed);
        self.pool_total_live.fetch_sub(1, Ordering::Relaxed);
        // Mark the slot free in the occupancy discriminator FIRST, so a reader
        // never sees it "occupied" while its word already holds a link.
        self.set_free(chunk_idx);
        // Push the freed slot onto the recycle stack. Its next-link lives in its
        // own (now-free) word; the `Release` head CAS publishes that link store to
        // whichever claimer later pops it. Only pushes are concurrent here (frees
        // are ungated); the single gated popper means the popped slot's link can't
        // change under a claimer, so no ABA.
        loop {
            let head = self.recycle_head.load(Ordering::Acquire);
            let (top, version) = Self::head_parts(head);
            self.words[chunk_idx].store(top as u32, Ordering::Release);
            let new_head = Self::head_pack(chunk_idx, version.wrapping_add(1));
            if self
                .recycle_head
                .compare_exchange_weak(head, new_head, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
        }
        // Publish capacity to the pool bitmap AFTER the push (the slot is now
        // poppable). Only the free that takes the arena full → non-full sets it
        // (`prev_live` was the full count), at most once per fill/empty cycle. A
        // wrongly-cleared bit (this racing an alloc's fill-clear) can only *hide*
        // capacity, which `allocate_any`'s fallback resync recovers — it can never
        // leak a slot permanently.
        if prev_live == self.arena_chunks {
            self.capacity.set(self.place());
        }
    }

    /// Number of currently-allocated slots in this arena.
    #[inline]
    pub(super) fn live_count(&self) -> usize {
        self.live.load(Ordering::Relaxed)
    }

    /// Number of currently-free slots in this arena.
    #[inline]
    pub(super) fn free_count(&self) -> usize {
        self.arena_chunks.saturating_sub(self.live_count())
    }
}
