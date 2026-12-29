//! The slots one pass moves, from their claims to the moment every holder names
//! the new ones.
//!
//! A move holds a reference to its piece and the slot claimed for it. The
//! reference keeps the old slot from being let go of and claimed by another while
//! the pass has it planned, whoever drops the piece meanwhile. Dropped before
//! [`SlotMoves::publish`], a move leaves the piece where it stood and gives its
//! claim back, so a pass can be abandoned at any point until then.

use ahash::AHashSet;
use candle::Result;

use super::super::arena::ArenaKind;
use super::super::backing::ChunkedKvBacking;
use super::super::compact_plan::ChunkMove;
use super::super::gid_pool::{ChunkGid, ClaimedSlot, MovedPieces};
use super::super::size_class::GID_STRIDE;
use super::super::ArenaKey;
use super::copy::slot_addr;
use super::note;
use super::plan::CopyRecords;

/// One piece and the slot it moves to.
struct SlotMove {
    piece: ChunkGid,
    to: ClaimedSlot,
    address: u64,
    record: bool,
}

/// The moves claimed so far, with the copies they need.
#[derive(Default)]
pub(super) struct SlotMoves {
    moves: Vec<SlotMove>,
    pub(super) copies: CopyRecords,
}

impl SlotMoves {
    pub(super) fn with_capacity(n: usize) -> Self {
        Self {
            moves: Vec::with_capacity(n),
            copies: CopyRecords::default(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.moves.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }

    /// `KvHead` records among them.
    pub(super) fn records(&self) -> usize {
        self.moves.iter().filter(|m| m.record).count()
    }

    /// Each band's address before and after, which the records that name it follow.
    pub(super) fn band_addresses(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.moves
            .iter()
            .zip(&self.copies.srcs)
            .filter(|(m, _)| !m.record)
            .map(|(m, &src)| (src as u64, m.address))
    }

    /// Claim each move's destination and note the copy it implies.
    ///
    /// Host-only: no device work happens here. A claim that fails is skipped rather
    /// than fatal: the census is a snapshot (its occupancy bitmaps are sampled word by
    /// word), so a slot it believed free can have gone. Skipping costs reclaim and
    /// nothing else.
    pub(super) fn claim(
        &mut self,
        backing: &ChunkedKvBacking,
        moves: &[ChunkMove],
        keys: &[ArenaKey],
        planned_sources: &AHashSet<(usize, u32)>,
    ) -> Result<()> {
        let info = backing.resolve_arena_info()?;
        let pool = &backing.inner.pool;
        for (m, key) in moves.iter().zip(keys) {
            // The allocator is asked for a NAMED arena, never "wherever you like":
            // left to itself it hands back the leftmost arena with room, and draining
            // an arena is precisely what makes it the arena with the most room.
            let Some(to) = pool.claim_slot_in(*key, m.to.0) else {
                continue;
            };
            let slot = to.raw() as usize % GID_STRIDE;
            // **A destination may not be one of this pass's own sources.**
            //
            // The census is a snapshot: a slot it saw occupied is planned as a source,
            // and once its piece is let go of, the allocator hands it out, correctly, as
            // another move's destination. Every copy is a concurrent block of one
            // launch, so the copy INTO the slot would race the copy OUT of it and leave
            // another sequence's K/V under a holder: finite, plausibly shaped, wrong.
            // The byte check after the copy cannot see it, since the source then holds
            // what the destination does.
            //
            // Skipped rather than repaired: the claim goes back as `to` drops, and the
            // next pass's census sees the slot as it is.
            if planned_sources.contains(&(m.to.0, slot as u32)) {
                note(11, 1);
                self.copies.source_collisions += 1;
                continue;
            }
            // **A slot past its arena's capacity is an invariant breach, and is told
            // apart from the ordinary skips below.** The address it implies lies in the
            // next region, whose tenant may be another arena, the wave transient tier or
            // a sequence's recurrent store, and every address in the reservation is
            // mapped, so writing it would not fault.
            for (which, arena_idx, chunk_idx) in [
                ("source", m.from.0, m.from.1 as usize),
                ("destination", m.to.0, slot),
            ] {
                if let Some(a) = info.get(arena_idx) {
                    if chunk_idx >= a.chunk_capacity as usize {
                        candle::bail!(
                            "compaction planned a {which} slot {chunk_idx} in arena \
                             {arena_idx}, which holds only {} slots. The address that \
                             implies is {} B past the arena's end, inside whatever \
                             tenant holds the next region — and every address in the \
                             reservation is mapped, so writing it would not fault.",
                            a.chunk_capacity,
                            (chunk_idx + 1 - a.chunk_capacity as usize)
                                * a.chunk_byte_stride as usize,
                        )
                    }
                }
            }
            let (Some((src, src_stride)), Some((dst, dst_stride))) = (
                slot_addr(&info, m.from.0, m.from.1 as usize),
                slot_addr(&info, m.to.0, slot),
            ) else {
                continue;
            };
            // **The length comes from the arenas, and both ends must agree.** One longer
            // than the destination slot does not fault: it writes the slot above, or the
            // next region. Taken from the table that gave the addresses, there is no
            // second source of truth, and comparing the ends catches a plan that paired
            // slots of unequal classes.
            if src_stride != dst_stride {
                candle::bail!(
                    "compaction planned a copy between slots of unequal extent: \
                     arena {} slot {} holds {src_stride} B, arena {} slot {slot} holds \
                     {dst_stride} B. A pool is one size class, so this is a planner \
                     or arena-table fault, and copying either length would write \
                     outside one of the two slots.",
                    m.from.0,
                    m.from.1,
                    m.to.0,
                )
            }
            let from = (m.from.0 * GID_STRIDE + m.from.1 as usize) as i64;
            // Gone since the census: nothing is left to move.
            let Some(piece) = pool.piece_at(*key, from) else {
                continue;
            };
            self.copies.srcs.push(src as i64);
            self.copies.dsts.push(dst as i64);
            self.copies.lens.push(dst_stride);
            self.moves.push(SlotMove {
                piece,
                to,
                address: dst,
                record: matches!(key.kind, ArenaKind::Record { .. }),
            });
        }
        Ok(())
    }

    /// Stand every piece in the slot claimed for it, for every holder at once, and
    /// answer which they were. The bytes and the records' rewrite have landed.
    pub(super) fn publish(self, backing: &ChunkedKvBacking) -> MovedPieces {
        let mut moved = MovedPieces::default();
        for m in self.moves {
            moved.insert(&m.piece);
            backing.inner.pool.move_piece(&m.piece, m.to, m.address);
        }
        moved
    }
}
