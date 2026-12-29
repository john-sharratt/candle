//! Issues the copies that move chunk slots to lower addresses.
//!
//! Every copy goes in one kernel launch in which each record is a concurrent
//! block. A destination that is also a source, two writers of one slot, or a
//! partial overlap would race and leave a holder naming another sequence's bytes,
//! so the plan is checked as address ranges before the launch. Copy lengths come
//! from the same arena table as the addresses.

use super::*;

impl ChunkedKvBacking {
    /// Copy every claimed slot in one launch of the migration scatter/gather
    /// kernel.
    ///
    /// One CUDA block per record, a 16-byte vectorised body when the record's ends
    /// and length are all aligned — which for a size-class slot they are, the ladder
    /// being powers of two from 320 B up. Three `i64` arrays cross the bus and
    /// nothing else; the kernel resolves no tables and reads no metadata, because
    /// the addresses were computed by the claim walk that produced the records.
    #[cfg(feature = "cuda")]
    pub(super) fn copy_records(&self, records: &CopyRecords) -> Result<()> {
        if records.srcs.is_empty() {
            return Ok(());
        }
        // Before the launch, because after it the evidence is gone: the racing pair
        // leaves the source holding the destination's bytes, so every after-the-fact
        // comparison agrees.
        disjoint_ends(records)?;
        let candle::Device::Cuda(cuda) = self.device() else {
            return Ok(());
        };
        use candle::cuda_backend::kernels;
        use candle::cuda_backend::staged::segment;

        let stream = cuda.cuda_stream();
        // Every destination this launch will write, against ground declared
        // immutable after load. The kernel is plan-driven and has no bound of its
        // own, and the weight zone shares the reservation with the arenas — so a
        // destination computed from the wrong base writes expert weights and
        // raises nothing. Host-side, so the offender is named rather than the
        // victim discovered downstream.
        #[cfg(feature = "tensor-assert")]
        for (d, l) in records.dsts.iter().zip(records.lens.iter()) {
            candle::readonly_regions::forbid_write(
                "kv compaction destination",
                *d as u64,
                (*l).max(0) as usize,
            );
        }
        // The three arrays go up in one copy into the device's held staging
        // scratch, read by this launch and reused behind it on the same stream.
        cuda.with_staged_segments(
            &[
                segment(&records.srcs),
                segment(&records.dsts),
                segment(&records.lens),
            ],
            |at| {
                // SAFETY: each record names one slot of the reservation, `lens[r]`
                // bytes long, in arenas of the same class and the same memory (the
                // plan is per `ArenaKey`, so location cannot differ). Each
                // destination is held by this pass's own claim; each source is
                // read-only here and held by the pass's own reference to its piece.
                // `at` names the three uploaded arrays.
                unsafe {
                    candle::set_kernel_breadcrumb("run_kv_migrate_copy", file!(), line!());
                    kernels::simple::kv_migrate::run_kv_migrate_copy(
                        at[0] as *const i64,
                        at[1] as *const i64,
                        at[2] as *const i64,
                        std::ptr::null::<i64>(),
                        std::ptr::null::<i64>(),
                        std::ptr::null::<i64>(),
                        records.srcs.len() as i32,
                        stream.cu_stream() as *mut std::ffi::c_void,
                    );
                }
                Ok(())
            },
        )
    }

    /// One resident `KvHead` record, as the device holds it.
    ///
    /// The whole record in one transfer rather than a word per band: the integrity
    /// check reads every band pointer of every chunk, and a chunk's record is a couple
    /// of kilobytes against `n_kv_head * n_palette * 2` separate synchronous reads.
    #[cfg(all(feature = "cuda", feature = "tensor-assert"))]
    pub(in super::super) fn read_record(&self, addr: u64, bytes: usize) -> Option<Vec<u8>> {
        let candle::Device::Cuda(cuda) = self.device() else {
            return None;
        };
        cuda.bind_to_thread().ok()?;
        let mut out = vec![0u8; bytes];
        // SAFETY: `addr` is a resident record's base address, taken from the
        // chunk's own `MetaGid`, and `bytes` is that record's serialized length
        // computed from the same geometry the serializer used.
        unsafe { cuda.read_raw(addr, &mut out) }.ok()?;
        Some(out)
    }
}

/// Refuse a copy plan in which any slot is both read and written.
///
/// **The kernel is one concurrent block per record, so this is the whole safety
/// condition.** A record writing a slot another record reads races it, and the loser
/// copies a mixture or the winner's chunk entire. Nothing faults and the bytes are
/// plausible; it arrives as a NaN in the first attention layer many launches later.
///
/// `plan_pool` guarantees disjointness and a test pins it, but the guarantee does not
/// survive the claim: `SlotMoves::claim` asks the allocator for *any* free slot in the
/// destination arena rather than the one the plan named, and a slot the census saw
/// occupied — and therefore planned as a source — is genuinely free by then if its
/// chunk was released in between.
///
/// Checked on address *ranges*, not on `(arena, slot)` or on bare addresses. Ranges
/// are what the kernel dereferences, so a length is part of the collision: two slots
/// of different classes can intersect without sharing a start address, and a wrong
/// stride makes that the normal case rather than the exotic one.
///
/// Every written range must be disjoint from every other range in the plan. Two
/// *reads* of the same bytes are harmless — both records copy the same content out —
/// so only a write makes a pair a collision. That covers three distinct faults with
/// one comparison:
///
/// - a destination that is also a source (the census-snapshot case above),
/// - two records writing one slot, where the loser's holder ends up naming the
///   winner's chunk,
/// - a destination overlapping a *different* slot part-way, which is what a wrong
///   length or stride produces.
pub(super) fn disjoint_ends(records: &CopyRecords) -> Result<()> {
    // (start, end, record, is_write)
    let mut ranges: Vec<(i64, i64, usize, bool)> =
        Vec::with_capacity(records.srcs.len() + records.dsts.len());
    for i in 0..records.srcs.len() {
        let len = records.lens[i].max(0);
        if len == 0 {
            continue;
        }
        ranges.push((records.srcs[i], records.srcs[i] + len, i, false));
        ranges.push((records.dsts[i], records.dsts[i] + len, i, true));
    }
    ranges.sort_unstable_by_key(|&(start, _, _, _)| start);
    for pair in ranges.windows(2) {
        let (a_start, a_end, a_rec, a_write) = pair[0];
        let (b_start, _b_end, b_rec, b_write) = pair[1];
        // Sorted by start, so the only way two ranges meet is the earlier one
        // reaching into the later one.
        if b_start >= a_end {
            continue;
        }
        // Two reads of the same bytes are fine: both records copy the same content.
        if !a_write && !b_write {
            continue;
        }
        let what = match (a_write, b_write) {
            (true, true) => {
                "two records WRITE overlapping ranges, so one chunk lands \
                             on top of the other and the loser's holder comes to name it"
            }
            _ => {
                "one record READS a range another WRITES, so they race and whichever \
                  loses copies the other's chunk"
            }
        };
        candle::bail!(
            "compaction planned overlapping ranges: record {a_rec} \
             [{a_start:#x}, {a_end:#x}) and record {b_rec} at {b_start:#x} — {what}. \
             The migrate kernel runs one concurrent block per record, and every \
             address involved is mapped, so nothing faults and the bytes decode to \
             plausible, wrong values."
        )
    }
    Ok(())
}

/// Device address of one chunk slot, and the slot's byte extent, from a resolved
/// arena table.
///
/// The same two lines `serialize_kv_heads` uses to fill a record's band pointers,
/// named once here so a compaction's copy and the record describing it cannot
/// disagree about where a slot is. The stride comes from the resolved arena rather
/// than from the size class: they agree, and taking it from the arena is what makes
/// a disagreement impossible rather than merely unlikely.
///
/// **`chunk_idx` is bounded against the arena's capacity, not against the stride.**
/// The raw-gid namespace is one fixed power of two (`GID_STRIDE`) while an arena
/// holds only `chunks_per_region` slots for its class, so an index can be perfectly
/// valid as a gid and still name ground past this arena's end —
/// [`ResolvedArenaInfo::chunk_capacity`] exists to say exactly that, and says
/// validators must compare against it. Unbounded, the address this returns walks
/// into the next region, which belongs to another tenant: the next arena, the wave
/// transient tier, or a sequence's recurrent store. Nothing faults, because every
/// address in the reservation is mapped.
///
/// Returning the extent alongside the address is what lets a caller copy without
/// inventing a length from a second source — see [`super::moves::SlotMoves::claim`].
pub(in super::super) fn slot_addr(
    info: &[crate::kv_cache::arena_table::ResolvedArenaInfo],
    arena_idx: usize,
    chunk_idx: usize,
) -> Option<(u64, i64)> {
    let a = info.get(arena_idx)?;
    if a.base_ptr == 0 {
        return None;
    }
    if chunk_idx >= a.chunk_capacity as usize {
        return None;
    }
    Some((
        a.base_ptr + chunk_idx as u64 * a.chunk_byte_stride as u64,
        a.chunk_byte_stride,
    ))
}
