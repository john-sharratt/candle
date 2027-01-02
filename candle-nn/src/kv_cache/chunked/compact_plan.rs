//! Which chunk goes where in a **perfect** KV compaction — pure arithmetic over
//! an arena census, with no device in it.
//!
//! # What "perfect" means here
//!
//! One size class's arenas, laid end to end in physical address order, are one
//! flat sequence of equal-sized slots. A pass walks that sequence from the left,
//! and every time it finds a gap it fills it with the **last** live chunk on the
//! right. When the two cursors meet, every arena above the one they met in is
//! empty — so the class holds the fewest, lowest regions it can, and
//! `release_empty_arenas` can hand back every arena above the meeting point.
//!
//! The arena the cursors meet in stays live whatever is moved out of it, so a
//! finished walk moves nothing out of it ([`pack_moves`]): its gaps cost no
//! region, and filling them is copy work that buys nothing. Perfect is measured
//! in regions, which is what the frontier is made of, not in slots.
//!
//! That is the property the partition actually needs. `live_watermark()` — the
//! floor the wave transient tier must stand above, and so what bounds how far
//! left `weight_floor` can sit — is the *highest live region*, not the live
//! count. Packing to a gapless prefix is exactly what minimises it.
//!
//! # Why a gap-filling walk and not a sparsity heuristic
//!
//! The obvious cheaper policy is to pick the arenas that are nearly empty and
//! drain those, because an arena holding 8 live chunks returns a whole arena for
//! 8 copies where a full one costs 2,048. It is cheaper per arena and it is the
//! wrong objective: sparse arenas are as likely to be *low* in the span as high,
//! so draining by sparsity moves chunks upward as often as downward and can
//! leave the watermark exactly where it was. Occupancy is not the quantity under
//! attack; address is.
//!
//! # Minimality
//!
//! The two-cursor walk moves each relocated chunk **once**, and it relocates a
//! chunk only if that chunk sits in an arena the pack empties. Both are forced:
//! any pass that releases those arenas must vacate every chunk in them, and no
//! such chunk needs a second move because its destination is free before it is
//! written. So the move count this produces is the minimum for a perfect pack —
//! which is worth stating because the first
//! attempt at address-ordered relocation on a prior branch moved 387,759 bands
//! against a live population that needed roughly 884 moved, by ranking
//! destinations on free space instead of address.
//!
//! # Bounded, because it runs between forwards
//!
//! `max_moves` clips a pass. A clipped pass is not a broken one: everything below
//! the left cursor is already gapless and nothing has been moved upward, so the
//! pool is strictly better packed than before and the next pass resumes from a
//! shorter distance. Run every wave, the steady state is a handful of moves;
//! `max_moves` is what stops the *first* pass on a badly fragmented pool from
//! being a stall.
//!
//! # One plan per POOL, not per class
//!
//! Everything here is scoped to an [`ArenaKey`] — a `(size class, location)` pair
//! — and never to a class alone. GPU and CPU arenas share one `arena_idx`
//! namespace, so a census filtered only by stride holds warm host arenas beside
//! hot device ones and a walk over it would plan a copy between two different
//! memories. [`plan_pool`] applies the filter itself so that no caller can ask
//! for such a move.

use super::arena::ArenaKey;

/// One arena's slot occupancy.
///
/// `rank` is physical address order, not `arena_idx`: a gid's arena index is
/// whatever the pool handed out and is recycled, whereas what compaction is
/// trying to minimise is an *address*. The two are routinely different, and
/// ordering by the wrong one silently packs into the wrong end of the span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArenaSlots {
    /// Index this arena's gids encode — `raw = arena_idx * GID_STRIDE + chunk_idx`.
    pub arena_idx: usize,
    /// The pool this arena belongs to: its size class **and its location**.
    ///
    /// Both halves are load-bearing, and the location is the one easy to forget.
    /// GPU and CPU arenas share ONE `arena_idx` namespace — `ArenaKey` selects
    /// which pool the refcount table lives in, not which index space the arena
    /// sits in — so a census filtered by class alone contains warm CPU arenas
    /// beside hot GPU ones at the same stride. A move planned across that
    /// boundary resolves two addresses in different memories: it either faults or
    /// silently writes host bytes no attention kernel will ever read.
    /// [`plan_pool`] filters on the whole key so such a move cannot be produced.
    pub key: ArenaKey,
    /// Position in physical address order, ascending. Lower is a lower address.
    pub rank: usize,
    /// Slots this arena holds, occupied or not.
    pub capacity: usize,
    /// Occupied slot indices, ascending, each `< capacity`.
    pub occupied: Vec<u32>,
}

/// One arena as its live count gives it, before any census: what a pass reads to
/// choose which arenas it must census ([`census_subset`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaLoad {
    pub arena_idx: usize,
    /// Position in physical address order, as [`ArenaSlots::rank`].
    pub rank: usize,
    pub capacity: usize,
    pub live: usize,
}

/// The arenas a pass whose walk stops at `max_moves` reads, or `None` when the walk is
/// unbounded and it must census every arena of the pool.
///
/// **The walk's first `max_moves` moves touch only these.** Its right cursor takes the
/// highest live slots and its left cursor the lowest free ones, so those moves come out
/// of the highest arenas holding more than `max_moves` live chunks and land in the
/// lowest arenas holding more than `max_moves` free slots — or in every arena with a
/// free slot, when the pool has fewer. An arena in neither set offers the left cursor
/// nothing before the walk has made its moves and the right cursor is never there, so
/// the walk over the two sets makes the moves the walk over the whole pool makes and
/// stops where it stops, cursors met or clipped. Arenas the pass then provisions below
/// them all only add free slots, and the sources already cover a walk of `max_moves`.
///
/// What it leaves out is mostly full arenas, whose census is the dearest there is: a
/// list of every slot. Censused whole, a pool of 3,000 arenas cost 270-330 ms a pass on
/// BlackWorld (2026-12-22) for 512 moves; and censused whole whenever its free slots
/// were fewer than `max_moves`, which is every well-packed pool, it cost 40-100 ms of
/// most passes there (2027-01-02, pools 95 % full).
pub fn census_subset(load: &[ArenaLoad], max_moves: usize) -> Option<Vec<usize>> {
    if max_moves == 0 {
        return None;
    }
    let mut order: Vec<&ArenaLoad> = load.iter().collect();
    order.sort_unstable_by_key(|a| a.rank);
    // From the top down, the arenas whose live chunks the walk takes.
    let mut read = Vec::new();
    let mut taken = 0usize;
    let mut lowest_source = order.len();
    // Past `max_moves` on both sides, so the walk over them stops at `max_moves`
    // rather than running out — a walk that ran out would read as finished and drop
    // the moves out of the arena it ended in, as the whole pool's walk would not.
    for (i, a) in order.iter().enumerate().rev() {
        if taken > max_moves {
            break;
        }
        if a.live == 0 {
            continue;
        }
        taken += a.live;
        read.push(a.arena_idx);
        lowest_source = i;
    }
    // From the bottom up, the arenas whose free slots it fills.
    let mut room = 0usize;
    for (i, a) in order.iter().enumerate() {
        if room > max_moves {
            break;
        }
        let free = a.capacity.saturating_sub(a.live);
        if free == 0 {
            continue;
        }
        room += free;
        // One that is a source too is read already.
        if i < lowest_source || a.live == 0 {
            read.push(a.arena_idx);
        }
    }
    Some(read)
}

/// One chunk relocation: copy the slot at `from` to the slot at `to`.
///
/// Both are `(arena_idx, chunk_idx)` in the gid namespace, so a caller turns
/// either end into a device address the same way a gid does, and into a raw gid
/// by `arena_idx * GID_STRIDE + chunk_idx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkMove {
    pub from: (usize, u32),
    pub to: (usize, u32),
}

/// The moves that pack one pool, in the order they must be applied.
///
/// Deliberately not `Default`: a plan is meaningless without the pool it belongs
/// to, and a default one would name an arbitrary `(class, location)` pair that
/// some caller would eventually copy chunks through.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactPlan {
    /// Moves, left-cursor order. Applying a prefix of this list is always safe:
    /// each destination is free before its move and no source is ever a
    /// destination (see [`plan_pool`]).
    pub moves: Vec<ChunkMove>,
    /// The pool this plan covers. A chunk only fits a slot of its own stride and
    /// can only be copied within one memory, so a plan spans neither.
    pub key: ArenaKey,
    /// `true` when `max_moves` stopped the walk before the cursors met — the pool
    /// is better packed than it was but not yet gapless, and another pass has
    /// work to do.
    pub clipped: bool,
}

impl CompactPlan {
    /// Nothing to do: the pool is already a gapless prefix.
    pub fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }
}

/// Plan one pool — one `(size class, location)` pair — or `None` when it is
/// already perfectly packed.
///
/// `arenas` may hold every arena there is; this **filters on the whole key**
/// rather than trusting the caller to have done it. That is deliberate: a filter
/// by size class alone leaves warm CPU arenas in the census beside hot GPU ones
/// at the same stride, and the walk would then plan a copy between two different
/// memories. Filtering here means no caller can produce that move, and
/// `a_mixed_census_never_plans_across_pools` holds it.
///
/// `max_moves` clips the pass; zero means unbounded.
pub fn plan_pool(arenas: &[ArenaSlots], key: ArenaKey, max_moves: usize) -> Option<CompactPlan> {
    // Address order, and this pool only. `arena_idx` is not address order — see
    // `ArenaSlots::rank`.
    let mut order: Vec<&ArenaSlots> = arenas.iter().filter(|a| a.key == key).collect();
    if order.is_empty() {
        return None;
    }
    order.sort_unstable_by_key(|a| a.rank);
    let runs: Vec<SlotRun<'_>> = order
        .iter()
        .map(|a| SlotRun {
            id: a.arena_idx,
            capacity: a.capacity,
            occupied: &a.occupied,
        })
        .collect();
    let (moves, clipped) = pack_moves(&runs, max_moves);
    if moves.is_empty() {
        return None;
    }
    Some(CompactPlan {
        moves,
        key,
        clipped,
    })
}

/// Every pool's plan as one list, **the highest source region first**, each move
/// paired with its pool.
///
/// A budgeted pass applies a prefix of this list, and what the prefix buys is the
/// frontier's fall — which is set by the regions at the top of the span, whichever
/// pools own them. Concatenated pool by pool instead, a clipped pass emptied the top
/// pool's highest arena and then spent the rest of its budget on that pool's low
/// arenas while the next pools' arenas held the frontier one region lower: measured on
/// Qwen3-30B-A3B, passes moving 40,000–115,000 chunks and releasing 13–20 arenas each
/// lowered the frontier by one region, and the probe sat at 61–69% efficiency.
///
/// **Still a prefix of every pool's own plan.** A pool's moves come off its right
/// cursor, so their sources descend in address — a stable sort on the source's rank
/// keeps each pool's moves in plan order, and whatever prefix of the merged list a
/// pass applies is a prefix of each plan, which [`CompactPlan::moves`] guarantees is
/// safe to apply. `rank_of` maps a source `arena_idx` to its region rank.
///
/// **Sorted by source arena, not by move.** A plan's moves come in one run per source
/// arena, so the runs — a few hundred — are what get ordered, and each is copied out
/// whole. Sorting the moves themselves, with a rank lookup per comparison, cost a
/// planning budget of 20 ms on its own at a few hundred thousand moves, and every pass
/// then claimed only its one guaranteed batch.
#[cfg(any(feature = "cuda", test))]
pub fn by_source_rank(
    plans: &[CompactPlan],
    rank_of: impl Fn(usize) -> usize,
) -> Vec<(ChunkMove, ArenaKey)> {
    // (rank, plan, start, end) for every run of moves out of one source arena.
    let mut runs: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (p, plan) in plans.iter().enumerate() {
        let mut start = 0;
        for end in 1..=plan.moves.len() {
            if end == plan.moves.len() || plan.moves[end].from.0 != plan.moves[start].from.0 {
                runs.push((rank_of(plan.moves[start].from.0), p, start, end));
                start = end;
            }
        }
    }
    runs.sort_by_key(|&(rank, ..)| std::cmp::Reverse(rank));
    let mut merged = Vec::with_capacity(plans.iter().map(|p| p.moves.len()).sum());
    for (_, p, start, end) in runs {
        let key = plans[p].key;
        merged.extend(plans[p].moves[start..end].iter().map(|m| (*m, key)));
    }
    merged
}

/// One arena as the two-cursor walk sees it: an id for the moves to name, its slot
/// count, and its occupied slots in ascending order.
pub struct SlotRun<'a> {
    pub id: usize,
    pub capacity: usize,
    pub occupied: &'a [u32],
}

/// The two-cursor walk over arenas **already in address order**: the moves that pack
/// their live slots into a gapless prefix, and whether `max_moves` (zero for none)
/// stopped it first.
///
/// Every move copies the highest occupied slot into the lowest free one, and names
/// both by `(SlotRun::id, slot)`. See the module documentation for why this is the
/// minimum move count for a perfect pack, and why a clipped walk is still sound — the
/// pool that applies a prefix of these moves is strictly better packed than before it.
/// A walk that finishes drops the moves out of the arena it finished in, which stays
/// live regardless ([`drop_moves_out_of_a_surviving_arena`]).
///
/// **O(moves + arenas), not O(slots).** Both cursors walk the ascending `occupied`
/// lists themselves: the right one steps down through occupied slots and never looks
/// at a free one, and the left one steps past a run of occupied slots by one search of
/// the list for where the run ends, and past an arena whose remaining slots are all
/// occupied in one comparison. A left cursor that binary-searched every slot it passed walked every
/// live chunk of every full low arena — millions at the 320 B rung's 52,428 slots an
/// arena — and at a frontier of ~300 regions the plan alone outran the pass's 80 ms
/// budget, so each pass claimed only its one guaranteed batch of 512 moves.
pub fn pack_moves(order: &[SlotRun<'_>], max_moves: usize) -> (Vec<ChunkMove>, bool) {
    if order.is_empty() {
        return (Vec::new(), false);
    }

    // Global slot ordinals, so "left is still below right" is one comparison.
    // Prefix sums over capacity, in rank order.
    let mut base = Vec::with_capacity(order.len());
    let mut total = 0usize;
    for a in order {
        base.push(total);
        total += a.capacity;
    }

    let mut moves: Vec<ChunkMove> = Vec::new();
    let mut clipped = false;

    // Left cursor: the lowest free slot, with `li` the index of the first occupied
    // slot at or above it. Right cursor: the highest occupied slot, as an index into
    // its arena's `occupied`. Both cursors read the census as it was taken: a slot the
    // walk fills or vacates is behind the cursor that did it, and the walk ends when
    // they meet.
    let mut lp = 0usize; // arena position, left
    let mut ls = 0u32; // slot within it
    let mut li = 0usize; // index into order[lp].occupied
    let mut rp = order.len() - 1;
    // Exclusive, and pre-decremented on first use.
    let mut ri = order[rp].occupied.len();

    loop {
        // Advance the left cursor to the next FREE slot.
        let left_ord = loop {
            if lp >= order.len() {
                break usize::MAX;
            }
            let a = &order[lp];
            let rest = a.capacity.saturating_sub(ls as usize);
            // Every remaining slot of this arena is occupied: the list is ascending
            // and distinct, so a tail as long as the slots left is all of them.
            if rest == 0 || a.occupied.len() - li == rest {
                lp += 1;
                ls = 0;
                li = 0;
                continue;
            }
            if li < a.occupied.len() && a.occupied[li] == ls {
                let run = occupied_run(&a.occupied[li..]);
                ls += run as u32;
                li += run;
                continue;
            }
            break base[lp] + ls as usize;
        };
        if left_ord == usize::MAX {
            break; // No gaps at all: already packed.
        }

        // Retreat the right cursor to the next OCCUPIED slot.
        let right_ord = loop {
            if ri == 0 {
                if rp == 0 {
                    break usize::MAX;
                }
                rp -= 1;
                ri = order[rp].occupied.len();
                continue;
            }
            ri -= 1;
            break base[rp] + order[rp].occupied[ri] as usize;
        };
        if right_ord == usize::MAX {
            break; // Nothing live left to pull down.
        }

        // Cursors met or crossed: every live chunk is already below every gap.
        if right_ord <= left_ord {
            break;
        }

        if max_moves != 0 && moves.len() >= max_moves {
            clipped = true;
            break;
        }

        moves.push(ChunkMove {
            from: (order[rp].id, order[rp].occupied[ri]),
            to: (order[lp].id, ls),
        });
        // The destination is now occupied and the source now free; step both past
        // the slots just settled so neither cursor reconsiders them.
        ls += 1;
    }

    if !clipped {
        drop_moves_out_of_a_surviving_arena(order, &mut moves);
    }
    (moves, clipped)
}

/// How many slots at the front of `occupied`, ascending and distinct, follow each
/// other without a gap.
///
/// A slot's distance from the first is at least its place in the list and equal to it
/// exactly while no slot is missing, so the end of the run is a binary search. A low
/// arena is nearly full, its gaps thousands of slots apart.
fn occupied_run(occupied: &[u32]) -> usize {
    let Some(&first) = occupied.first() else {
        return 0;
    };
    // Short runs are common in a sparse arena and cost one comparison.
    if occupied.get(1).is_none_or(|&second| second != first + 1) {
        return 1;
    }
    let (mut lo, mut hi) = (1, occupied.len());
    // `occupied[lo]` is in the run; `hi` is past it.
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if (occupied[mid] - first) as usize == mid {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo + 1
}

/// **A move that empties no arena saves nothing, so a finished walk does not make it.**
///
/// What a pack buys is regions: an arena hands its region back when its last chunk
/// goes, and the frontier is the highest region still live. A walk that ends because
/// its cursors met stops inside one arena, the lowest the right cursor reached, and
/// that arena is still live afterwards — it keeps the chunks below the meeting point,
/// or receives moves of its own. Every move *out of* it fills a lower gap and frees
/// nothing: the same arenas empty, the same regions are released and the frontier
/// falls to the same place without them. Measured on BlackWorld, passes moved
/// 50,000–230,000 chunks to release a handful of 16 MiB regions, and at the 320 B
/// rung a surviving arena alone holds up to 52,428 slots.
///
/// Only the last source arena can survive: every arena above it was walked from its
/// top occupied slot to its bottom, and the left cursor, which places every
/// destination, never passes the right one. Its moves are the plan's suffix, so what
/// remains is still a prefix-safe plan. A clipped walk keeps them — it stopped on its
/// budget, not on the pack, and the next pass carries the drain on from there.
fn drop_moves_out_of_a_surviving_arena(order: &[SlotRun<'_>], moves: &mut Vec<ChunkMove>) {
    let Some(last) = moves.last() else {
        return;
    };
    let src = last.from.0;
    let out = moves.iter().rev().take_while(|m| m.from.0 == src).count();
    let population = order
        .iter()
        .find(|a| a.id == src)
        .map_or(0, |a| a.occupied.len());
    let receives = moves.iter().any(|m| m.to.0 == src);
    if out < population || receives {
        moves.truncate(moves.len() - out);
    }
}

/// The whole of what fragmentation denies the weight side, in regions.
///
/// **Two losses, and they are not the same loss.** Both push `weight_floor` right
/// and so cost expert residency, but nothing recovers them by the same means:
///
/// * **Arena fragmentation** — `watermark - live_arenas`. Free regions stranded
///   *below* the arena frontier. They are claimable, so they are not wasted in the
///   occupancy sense; what they cost is the frontier's *position*, because the wave
///   transient tier must stand above the highest live arena and the boundary is
///   measured from there. Only moving an arena down recovers this, and nothing
///   does today. Self-correcting under sustained allocation (the free list is
///   lowest-index-first, so the next claim takes the lowest hole) and persistent
///   whenever allocation pauses — which is every decode-only phase.
/// * **KV fragmentation** — `live_arenas - packed_arenas`. Arenas holding a
///   handful of live chunks. An arena keeps its whole 16 MiB region until its
///   *last* chunk goes, and nothing moves chunks between arenas, so this never
///   self-corrects at all.
///
/// `watermark - packed_arenas - span_regions` is the sum, and it is the figure a
/// perfect compaction closes: pack the chunks (removing the second), which empties
/// the high arenas, which lowers the frontier (removing the first).
///
/// The third term is not a loss at all and is subtracted for that reason. A span
/// tenant — a sequence's recurrent state store, the provenance gallery — claims
/// whole regions from the same free list and holds them for as long as it needs
/// them. That ground is *in use*, so charging it to fragmentation makes a perfectly
/// packed pool score arbitrarily badly: on Qwen3.8-Flash-Next the recurrent state
/// store holds a few hundred regions against twenty KV arenas, which read as 4%
/// efficiency while the pools were packed to within two arenas of perfect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroundLost {
    /// One past the highest live region — the frontier the tier stands above.
    pub watermark: usize,
    /// Regions held by any tenant, across every pool — arenas and span tenants.
    pub live_arenas: usize,
    /// Arenas those pools' live chunks would occupy packed, across every pool.
    pub packed_arenas: usize,
    /// Of [`Self::live_arenas`], the regions a span tenant holds rather than an
    /// arena. Ground in use that no compaction can pack.
    pub span_regions: usize,
    /// Of [`Self::live_arenas`], the regions **record** arenas hold.
    ///
    /// In use. Counted apart from [`Self::packed_arenas`] because that figure comes from
    /// the size-class rows, which exclude record pools by design; the compaction pass packs
    /// them, but their occupancy is not in any class row for a packed figure to be derived
    /// from, so they are charged as wholly in use.
    pub record_regions: usize,
}

impl GroundLost {
    /// Free regions stranded below the frontier — arena fragmentation.
    ///
    /// A span tenant's region is live, so it is already excluded: this is the ground
    /// nobody holds at all.
    pub fn arena_holes(&self) -> usize {
        self.watermark.saturating_sub(self.live_arenas)
    }

    /// Regions a chunk pack would release — KV fragmentation.
    pub fn sparsity(&self) -> usize {
        self.live_arenas
            .saturating_sub(self.span_regions)
            .saturating_sub(self.record_regions)
            .saturating_sub(self.packed_arenas)
    }

    /// Everything a perfect compaction would hand back to the weight side.
    pub fn total(&self) -> usize {
        self.watermark
            .saturating_sub(self.packed_arenas)
            .saturating_sub(self.span_regions)
            .saturating_sub(self.record_regions)
    }

    /// Regions that are in use but that no compaction can pack — span tenants and record
    /// arenas. The part of the denominator that is not a loss.
    pub fn unpackable_in_use(&self) -> usize {
        self.span_regions + self.record_regions
    }

    /// **VRAM efficiency: of the ground denied to the weight side, the percentage
    /// actually holding KV.** 100 is perfectly packed at the frontier.
    ///
    /// The denominator is the **frontier**, not the live arena count, because the
    /// frontier is what the weight side actually loses — the tier stands above the
    /// highest live arena and `weight_floor` is measured from there, so a region
    /// below the frontier costs the weight side whether it is live, sparse or free.
    /// Dividing by `live_arenas` instead would score a pool with a straggler
    /// holding a high arena as perfectly efficient, which is the exact state that
    /// kills decode.
    ///
    /// **Span-tenant and record-arena regions count in the numerator**, because the
    /// question is how much of the denied ground is *in use*, not how much of it is KV
    /// chunks. Neither is packable — a recurrent state store's regions belong to live
    /// sequences, and record arenas are outside the compaction census — so counting them
    /// as waste makes the figure say nothing about compaction, which is what it exists to
    /// measure. Measured: Qwen3.8-Flash-Next read 4% by the arithmetic that charged the
    /// state store, against 97% by this one, with the KV pools packed to within two arenas
    /// of perfect in *both* readings; and the 30B, which has no span tenant, lost 11 of its
    /// 62 "denied" regions to record arenas holding live records.
    ///
    /// 100 when nothing is live: no frontier, nothing denied.
    pub fn efficiency_pct(&self) -> usize {
        if self.watermark == 0 {
            return 100;
        }
        (self.packed_arenas + self.unpackable_in_use()).min(self.watermark) * 100 / self.watermark
    }
}

/// What one pool's fragmentation costs, without planning anything.
///
/// The figure a compaction is judged by, and it is **arena sparsity, not region
/// holes**. A region freed below the arena frontier is reclaimed by the next claim
/// — the region free list is lowest-index-first, so a hole is exactly what the
/// allocator consumes next, and measured over a churning pool holes peak in the
/// tens and settle to one. What does *not* self-correct is an arena holding a
/// handful of live chunks: it owns its whole 16 MiB region until its **last** chunk
/// goes, and nothing moves chunks between arenas. So the damage is the gap between
/// the arenas a pool holds and the arenas its live chunks would need if they were
/// packed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fragmentation {
    /// Arenas the pool currently holds.
    pub arenas: usize,
    /// Live chunks across them.
    pub live_chunks: usize,
    /// Arenas those chunks would occupy packed — the floor.
    pub packed_arenas: usize,
}

impl Fragmentation {
    /// Arenas a perfect pack would empty, and so regions it would hand back.
    pub fn freeable_arenas(&self) -> usize {
        self.arenas.saturating_sub(self.packed_arenas)
    }

    /// Occupancy as a percentage of the ground held, 100 meaning perfectly packed.
    pub fn occupancy_pct(&self) -> usize {
        if self.arenas == 0 {
            return 100;
        }
        self.packed_arenas * 100 / self.arenas
    }
}

/// Measure one pool's fragmentation from its arenas' live counts:
/// `(arena_idx, capacity, live)` per arena, as the gid pool's `pool_arena_load`
/// gives them.
///
/// **Counts, never the census.** The figure needs how many chunks are live, not
/// which slots hold them, and each arena's live count is an atomic its refcount
/// table keeps. The occupancy census walks every arena's bitmap and builds a list
/// of its live slots; read for telemetry four times a window, under load it cost
/// 90-220 ms a read on the wave thread (BlackWorld, 2026-12-22), most of a
/// window's decode.
pub fn fragmentation(load: &[(usize, usize, usize)]) -> Fragmentation {
    let live_chunks: usize = load.iter().map(|(_, _, live)| *live).sum();
    // Capacity is uniform within a pool, but take the max rather than assuming:
    // an arena registered under a different geometry would otherwise divide by a
    // capacity no arena has.
    let capacity = load.iter().map(|(_, cap, _)| *cap).max().unwrap_or(0);
    let packed_arenas = if capacity == 0 {
        0
    } else {
        live_chunks.div_ceil(capacity)
    };
    Fragmentation {
        arenas: load.len(),
        live_chunks,
        packed_arenas,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::chunked::size_class::SizeClass;
    use crate::kv_cache::ArenaLocation;

    /// The pool under test — one rung of the ladder, on the device.
    fn gpu() -> ArenaKey {
        ArenaKey::new(SizeClass::at(5), ArenaLocation::Gpu)
    }

    /// The same rung in host memory. Same `arena_idx` namespace, different
    /// memory: the pair a plan must never bridge.
    fn cpu() -> ArenaKey {
        ArenaKey::new(SizeClass::at(5), ArenaLocation::Cpu)
    }

    fn arena(arena_idx: usize, rank: usize, capacity: usize, occupied: &[u32]) -> ArenaSlots {
        keyed(gpu(), arena_idx, rank, capacity, occupied)
    }

    fn keyed(
        key: ArenaKey,
        arena_idx: usize,
        rank: usize,
        capacity: usize,
        occupied: &[u32],
    ) -> ArenaSlots {
        ArenaSlots {
            arena_idx,
            key,
            rank,
            capacity,
            occupied: occupied.to_vec(),
        }
    }

    /// The defining property, in regions: after applying every move of a finished
    /// plan, the live arenas are the shortest rank prefix whose slots hold the
    /// population — every arena above it empty, every region a pack can release
    /// released — and no move came out of an arena that is still live, since such
    /// a move releases nothing.
    ///
    /// Asserted by simulation rather than by eyeballing the move list, because the
    /// property is about the end state and a plan that merely *looks* ordered can
    /// still leave an arena live.
    fn assert_packed(arenas: &[ArenaSlots], plan: &CompactPlan) {
        let mut order: Vec<ArenaSlots> = arenas.to_vec();
        order.sort_unstable_by_key(|a| a.rank);
        let live_total: usize = order.iter().map(|a| a.occupied.len()).sum();

        for m in &plan.moves {
            let src = order
                .iter_mut()
                .find(|a| a.arena_idx == m.from.0)
                .expect("source arena");
            let at = src
                .occupied
                .binary_search(&m.from.1)
                .expect("source slot must be occupied when its move is applied");
            src.occupied.remove(at);

            let dst = order
                .iter_mut()
                .find(|a| a.arena_idx == m.to.0)
                .expect("destination arena");
            let ins = dst
                .occupied
                .binary_search(&m.to.1)
                .expect_err("destination slot must be FREE when its move is applied");
            dst.occupied.insert(ins, m.to.1);
        }

        assert_eq!(
            order.iter().map(|a| a.occupied.len()).sum::<usize>(),
            live_total,
            "compaction must neither create nor destroy a chunk",
        );

        if plan.clipped {
            return;
        }
        // The shortest rank prefix whose capacity holds every live chunk.
        let mut held = 0usize;
        let prefix = order
            .iter()
            .take_while(|a| {
                let more = held < live_total;
                held += a.capacity;
                more
            })
            .count();
        for (at, a) in order.iter().enumerate() {
            assert!(
                at < prefix || a.occupied.is_empty(),
                "arena {} (rank {}) is live above the packed prefix of {prefix} arenas",
                a.arena_idx,
                a.rank,
            );
        }
        for m in &plan.moves {
            let src = order.iter().find(|a| a.arena_idx == m.from.0).unwrap();
            assert!(
                src.occupied.is_empty(),
                "move {m:?} came out of arena {}, which is still live — it saved nothing",
                m.from.0,
            );
        }
    }

    /// Two half-full arenas become one full arena and one empty one.
    #[test]
    fn two_half_full_arenas_pack_into_one() {
        let arenas = vec![arena(0, 0, 4, &[0, 2]), arena(1, 1, 4, &[1, 3])];
        let plan = plan_pool(&arenas, gpu(), 0).expect("there are gaps below live chunks");
        assert_packed(&arenas, &plan);
        // Four live chunks, four slots in the low arena: the high arena empties.
        assert_eq!(plan.moves.len(), 2);
        assert!(plan.moves.iter().all(|m| m.to.0 == 0));
        assert!(plan.moves.iter().all(|m| m.from.0 == 1));
        assert!(!plan.clipped);
    }

    /// **Address order, not arena index.** The arena with the LOWER rank receives,
    /// even when its `arena_idx` is the higher of the two — the case that silently
    /// packs into the wrong end of the span if the sort key is wrong.
    #[test]
    fn the_receiving_arena_is_the_one_lowest_in_the_span() {
        let arenas = vec![
            // arena_idx 90 sits LOW (rank 0); arena_idx 3 sits HIGH (rank 1).
            arena(90, 0, 4, &[0, 1]),
            arena(3, 1, 4, &[0, 1]),
        ];
        let plan = plan_pool(&arenas, gpu(), 0).expect("gaps below live chunks");
        assert_packed(&arenas, &plan);
        assert!(
            plan.moves.iter().all(|m| m.to.0 == 90 && m.from.0 == 3),
            "chunks must move toward the low ADDRESS (rank 0 = arena_idx 90): {:?}",
            plan.moves,
        );
    }

    /// An already-packed class is refused outright — a pass that moves nothing
    /// must not be reported as work.
    #[test]
    fn a_gapless_prefix_is_already_perfect() {
        let arenas = vec![arena(0, 0, 4, &[0, 1, 2, 3]), arena(1, 1, 4, &[0, 1])];
        assert_eq!(plan_pool(&arenas, gpu(), 0), None);
    }

    /// An empty class, and a class with no live chunks at all, are both no-ops.
    #[test]
    fn nothing_live_is_nothing_to_do() {
        assert_eq!(plan_pool(&[], gpu(), 0), None);
        let arenas = vec![arena(0, 0, 4, &[]), arena(1, 1, 4, &[])];
        assert_eq!(plan_pool(&arenas, gpu(), 0), None);
    }

    /// **A gap inside the arena that stays live is left.** One arena holding a
    /// chunk at slot 3 over a free slot 0 keeps its region whatever is moved
    /// inside it, so filling the gap is a copy that releases nothing.
    #[test]
    fn an_arena_that_stays_live_does_not_fill_its_own_gaps() {
        let arenas = vec![arena(7, 0, 4, &[1, 3])];
        assert_eq!(plan_pool(&arenas, gpu(), 0), None);
    }

    /// **The arena the cursors meet in is never a source**, and the arenas above it
    /// still empty. Three 8-slot arenas holding 3, 6 and 2 chunks: eleven chunks
    /// need two arenas, so the top one empties into the lowest gaps of the bottom
    /// one, and the middle one — where the walk ends — keeps all six, gaps and all.
    /// A full walk would have moved four more chunks out of it, releasing nothing.
    #[test]
    fn the_meeting_arena_keeps_its_chunks() {
        let arenas = vec![
            arena(0, 0, 8, &[0, 3, 5]),
            arena(1, 1, 8, &[0, 2, 4, 5, 6, 7]),
            arena(2, 2, 8, &[1, 6]),
        ];
        let plan = plan_pool(&arenas, gpu(), 0).expect("the top arena can be emptied");
        assert_packed(&arenas, &plan);
        assert_eq!(
            plan.moves,
            vec![
                ChunkMove {
                    from: (2, 6),
                    to: (0, 1)
                },
                ChunkMove {
                    from: (2, 1),
                    to: (0, 2)
                },
            ],
        );
    }

    /// **The same arenas empty with the drop as without it**, so the frontier falls
    /// exactly as far: whatever the occupancy of three small arenas, the arenas
    /// left live by the plan are the ones a gapless pack would leave live.
    #[test]
    fn dropping_the_meeting_arenas_moves_releases_the_same_arenas() {
        const CAP: u32 = 3;
        for mask in 0u32..(1 << (CAP * 3)) {
            let slots = |a: u32| -> Vec<u32> {
                (0..CAP)
                    .filter(|s| mask & (1 << (s + a * CAP)) != 0)
                    .collect()
            };
            let arenas: Vec<ArenaSlots> = (0..3)
                .map(|a| arena(a as usize, a as usize, CAP as usize, &slots(a)))
                .collect();
            let live: usize = arenas.iter().map(|a| a.occupied.len()).sum();
            // A gapless pack leaves live exactly the first ceil(live / CAP) arenas.
            let packed = live.div_ceil(CAP as usize);
            let mut after: Vec<usize> = arenas.iter().map(|a| a.occupied.len()).collect();
            if let Some(plan) = plan_pool(&arenas, gpu(), 0) {
                for m in &plan.moves {
                    after[m.from.0] -= 1;
                    after[m.to.0] += 1;
                }
            }
            let live_arenas: Vec<usize> = (0..3).filter(|&a| after[a] > 0).collect();
            assert!(
                live_arenas.iter().all(|&a| a < packed),
                "mask {mask:#b}: arenas {live_arenas:?} live, a pack keeps only the first {packed}",
            );
        }
    }

    /// Every relocated chunk moves exactly once, and only chunks above the final
    /// frontier move at all. This is the minimality claim in the module docs.
    #[test]
    fn each_moved_chunk_moves_once_and_only_from_above_the_frontier() {
        let arenas = vec![
            arena(0, 0, 8, &[0, 5]),
            arena(1, 1, 8, &[2, 7]),
            arena(2, 2, 8, &[1]),
        ];
        let plan = plan_pool(&arenas, gpu(), 0).expect("plenty of gaps");
        assert_packed(&arenas, &plan);

        // Five live chunks ⇒ the frontier is global ordinal 5, inside arena 0.
        // Only the chunks above it may move, and each at most once.
        let mut sources: Vec<(usize, u32)> = plan.moves.iter().map(|m| m.from).collect();
        let before = sources.len();
        sources.sort_unstable();
        sources.dedup();
        assert_eq!(before, sources.len(), "a chunk was moved twice");

        // No destination is also a source: applying a prefix of the plan must be
        // safe, which requires the two sets to be disjoint.
        let dests: Vec<(usize, u32)> = plan.moves.iter().map(|m| m.to).collect();
        for d in &dests {
            assert!(
                !sources.contains(d),
                "slot {d:?} is both a source and a destination",
            );
        }
    }

    /// A clipped pass leaves the pool strictly better packed and says so, so the
    /// caller knows to come back rather than believing the class is done.
    #[test]
    fn a_clipped_pass_is_partial_and_admits_it() {
        let arenas = vec![arena(0, 0, 8, &[7]), arena(1, 1, 8, &[0, 1, 2, 3])];
        let plan = plan_pool(&arenas, gpu(), 2).expect("gaps below live chunks");
        assert!(plan.clipped, "the cap stopped the walk");
        assert_eq!(plan.moves.len(), 2, "clipped to the cap");
        // Still sound: applying it moves chunks only downward.
        assert_packed(&arenas, &plan);
    }

    /// **A capped plan is the top of the pool.** The pass caps each pool's plan at
    /// what it can claim, and that is only sound because the walk takes sources off
    /// the right cursor: the moves a cap keeps empty the highest arenas — the ones
    /// holding the frontier — and the ones it drops are the low tail. Three sparse
    /// arenas, a pack of three moves: capped at two, both sources are the top
    /// arena's highest slots, each landing in the lowest free slot.
    #[test]
    fn a_capped_plan_empties_the_highest_arena_first() {
        let arenas = vec![
            arena(10, 0, 4, &[0]),
            arena(11, 1, 4, &[0, 1]),
            arena(12, 2, 4, &[0, 1, 3]),
        ];
        assert_eq!(
            plan_pool(&arenas, gpu(), 0).map(|p| p.moves.len()),
            Some(3),
            "the full pack is three moves"
        );
        let plan = plan_pool(&arenas, gpu(), 2).expect("gaps below live chunks");
        assert!(plan.clipped, "the cap stopped the walk short of a pack");
        assert_eq!(
            plan.moves,
            vec![
                ChunkMove {
                    from: (12, 3),
                    to: (10, 1)
                },
                ChunkMove {
                    from: (12, 1),
                    to: (10, 2)
                },
            ],
            "the top arena (rank 2) empties first, into the lowest free slots"
        );
    }

    /// The cap is honoured exactly, and a cap wider than the work is not clipping.
    #[test]
    fn a_cap_wider_than_the_work_does_not_clip() {
        let arenas = vec![arena(0, 0, 4, &[3]), arena(1, 1, 4, &[0])];
        let plan = plan_pool(&arenas, gpu(), 100).expect("gaps");
        assert!(!plan.clipped);
        assert_packed(&arenas, &plan);
    }

    /// Arenas of differing capacity (the ladder's classes differ, and a partially
    /// registered arena can differ too) must still produce one flat sequence.
    #[test]
    fn arenas_of_different_capacity_form_one_sequence() {
        let arenas = vec![
            arena(0, 0, 2, &[1]),
            arena(1, 1, 5, &[0, 4]),
            arena(2, 2, 3, &[2]),
        ];
        let plan = plan_pool(&arenas, gpu(), 0).expect("gaps below live chunks");
        assert_packed(&arenas, &plan);
    }

    /// A full low arena is never disturbed: its chunks are already where they
    /// belong, and moving them would be the pure cost the sparsity policy paid.
    #[test]
    fn a_full_low_arena_is_never_a_source() {
        let arenas = vec![
            arena(0, 0, 4, &[0, 1, 2, 3]),
            arena(1, 1, 4, &[3]),
            arena(2, 2, 4, &[0]),
        ];
        let plan = plan_pool(&arenas, gpu(), 0).expect("gaps in the upper arenas");
        assert_packed(&arenas, &plan);
        assert!(
            plan.moves.iter().all(|m| m.from.0 != 0),
            "the full low arena must not be touched: {:?}",
            plan.moves,
        );
    }

    /// **A mixed census never plans across pools.**
    ///
    /// GPU and CPU arenas share one `arena_idx` namespace, so a census filtered by
    /// stride alone contains both. Here the host arenas are the ones lowest in
    /// rank — the most attractive destinations a rank-ordered walk could pick —
    /// and the plan must still not touch them: a copy from device to host memory
    /// either faults or silently writes bytes no attention kernel reads.
    #[test]
    fn a_mixed_census_never_plans_across_pools() {
        let arenas = vec![
            keyed(cpu(), 100, 0, 4, &[]),
            keyed(cpu(), 101, 1, 4, &[0]),
            keyed(gpu(), 5, 2, 4, &[3]),
            keyed(gpu(), 6, 3, 4, &[0]),
        ];
        let plan = plan_pool(&arenas, gpu(), 0).expect("the GPU pool has gaps below live chunks");
        assert_eq!(plan.key, gpu());
        for m in &plan.moves {
            assert!(
                (m.from.0 == 5 || m.from.0 == 6) && (m.to.0 == 5 || m.to.0 == 6),
                "a move left the GPU pool: {m:?}",
            );
        }
        // And the host pool plans independently, on its own ranks.
        let host = plan_pool(&arenas, cpu(), 0);
        assert!(
            host.is_some_and(|p| p.key == cpu() && p.moves.iter().all(|m| m.to.0 == 100)),
            "the host pool packs into its own lowest arena",
        );
    }

    /// **Sparsity is the damage, and this is the number.** Four arenas holding
    /// one chunk each would pack into one, so three regions are recoverable —
    /// and no amount of region-level reuse recovers them, because each arena
    /// keeps its region until its last chunk goes.
    #[test]
    fn fragmentation_counts_the_arenas_a_pack_would_empty() {
        let load = [(0, 4, 1), (1, 4, 1), (2, 4, 1), (3, 4, 1)];
        let f = fragmentation(&load);
        assert_eq!(f.arenas, 4);
        assert_eq!(f.live_chunks, 4);
        assert_eq!(f.packed_arenas, 1, "four chunks fit one 4-slot arena");
        assert_eq!(f.freeable_arenas(), 3);
        assert_eq!(f.occupancy_pct(), 25);
    }

    /// A packed pool reports nothing recoverable — the figure must not cry wolf
    /// on a healthy pool, or the telemetry it feeds is noise.
    #[test]
    fn a_packed_pool_is_not_fragmented() {
        let f = fragmentation(&[(0, 4, 4), (1, 4, 2)]);
        assert_eq!(f.live_chunks, 6);
        assert_eq!(f.packed_arenas, 2, "6 chunks need 2 arenas of 4");
        assert_eq!(f.freeable_arenas(), 0);
        assert_eq!(f.occupancy_pct(), 100);
    }

    fn load_of(arenas: &[ArenaSlots]) -> Vec<ArenaLoad> {
        arenas
            .iter()
            .map(|a| ArenaLoad {
                arena_idx: a.arena_idx,
                rank: a.rank,
                capacity: a.capacity,
                live: a.occupied.len(),
            })
            .collect()
    }

    /// **A bounded walk over both ends plans what the walk over the whole pool
    /// does.** Six 4-slot arenas, ranks 0-5 (indices 10-15): rank 0 holds one, rank 1
    /// is full, ranks 2-3 are full, rank 4 holds two and rank 5 holds three. Two
    /// moves take two of rank 5's chunks into two of rank 0's three free slots; the
    /// subset is rank 0 and rank 5 alone, each with more than two to give, and the
    /// plan over it is the whole pool's, move for move, clipped as it is. Three moves
    /// leave rank 5 with nothing past them, so rank 4 joins as a source, and is read
    /// once though its two free slots make it a destination too. Unbounded, the pool is
    /// censused whole.
    #[test]
    fn a_bounded_walk_censuses_both_ends_and_plans_as_the_whole_pool() {
        let pool = vec![
            arena(10, 0, 4, &[2]),
            arena(11, 1, 4, &[0, 1, 2, 3]),
            arena(12, 2, 4, &[0, 1, 2, 3]),
            arena(13, 3, 4, &[0, 1, 2, 3]),
            arena(14, 4, 4, &[0, 3]),
            arena(15, 5, 4, &[0, 1, 3]),
        ];
        let subset = census_subset(&load_of(&pool), 2).expect("the ends do not meet");
        let mut sorted = subset.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![10, 15]);
        let picked: Vec<ArenaSlots> = pool
            .iter()
            .filter(|a| subset.contains(&a.arena_idx))
            .cloned()
            .collect();
        let whole = plan_pool(&pool, gpu(), 2).unwrap();
        let part = plan_pool(&picked, gpu(), 2).unwrap();
        assert_eq!(part, whole);
        assert_eq!(
            whole.moves,
            vec![
                ChunkMove {
                    from: (15, 3),
                    to: (10, 0)
                },
                ChunkMove {
                    from: (15, 1),
                    to: (10, 1)
                },
            ]
        );
        assert!(whole.clipped);
        let mut meeting = census_subset(&load_of(&pool), 3).expect("bounded");
        meeting.sort_unstable();
        assert_eq!(meeting, vec![10, 14, 15], "the three full arenas stay unread");
        assert_eq!(census_subset(&load_of(&pool), 0), None, "unbounded");
    }

    /// **Exhaustive: the bounded census changes no plan.** Every occupancy of four
    /// 3-slot arenas at every bound, alone and with an empty arena provisioned below
    /// them after the census, plans move for move as the whole pool does.
    #[test]
    fn every_bounded_census_plans_as_the_whole_pool() {
        const CAP: u32 = 3;
        for mask in 0u32..(1 << (CAP * 4)) {
            let pool: Vec<ArenaSlots> = (0..4u32)
                .map(|a| {
                    let slots: Vec<u32> = (0..CAP)
                        .filter(|s| mask & (1 << (s + a * CAP)) != 0)
                        .collect();
                    arena(a as usize, a as usize + 1, CAP as usize, &slots)
                })
                .collect();
            for max_moves in 1..=(CAP as usize * 4) {
                let subset = census_subset(&load_of(&pool), max_moves).expect("bounded");
                let mut distinct = subset.clone();
                distinct.sort_unstable();
                distinct.dedup();
                assert_eq!(distinct.len(), subset.len(), "an arena is read once");
                let mut read: Vec<ArenaSlots> = pool
                    .iter()
                    .filter(|a| subset.contains(&a.arena_idx))
                    .cloned()
                    .collect();
                let mut whole = pool.clone();
                assert_eq!(
                    plan_pool(&read, gpu(), max_moves),
                    plan_pool(&whole, gpu(), max_moves),
                    "mask {mask:#b} at {max_moves}"
                );
                let fresh = arena(9, 0, CAP as usize, &[]);
                read.push(fresh.clone());
                whole.push(fresh);
                assert_eq!(
                    plan_pool(&read, gpu(), max_moves),
                    plan_pool(&whole, gpu(), max_moves),
                    "mask {mask:#b} at {max_moves}, with a fresh arena below"
                );
            }
        }
    }

    /// A run of occupied slots ends at the first gap, wherever in the list it is.
    #[test]
    fn a_run_of_occupied_slots_ends_at_the_first_gap() {
        assert_eq!(occupied_run(&[]), 0);
        assert_eq!(occupied_run(&[7]), 1);
        assert_eq!(occupied_run(&[7, 9, 10]), 1);
        assert_eq!(occupied_run(&[7, 8, 9, 11]), 3);
        assert_eq!(occupied_run(&[0, 1, 2, 3, 4]), 5);
        for gap in 1..40u32 {
            let list: Vec<u32> = (0..40).filter(|&s| s != gap).collect();
            assert_eq!(occupied_run(&list), gap as usize);
        }
    }

    /// An empty pool is not fragmented and does not divide by zero.
    #[test]
    fn an_empty_pool_reports_nothing() {
        let f = fragmentation(&[]);
        assert_eq!(f.freeable_arenas(), 0);
        assert_eq!(f.occupancy_pct(), 100);
        let f = fragmentation(&[(0, 4, 0), (1, 4, 0)]);
        assert_eq!(f.live_chunks, 0);
        assert_eq!(f.freeable_arenas(), 2, "both are reclaimable as they stand");
    }

    /// **The highest live arena is the marker, and it is what kills weights.**
    ///
    /// The tier stands above the frontier and `weight_floor` is measured from
    /// there, so the weight side's ground is set by *where the topmost live arena
    /// sits* — not by how many arenas are live and not by how full they are. This
    /// pins the decomposition: 900 live arenas under a frontier of 1,000, whose
    /// chunks would pack into 300, denies 700 regions — 100 because the frontier is
    /// held high by stragglers, 600 because the arenas are sparse.
    #[test]
    fn the_frontier_is_the_marker_and_the_loss_decomposes() {
        let g = GroundLost {
            watermark: 1000,
            live_arenas: 900,
            packed_arenas: 300,
            span_regions: 0,
            record_regions: 0,
        };
        assert_eq!(g.arena_holes(), 100, "free regions below the frontier");
        assert_eq!(g.sparsity(), 600, "regions a chunk pack would release");
        assert_eq!(
            g.total(),
            700,
            "and the total is the frontier minus the floor"
        );
        assert_eq!(
            g.arena_holes() + g.sparsity(),
            g.total(),
            "the two losses must sum to the whole, or one is being double counted",
        );
    }

    /// **Efficiency is measured against the FRONTIER, not the live count.**
    ///
    /// A straggler holding one high arena over a mostly-free span is the state that
    /// kills decode, and dividing by `live_arenas` would score it as perfect. Here
    /// 300 packed arenas under a frontier of 1,000 is 30% however few arenas are
    /// live.
    #[test]
    fn efficiency_is_measured_against_the_frontier() {
        let straggler = GroundLost {
            watermark: 1000,
            live_arenas: 310,
            packed_arenas: 300,
            span_regions: 0,
            record_regions: 0,
        };
        assert_eq!(
            straggler.efficiency_pct(),
            30,
            "a high straggler over empty ground is 30% efficient, not 96%",
        );
        // The same packed floor with the frontier where it belongs is perfect.
        let packed = GroundLost {
            watermark: 300,
            live_arenas: 300,
            packed_arenas: 300,
            span_regions: 0,
            record_regions: 0,
        };
        assert_eq!(packed.efficiency_pct(), 100);
    }

    /// **A span tenant's regions are in use, not fragmentation.**
    ///
    /// A recurrent state store claims whole regions from the same free list and holds
    /// them for as long as its sequences live, so the frontier it pushes up is ground
    /// nothing can pack. Counted as loss, a perfectly packed pool scores arbitrarily
    /// badly: these are Qwen3.8-Flash-Next's measured figures, which read 4% by that
    /// arithmetic with the KV pools two arenas off perfect.
    #[test]
    fn a_span_tenants_regions_are_in_use_not_lost() {
        let flash_next = GroundLost {
            watermark: 310,
            live_arenas: 303,
            packed_arenas: 15,
            span_regions: 286,
            record_regions: 0,
        };
        assert_eq!(
            flash_next.efficiency_pct(),
            97,
            "the KV pools are packed; the frontier is the state store's",
        );
        assert_eq!(
            flash_next.sparsity(),
            2,
            "two arenas of air, and that is all"
        );
        assert_eq!(flash_next.arena_holes(), 7, "seven regions nobody holds");
        assert_eq!(flash_next.total(), 9, "nine regions a pack could recover");
        assert_eq!(
            flash_next.arena_holes() + flash_next.sparsity(),
            flash_next.total(),
            "the two losses must still sum to the whole",
        );

        // Charged as loss instead, the same pool reads as catastrophically fragmented
        // — which is the reading this field exists to remove.
        assert_eq!(
            GroundLost {
                span_regions: 0,
                record_regions: 0,
                ..flash_next
            }
            .efficiency_pct(),
            4,
        );
    }

    /// **A record arena's regions are in use, not fragmentation either.**
    ///
    /// `gpu_class_stats` reports `ArenaKind::Band` pools only — deliberately, so a record
    /// arena pollutes neither the fragmentation figure nor the relief decisions reading it
    /// — which leaves it in no size-class row and therefore in nothing a consumer sums.
    /// Charged as waste it makes a perfectly packed pool look fragmented, and unlike the
    /// span-tenant case it bites the models that have no span tenant at all. These are the
    /// 30B's measured figures: 206 of 206 arenas packed, 11 record arenas, 51 genuine
    /// holes.
    #[test]
    fn a_record_arenas_regions_are_in_use_not_lost() {
        let thirty_b = GroundLost {
            watermark: 268,
            live_arenas: 217,
            packed_arenas: 206,
            span_regions: 0,
            record_regions: 11,
        };
        assert_eq!(
            thirty_b.sparsity(),
            0,
            "the pools are packed — no chunk pack would release anything",
        );
        assert_eq!(
            thirty_b.total(),
            51,
            "so the whole loss is the stranded free regions, not the records",
        );
        assert_eq!(thirty_b.efficiency_pct(), 80);
        // Charged as waste instead, the same pool reads as materially worse and the figure
        // stops being about compaction.
        assert_eq!(
            GroundLost {
                record_regions: 0,
                ..thirty_b
            }
            .efficiency_pct(),
            76,
        );
    }

    /// A span tenant holding the whole frontier is fully efficient, and the
    /// percentage cannot exceed 100 even if the two halves are read a moment apart.
    #[test]
    fn a_frontier_that_is_all_span_tenant_is_fully_efficient() {
        let all_span = GroundLost {
            watermark: 64,
            live_arenas: 64,
            packed_arenas: 0,
            span_regions: 64,
            record_regions: 0,
        };
        assert_eq!(all_span.efficiency_pct(), 100);
        assert_eq!(all_span.total(), 0);
        // The class rows and the region counters come from one publish but not one
        // lock, so a region released between them must not produce 106%.
        let skewed = GroundLost {
            watermark: 64,
            live_arenas: 64,
            packed_arenas: 4,
            span_regions: 64,
            record_regions: 0,
        };
        assert_eq!(skewed.efficiency_pct(), 100);
        assert_eq!(skewed.total(), 0);
    }

    /// Nothing live is not a failure: no frontier means nothing denied.
    #[test]
    fn an_idle_pool_is_fully_efficient() {
        assert_eq!(GroundLost::default().efficiency_pct(), 100);
    }

    /// A perfectly packed pool at a frontier equal to its live count denies
    /// nothing — the healthy state, and the figure must read zero for it.
    #[test]
    fn a_packed_pool_at_its_own_frontier_denies_nothing() {
        let g = GroundLost {
            watermark: 300,
            live_arenas: 300,
            packed_arenas: 300,
            span_regions: 0,
            record_regions: 0,
        };
        assert_eq!(g.arena_holes(), 0);
        assert_eq!(g.sparsity(), 0);
        assert_eq!(g.total(), 0);
    }

    /// **Sparsity alone can be the whole loss, with no holes at all.** This is the
    /// state every measured run reached: allocation refills holes on the next
    /// claim, so `watermark == live`, while the arenas stay half empty. A figure
    /// that only counted holes would report a healthy pool here.
    #[test]
    fn a_contiguous_but_sparse_pool_still_denies_ground() {
        let g = GroundLost {
            watermark: 1915,
            live_arenas: 1915,
            packed_arenas: 1800,
            span_regions: 0,
            record_regions: 0,
        };
        assert_eq!(g.arena_holes(), 0, "no holes — the allocator refilled them");
        assert_eq!(g.sparsity(), 115);
        assert_eq!(g.total(), 115, "and the loss is real regardless");
    }

    /// Two pools whose arenas interleave in the span: the merged list drains the
    /// highest region first whichever pool owns it, and each pool's moves keep their
    /// plan order, so any prefix of the merge is a prefix of both plans.
    #[test]
    fn the_merge_drains_the_top_of_the_span_first_across_pools() {
        let other = ArenaKey::new(SizeClass::at(6), ArenaLocation::Gpu);
        // Pool `gpu()`: arena 10 at rank 0 (one live), arena 11 at rank 3 (two live).
        // Pool `other`: arena 20 at rank 1 (one live), arena 21 at rank 2 (two live).
        let census = vec![
            arena(10, 0, 4, &[0]),
            arena(11, 3, 4, &[1, 2]),
            keyed(other, 20, 1, 4, &[0]),
            keyed(other, 21, 2, 4, &[0, 3]),
        ];
        let plans: Vec<CompactPlan> = [gpu(), other]
            .into_iter()
            .filter_map(|k| plan_pool(&census, k, 0))
            .collect();
        let rank_of = |idx: usize| census.iter().find(|a| a.arena_idx == idx).unwrap().rank;
        let merged = by_source_rank(&plans, rank_of);
        assert_eq!(
            merged,
            vec![
                (
                    ChunkMove {
                        from: (11, 2),
                        to: (10, 1)
                    },
                    gpu()
                ),
                (
                    ChunkMove {
                        from: (11, 1),
                        to: (10, 2)
                    },
                    gpu()
                ),
                (
                    ChunkMove {
                        from: (21, 3),
                        to: (20, 1)
                    },
                    other
                ),
                (
                    ChunkMove {
                        from: (21, 0),
                        to: (20, 2)
                    },
                    other
                ),
            ],
        );
    }

    /// Within one arena the plan's own order stands: the sort is stable and keyed on
    /// the arena's rank alone.
    #[test]
    fn the_merge_keeps_a_pools_order_within_an_arena() {
        let census = vec![arena(0, 0, 8, &[0]), arena(1, 1, 8, &[1, 4, 6])];
        let plans = vec![plan_pool(&census, gpu(), 0).unwrap()];
        let merged = by_source_rank(&plans, |idx| idx);
        let own: Vec<ChunkMove> = merged.iter().map(|(m, _)| *m).collect();
        assert_eq!(own, plans[0].moves);
    }

    /// A pool absent from the census is not an error and not a plan.
    #[test]
    fn a_pool_with_no_arenas_is_no_plan() {
        let arenas = vec![keyed(cpu(), 1, 0, 4, &[1])];
        assert_eq!(plan_pool(&arenas, gpu(), 0), None);
    }

    /// Exhaustive over small configurations: whatever the occupancy, the plan
    /// packs it and never moves a chunk upward.
    #[test]
    fn every_small_configuration_packs() {
        const CAP: u32 = 3;
        for mask in 0u32..(1 << (CAP * 2)) {
            let a0: Vec<u32> = (0..CAP).filter(|s| mask & (1 << s) != 0).collect();
            let a1: Vec<u32> = (0..CAP).filter(|s| mask & (1 << (s + CAP)) != 0).collect();
            let arenas = vec![
                arena(0, 0, CAP as usize, &a0),
                arena(1, 1, CAP as usize, &a1),
            ];
            let Some(plan) = plan_pool(&arenas, gpu(), 0) else {
                // Refused ⇒ no arena can be emptied: the upper one is empty, or the
                // population needs both.
                assert!(
                    a1.is_empty() || a0.len() + a1.len() > CAP as usize,
                    "mask {mask:#b} was refused but arena 1 could be emptied: {a0:?} {a1:?}",
                );
                continue;
            };
            assert_packed(&arenas, &plan);
            for m in &plan.moves {
                let from_ord = m.from.0 * CAP as usize + m.from.1 as usize;
                let to_ord = m.to.0 * CAP as usize + m.to.1 as usize;
                assert!(
                    to_ord < from_ord,
                    "mask {mask:#b}: chunk moved upward {:?} -> {:?}",
                    m.from,
                    m.to,
                );
            }
        }
    }
}
