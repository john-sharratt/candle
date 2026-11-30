# The voice parasite's ground: lent from the expert zone

**Status:** design, 2026-11-30. Answers to `docs/npcd_discord_voice.md` §6.2 and
`docs/parasite_model.md` §9.5.

## 0. The decision

The voice parasite (Mimi, the PersonaPlex front end, the Kyutai transcriber) does not
stand on the KV side of the span at all. At boot on BlackWorld, the expert zone sets
aside its **rightmost slots** as the **voice block**, one contiguous stretch at the
span's right edge, ~7.6 GiB.
- **While the voice models are unmounted,** the block is ordinary expert slots and
  the cache fills it like any other.
- **While they are mounted,** the zone lends the block to the parasite. Its experts
  are moved out or dropped, and the parasite's weights and call state stand there at
  the same addresses every time.

The KV side never sees the block, so a mounted voice parasite cannot pin the
frontier, compaction never has to move it, and its addresses never change. §1–§2 are
why the KV side was the wrong home. §3 onward is the design.

## 1. The span, as the code has it

- **One reservation per card, left to right:** the fixed block (held bootstrap,
  persistence staging), the dense weights, the KV regions, the wave transient tier
  (only while a forward runs), and the expert slots (`region_pool/mod.rs`).
  `weight_floor` is the moving boundary between the KV side and the expert zone.
- **The expert zone is one array of equal slots, indexed from the right.** Slot 0
  is the rightmost slot in the span. Addresses descend as the index rises, and the
  free list hands out the lowest index first (`weight_zone.rs:160-206`). A
  retraction takes a suffix of the index space, at the floor end, so low indices are
  the ones no boundary move ever reaches.
- **The frontier is `live_watermark`:** one past the highest live KV-side region
  (`region_pool_impl.rs:433`). The tier stands flush on it. The weight side reaches
  only ground above it: `set_weight_floor` refuses to cut a live region, and growth
  refuses as `Refusal::Fragmented` when the free ground is all holes
  (`region_pool_impl.rs:514-523`, `growth_policy.rs:380-381`).

## 2. Why not the KV side

A guest's ground today is span regions claimed from the KV side
(`guest/ground.rs`). Every guest so far stands for one drain with nothing forwarding
(`guest/drain.rs`). A call's ground would stand for hours beside Zen, and that
breaks three things.

### 2.1 It lands on top

`GuestGround::claim` asks for runs of up to 64 regions, halving on refusal
(`ground.rs:246-290`). A busy span's holes are scattered, so the large asks land on
fresh ground or on ground bought from the floor (`claim_region.rs:185-211`). Either
way, the mount becomes the new frontier.

### 2.2 It pins the frontier, and every hole below it is lost

The frontier plan (`frontier_relocations`, `span_layout.rs:90-112`) walks down from
the top over a tenant's own regions and **stops at the first live region it does not
hold.** KV above the voice ground packs down, but the frontier stops at the voice
ground's top. Every hole KV churn opens below it is then ground the expert zone
cannot reach.

Other tenants that pinned the frontier this way have measured:

| Where | Holes below the pinned frontier | Ground |
|---|---:|---:|
| WhiteWorld, held ground at region 629 (`held_ground_elimination.md` §4) | 165–194 | 2.6–3.0 GiB |
| WhiteWorld, cohorts refused a tier (2026-10-19, `pack_pools.rs:131-141`) | 346 | 5.4 GiB |
| BlackWorld, span tenants' pass under held ground (2026-11-17, `compaction_stall.rs:132-136`) | 702 | 11 GiB |
| BlackWorld, frontier frozen by an empty reserve arena (2026-11-08) | 1,333–2,300 | 21–36 GiB |

So a voice ground on the KV side would cost Zen its own size plus those holes. It
would also need a relocation mechanism of its own: plans made between Zen's forwards,
a memmove at a step boundary, and step graphs re-captured at new addresses.

### 2.3 The scheduler cannot see it

`frontier_holder` names the KV pools, held ground or a slot tenant
(`pack_pools.rs:212-232`), so it calls guest ground "unaccounted". The gate then runs
the span tenants' pass, which cannot move it (`compaction_stall.rs:72-80`), and the
stall gate holds that pass until the next hole opens and the cycle repeats
(`compaction_stall.rs:137-156`).

## 3. The voice block

### 3.0 Where it is, and where the zone thinks it is

The zone is tuned on **position**, and its position is a slot's index from the
right edge. Three rules rest on it:
- **Allocation takes the lowest free index** (`WeightZone::alloc`, `weight_zone.rs:363-375`).
  The cache has no free list of its own, so every install takes the rightmost free
  slot: a miss, a promotion, the stager, the promotion ring
  (`cache/bookkeeping.rs:188-195`, `pipeline/ring.rs:240`, `stager.rs:1093,1236`).
- **The startup fill goes in fill order, and the pinned rows go first and whole**
  (`pinned::vram_startup_set`, `startup.rs:230-236`). So slots `[0, P)` hold every
  pinned expert. A pinned expert has no pack or warm copy, and no eviction or
  retraction may drop it (`bookkeeping.rs:161-181`).
- **The temperature gradient.** New slots appear at the highest indices, "used last
  and lost first" (`grow_to`). A retraction takes a suffix and relocates its hottest
  occupants into the surviving free slots **rightmost first** (`retract_within`,
  `weight_zone.rs:474-541`). An expert evicted at the floor end that is still hot
  comes back further right. So hot, stable experts collect at low indices and churn
  collects at the floor end, which keeps each retraction cheap
  (`archived/elastic_vram_partition.md`, "Why the gradient emerges").

So slots `[0, N)`, the physical right edge, are the zone's **most stable ground**:
the pinned rows and the experts that have survived longest. Lending them as they
are would mean relocating the pinned set, which has nowhere else to go, and the
hottest experts the cache holds. Every lend would tear the gradient down from its
stable end.

**The block is therefore physically at the right edge and logically at the top.**
Its addresses are `[0, N)`, so it never meets the KV boundary. In every ordering the
zone makes, it ranks **after** every other slot, as if it were the volatile margin:
- **The free list is ordered by rank.** The key is `(in_block, index)`, not
  `index`, so `alloc` hands out every non-block slot, rightmost first, before any
  block slot. The startup fill, and therefore the pinned rows, land at `[N, N + P)`.
  The block takes only what is filled last: the final rounds of the spread deal, the
  least valuable startup experts.
- **A retraction's destinations go by rank.** A hot doomed expert moves to the
  lowest-*ranked* free survivor, a non-block slot, before a block slot. A hot expert
  is never parked in the block when there is room elsewhere.
- **Diagnostics go by rank.** `score_weighted_mean_index` measures the gradient
  over ranks, so a healthy zone still reads hot toward rank 0.

Rank changes nothing about *who* is evicted. That stays temperature, as it always
has: "position decides where, temperature decides who" (`bookkeeping.rs:191-192`).

**The geometry stays physical.** Capacity, `slot_base`, the frontier the KV side is
told (`frontier`, `frontier_for_capacity`) and a retraction's doomed suffix are all
physical indices, unchanged. The owner check's address decode
(`moe_bucketize_live.cuh:70-72`) is physical and unchanged too.

**Every floor counts the block.** A retraction takes the physical suffix, and the
pinned set now stands at `[N, N + P)`. So a floor that does not count the block
would let a retraction reach the pinned rows and park them in the block:
- `min_capacity` is `N + floor` while a block exists, lent or not;
- `ZoneFloor::Paused`, the guest drain's floor, is `N + pinned_slots`
  (`bookkeeping.rs:249-252`);
- the drain's below-floor concession (`retract_within` from
  `concede_for_guest`) never goes below `N + pinned_slots`.

### 3.1 Where and how big

- **Where:** expert slots `[0, N)`, the bytes `[span_end − N·slot_bytes, span_end)`.
  One contiguous stretch, so the parasite's placements are one run and none crosses
  a boundary (`ground.rs` `Bump`).
- **How big:** `N = ⌈voice ground ÷ slot_bytes⌉`, with the voice ground read from
  the voice pack's tensor table plus the call slots and activations (`npcd_discord_voice.md`
  §6.3, ~7.6 GiB).
- **Set at boot:** when the expert zone is built on a member that hosts the voice
  parasite (BlackWorld only), before the first forward. It is part of the zone from
  then on.

### 3.2 Unmounted: the block is the cache's, last

The block's slots are on the zone's free list, ranked after every other slot
(§3.0). The cache fills them only once the rest of the zone is full, and a slot
freed in the block is refilled only when no other slot is free. On a card the
working set fills, the block holds the cache's least-valued experts: whatever lands
last, and whatever the eviction policy leaves there because nothing colder stood
elsewhere.

### 3.3 Mounting: the zone lends the block

`WeightZone::lend(N)` answers a plan of the same shape a retraction answers
(`RetractPlan`, `weight_zone.rs:137-158`), with the block as the doomed set instead
of a suffix. It also takes the block off the free list and out of the zone's
available slots:
- **relocate:** a block expert hotter than the coldest displaceable expert outside
  the block moves there, hottest first, and into free non-block slots before that;
- **displace:** those colder experts are dropped first;
- **evict:** the rest of the block's experts are dropped. No pinned expert is ever
  in the block (§3.0), so every one of them has a pack or warm copy, and a drop costs
  a later reload and nothing else.

Because the block ranks last, a lend mostly evicts and rarely relocates. The trade
is the one a retraction already makes at the floor end, with the same key
(`retract_zone`'s keep key: pinned first, then the score scaled by the reload tier,
`bookkeeping.rs:257-273`).

The cache carries the plan out as it carries out a retraction:
1. **The copies** run on the expert pipeline, between forwards.
2. **The live table** is retargeted, or zeroed, for every entry that named a slot in
   the block.
3. **The block is the parasite's** only once every slot in it is reclaimable: no
   invocation that could have snapshotted one of its addresses is still running
   (`expert_lre/reclaim.rs`). That is invariant 7's rule for a captured address.

Then the parasite's weights are copied in through the staging pair, ~1.7 s for
~5.3 GiB (`parasite_model.md` §6), and declared read-only.

### 3.4 Unmounting: the block goes back

The parasite drops its views, `readonly_regions` releases the block, and
`WeightZone::return_lent()` puts `[0, N)` back on the free list, ranked last as
always, and into the zone's available slots. The cache refills them only as the
rest of the zone fills.

### 3.5 Its addresses never change

The block is at the same addresses for the life of the process, so:
- the step graphs are captured once, at the first mount, and kept across unmounts.
  An exec holds addresses, not memory, and the next mount puts the same buffers back
  at the same addresses;
- no move, no rebase and no re-capture is ever needed while a call runs.

### 3.6 What the boundary may not do

- **A retraction may not reach the block or the pinned rows.** Retractions take a
  physical suffix at the floor end. With the floors of §3.0 counting the block,
  `retract_to` and `retract_within` clamp at `N` plus the floor they are given, lent
  or not.
- **`SlotIntegrity`** (`expert_lre/slot_integrity.rs`) checks the zone's resident
  slots. While the block is lent it holds no expert, so the checks skip `[0, N)`.
  `readonly_regions` covers it instead.

### 3.7 What the KV side gives up

Nothing it can use. The KV side buys ground from the floor end of the zone, and the
zone never retracts below its own floor. On BlackWorld that floor is far above `N`
slots from the right edge, so the block is ground the KV side never reaches in
practice. A KV side that would need the zone below `N` plus its floor is refused at
the floor, as it is today.

## 4. What it costs Zen

- **Unmounted:** nothing. The block is expert slots.
- **Mounted:** exactly the block, ~7.6 GiB of expert residency. It is never more:
  no hole is lost, and no frontier is pinned.
- **The mount:** the lend plan's copies (hot experts moving out of the block),
  bounded by the block's size, plus the weight copy from staging. Neither stops
  Zen's forwards.

## 5. Accounting

### 5.1 The zone reports what it holds

While the block is lent, the zone's capacity and its stats exclude it
(`WeightZoneStats`). So does the weight-zone figure admission reads its residency
from (`interleave::effective_weight_zone_bytes`), and the resident fraction the
planner's hit exponent is learned against (`rate/learn.rs`, `observe_hit_rate`).
Counting a lent block as expert ground would overstate residency by ~7.6 GiB for the
whole of a call.

### 5.2 The planner learns Zen's card, not Zen's card with a call on it

The wave planner learns its copy rate, layer time and decode fit from each forward's
wall time (`rate/learn.rs` `observe_prefill`, `rate/decode.rs` `observe_decode`).
An awake call takes a few milliseconds of every 80 ms on a higher-priority stream,
and shares DRAM bandwidth with a decode that is memory-bound. So Zen's forwards
measure slower during a call, the learned rates drift toward that, and after the call
they relearn at the dampened rate.

The parasite therefore publishes its **duty**, an awake step's time (p50) over the
80 ms frame:
- **Learning** divides a forward's measured time by `1 + duty` before folding it in.
- **Projection** multiplies projected forward and step times by `1 + duty` while a
  call is awake.

With no call awake, duty is zero and both are the identity.

## 6. Tests

- **Rank:** on a zone with a block, `alloc` hands out every non-block slot, lowest
  index first, before the first block slot. The startup set's pinned rows land at
  `[N, N + P)`. A retraction relocates a hot doomed expert into a free non-block
  slot while one exists, and into a block slot only after.
- **Floors:** `min_capacity`, `ZoneFloor::Paused` and the drain's concession each
  stop at `N` plus their own floor, so no retraction reaches a pinned expert.
- **Lend:** a zone with the block full of experts of known heat answers a plan
  that moves the hottest into free slots above it, displaces the coldest above,
  evicts the rest, and leaves `[0, N)` off the free list and out of capacity.
  Asserted against raw slot indices.
- **Return:** `[0, N)` is back on the free list, and the next allocations take it
  first.
- **A lend touches no pinned expert.** On a zone straight from the startup fill,
  with every score at its starting value, it relocates nothing and evicts the
  block's experts: none is hotter than a displaceable expert outside it.
- **Reclaim:** the block is handed to the parasite only once every retargeted
  entry's row is reclaimable, as `reclaim.rs`'s tests drive it.
- **Accounting:** `WeightZoneStats` and the effective weight zone fall by exactly
  the block while it is lent. The planner, fed forwards slowed by `1 + duty`, learns
  the layer time it learns with no call; with duty zero its projections are
  unchanged.
- **Fixed addresses:** two mounts in one process place every tensor at the same
  address, and the second mount captures no graph.

## 7. Corrections this makes to the voice design

1. **The ground comes from the voice block,** not from KV regions through the
   shedding ladder. A mount therefore cannot be refused for room, and
   `npcd_discord_voice.md`'s "if the ordinary rungs cannot place it" case goes.
2. **The per-call state is larger than first written.** The front end is Moshi's
   7B, 32 layers at d = 4096. A context of 3,000 frames holds 2 × 4096 × 32 values
   a frame in K and V: ~1.5 GiB a call in BF16, ~0.8 GiB in this tree's `Q8_0` KV
   format, which the call slots use. The ground is ~7.6 GiB. The context length and
   the transcriber's own state are checked at the port.
3. **The duty correction** (§5.2) is needed whichever home the ground has.

## 8. To measure in build step 3

- The lend plan's copy time and how many experts it drops, on BlackWorld at
  ordinary load.
- Zen's decode rate with the block returned, lent but no call awake, and during an
  awake call.
- The learned layer time after an hour's call, against its value before.
