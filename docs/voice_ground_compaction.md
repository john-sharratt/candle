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

### 3.2 Unmounted: the block is the cache's

The block's slots are on the zone's free list like any other, and the cache fills
them first, since they are the lowest indices. Nothing about the expert cache
differs from a card with no voice parasite.

### 3.3 Mounting: the zone lends the block

`WeightZone::lend(N)` answers a plan of the same shape a retraction answers
(`RetractPlan`, `weight_zone.rs:137-158`), over the prefix `[0, N)` instead of a
suffix. It also takes the prefix off the free list and out of the zone's capacity:
- **relocate:** the hottest experts in the block move to free slots above it, or to
  slots of colder experts there, hottest first;
- **displace:** those colder experts are dropped first;
- **evict:** the rest of the block's experts are dropped. Every expert has a copy in
  the cold tier, so a drop costs a later reload and nothing else.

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
`WeightZone::return_lent()` puts `[0, N)` back on the free list and into the zone's
capacity. The cache refills them on demand, lowest index first.

### 3.5 Its addresses never change

The block is at the same addresses for the life of the process, so:
- the step graphs are captured once, at the first mount, and kept across unmounts.
  An exec holds addresses, not memory, and the next mount puts the same buffers back
  at the same addresses;
- no move, no rebase and no re-capture is ever needed while a call runs.

### 3.6 What the boundary may not do while it is lent

- **A retraction may not reach the block.** Retractions take a suffix, at the
  floor end, so they reach low indices only when the zone retracts to fewer than `N`
  slots. While the block is lent, the zone's effective floor is `N` plus its own
  stated floor (`WeightZone::min_capacity`), and `retract_to` clamps there.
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

- **Lend:** a zone with the block full of experts of known heat answers a plan
  that moves the hottest into free slots above it, displaces the coldest above,
  evicts the rest, and leaves `[0, N)` off the free list and out of capacity.
  Asserted against raw slot indices.
- **Return:** `[0, N)` is back on the free list, and the next allocations take it
  first.
- **The floor while lent:** `retract_to` stops at `N` plus the stated floor; with
  the block returned it stops at the stated floor.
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
