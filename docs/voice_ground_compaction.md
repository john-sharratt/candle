# The voice parasite's ground: lent from the expert zone

**Status:** the block, its lend and return, and the accounting are built (§9);
the voice parasite's mount onto it is not. Designed 2026-11-30. Answers to `docs/npcd_discord_voice.md` §6.2 and
`docs/parasite_model.md` §9.5.

## 0. The decision

The voice parasite (Mimi, the PersonaPlex front end, the Kyutai transcriber) does not
stand on the KV side of the span at all. At boot on BlackWorld, the expert zone sets
aside the **voice block**, one contiguous ~6.6 GiB stretch inside the part of the
zone no retraction ever reaches: directly to the left of the pinned rows, at the
span's right edge (§3.0).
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
  (`region_pool_impl.rs:446`). The tier stands flush on it. The weight side reaches
  only ground above it: `set_weight_floor` refuses to cut a live region, and growth
  refuses as `Refusal::Fragmented` when the free ground is all holes
  (`region_pool_impl.rs:527-536`, `growth_policy.rs:390-391`).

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

### 3.0 Where it goes: the zone's fixed prefix

The zone is tuned on **position**, and its position is a slot's index from the
right edge. Three rules rest on it:
- **Allocation takes the lowest free index** (`WeightZone::alloc`, `weight_zone.rs:376-388`).
  The cache has no free list of its own, so every install takes the rightmost free
  slot: a miss, a promotion, the stager, the promotion ring
  (`cache/bookkeeping.rs:188-195`, `pipeline/ring.rs:240`, `stager.rs:1093,1236`).
- **The startup fill goes in fill order, and the pinned rows go first and whole**
  (`pinned::vram_startup_set`, called at `handle/construction.rs:225`). So slots `[0, P)` hold every
  pinned expert. A pinned expert has no pack or warm copy, and no eviction or
  retraction may drop it (`bookkeeping.rs:161-181`).
- **The temperature gradient.** New slots appear at the highest indices, "used last
  and lost first" (`grow_to`). A retraction takes a suffix and relocates its hottest
  occupants into the surviving free slots **rightmost first** (`retract_within`
  and `trade`, `weight_zone.rs:458-579`). An expert evicted at the floor end that is still hot
  comes back further right. So hot, stable experts collect at low indices and churn
  collects at the floor end, which keeps each retraction cheap
  (`archived/elastic_vram_partition.md`, "Why the gradient emerges").

**The zone already has a part that never moves.** A retraction takes a suffix and
stops at a floor, so the prefix below the floor is physically fixed for the process:
- **Serving,** the floor is `minimum_resident_slots` = the pinned rows plus one
  working layer plus one, `(PINNED_LAYERS + 1) · E + 1` (`cache/policy.rs:147-149`,
  `construction.rs:96`);
- **Paused,** for a guest drain, it is the pinned rows alone, `P = PINNED_LAYERS · E`
  (`ZoneFloor::Paused`, `bookkeeping.rs:249-252`).

**The block goes into that fixed part, directly above the pinned rows:** slots
`[P, P + N)`. Its geometry is then exactly what every rule above already assumes:

| Slots | What | Moves? |
|---|---|---|
| `[0, P)` | the pinned rows, filled first and whole, as today | never |
| `[P, P + N)` | **the voice block** | never |
| `[P + N, P + N + E + 1)` | the working layer the serving floor keeps | only in a drain |
| `[P + N + E + 1, capacity)` | the elastic margin the KV boundary trades | as today |

- **The floors grow by `N` and nothing else changes.** The serving floor is
  `minimum_resident_slots + N`, and the paused floor is `P + N`. Both are the
  counts each floor already is, with the block counted in them. `retract_to`,
  `retract_within`, `grow_to`, `alloc`, the startup fill and the temperature
  gradient are untouched. Each still sees one array, indexed from the right, with a
  fixed prefix and a moving suffix.
- **Why above the pinned rows, not above the working layer.** The guest drain's
  paused floor gives up the working layer and keeps only the pinned rows. With the
  block above the working layer, a paused retraction would have to stop above the
  block, and the drain would lose the working layer's ~1.3 GiB of concession on
  Flash-Next (512 experts a layer at ~2.5 MiB). Directly above the pinned rows, the
  drain concedes exactly what it concedes today.
- **The pinned rows stay where they are.** The startup fill still puts them at
  `[0, P)`: they are first in fill order (`vram_startup_set`), and alloc takes the
  lowest free index. The block then takes the first rounds of the spread deal, which
  are ordinary evictable experts with pack or warm copies.
- **The block is good ground while it is the cache's.** It sits in the stable end, so
  the experts the gradient settles there are the long-lived ones, as anywhere in the
  fixed prefix. Returned after a call, its slots are the lowest free indices, so the
  next misses refill it first. The hot experts the lend moved out stay where it put
  them, further left, until a retraction dooms them and relocates them rightmost
  first, back into the prefix. The gradient comes back as it always forms, by
  retractions, not at the moment the block is returned.

**The geometry is physical throughout.** `slot_base`, the frontier the KV side is
told (`frontier`, `frontier_for_capacity`) and a retraction's doomed suffix are
unchanged. So is the owner check's address decode (`moe_bucketize_live.cuh:70-72`).

### 3.1 Where and how big

- **Where:** expert slots `[P, P + N)`, the bytes
  `[span_end − (P + N)·slot_bytes, span_end − P·slot_bytes)`. One contiguous stretch,
  so the parasite's placements are one run and none crosses a boundary (`ground.rs`
  `Bump`).
- **How big:** `N = ⌈voice ground ÷ slot_bytes⌉` (`guest_block_slots`), with the
  voice ground the §6.3 budget of `npcd_discord_voice.md`: the voice pack's weights
  plus the call slots and activations, ~6.6 GiB (`VOICE_GROUND_BYTES`).
- **Set at boot:** when the expert zone is built on a member that hosts the voice
  parasite (BlackWorld only), before the first forward. It is part of the zone from
  then on. The member says so with npcd's `voice: true`. npcd asks the engine for the
  block as one of its `CoreRequests` (`guest_block_bytes`, merged as the largest any
  tenant asks), `ModelBuilder::load_model` states it for the device
  (`set_guest_block_bytes`), and `ExpertCache::new` sets it aside
  (`WeightZone::with_block`) before the startup fill. A cache that would hold every
  expert only with the block is built as a paged one: it keeps the warm tier and the
  promotion path, since a lend drops experts that must come back from somewhere.

### 3.2 Unmounted: the block is the cache's

The block's slots are ordinary slots on the zone's free list. Nothing about the
expert cache differs from a card with no voice parasite, except that its floors are
`N` slots higher.

### 3.3 Mounting: the zone lends the block

`WeightZone::lend()` answers a plan of the same shape a retraction answers
(`RetractPlan`, `weight_zone.rs:141-161`), with the block's occupied slots as the
doomed set instead of a suffix, traded by the same loop and the same keep key
(`retract_zone`'s key: pinned first, then the score scaled by the reload tier,
`bookkeeping.rs:257-273`):
- **relocate:** the block's hottest experts move to free slots outside it, then onto
  the slots of colder displaceable experts outside it, hottest first;
- **displace:** those colder experts are dropped first;
- **evict:** the rest of the block's experts are dropped. No pinned expert is ever
  in the block (§3.0), so every one of them has a pack or warm copy, and a drop costs
  a later reload and nothing else.

So the cache keeps its hottest experts and loses its coldest, wherever they stood.
That is the same set a retraction of `N` slots would leave. The price of the block
being stable ground is copies: up to `N` slots at ~2.5 MiB, ~6.6 GiB at the card's
bandwidth, ~10 ms on the copy stream, run between forwards as a retraction's are.

**The lent block is a gap in the index space.** `lend` marks its slots occupied with
no tenant and not live. So:
- `alloc` never hands one out, since they are off the free list;
- a retraction's destination search (`!occupied`) and displacement search (occupied
  and `displaceable`, which needs a key) both pass over them;
- a retraction's free-list rebuild (`rebuild_free`, `weight_zone.rs:583-588`) leaves them off.

Every algorithm then runs over the zone with the gap in it, unchanged.

The cache carries the plan out with the executor a retraction uses
(`PipelineState::perform_plan`, `boundary.rs`; the lend itself in `lend_block.rs`):
1. **Where it runs:** on the pipeline thread, between forwards, under the pass lock,
   behind a device-wide quiesce with the promotion ring drained. That is the gate
   every boundary move passes (`renegotiate_if_quiet`). No invocation is in flight,
   and none can begin until the move is done, so none can hold one of the block's
   addresses. That is invariant 7's rule for a captured address. A lend asked while a
   wave is live, an invocation is unserved or a capture is recording is refused and
   asked again (`ManagedBatchedModel::lend_guest_block` answers `false`), as a guest
   drain's restore is. A lend is also refused while the pinned rows stand stashed for
   a drain.
2. **The copies** run on the copy stream and land before any entry names their
   destinations.
3. **The live table** is retargeted, or cleared, for every entry that named a slot in
   the block, before the lend answers. The engine reads nothing in the block from then
   on.
4. **The region pool is told** how much of the weight side is lent
   (`set_weight_lent`), for the readings in §5.1.

Then the parasite's weights are copied in through the staging pair, ~1.7 s for
~5.3 GiB (`parasite_model.md` §6), and declared read-only.

### 3.4 Unmounting: the block goes back

The parasite drops its views, `readonly_regions` releases the block, and
`WeightZone::return_lent()` marks `[P, P + N)` free and puts them back on the free
list. They are among the lowest free indices, so the next misses take them first.

A return needs no quiet and is never refused. The parasite has synchronized its
stream before it asks, nothing of the engine's reads a lent slot, and putting slots
on the free list moves no byte.

### 3.5 Its addresses never change

The block is at the same addresses for the life of the process, so:
- the step graphs are captured once, at the first mount, and kept across unmounts.
  An exec holds addresses, not memory, and the next mount puts the same buffers back
  at the same addresses;
- no move, no rebase and no re-capture is ever needed while a call runs.

This holds only if **every** address a step graph captures is in the block: the
weights, the call slots, the activations, and the GEMM workspace too. A buffer taken
from anywhere else (the wave arena, a library's own workspace) would be re-tenanted
while the parasite is unmounted, and the kept graph would write over its new owner.
The parasite's placer (`ground.rs` `Bump`) is therefore the only allocator its
forward uses, and the fixed-address test (§6) checks every captured pointer against
`[P, P + N)`.

### 3.6 What the boundary may not do

- **A retraction may not reach the block.** Retractions take a physical suffix and
  clamp at their floor, and both floors count the block (§3.0), lent or not. A block
  that a retraction could reach while unlent might be gone when a call needs it.
  The zone holds this itself as well: `retract_within` never cuts below the block's
  end, whatever floor its caller states.
- **The pinned stash** takes the zone's fixed prefix whole, pinned rows and block,
  when a drain has left the zone standing on it. It refuses while the block is lent:
  lent ground is the parasite's.
- **`SlotIntegrity`** (`expert_lre/slot_integrity.rs`) fingerprints a fully resident
  grid, whose experts never move. A cache with a block is never built fully resident
  (§3.1), so it has no such grid. `readonly_regions` covers the parasite's weights
  instead. Its call state and activations are the rest of the block, and they are
  the parasite's to write.

### 3.7 What the KV side gives up

`N` slots of reach, always. The serving floor is `N` higher, so the KV side can take
the zone down to `minimum_resident_slots + N` and no further, call or no call. On a
72 GB card that is 6.6 GiB of a reach that is otherwise tens of gigabytes, and a
KV side short of it is refused at the floor, as it is today.

## 4. What it costs Zen

- **Unmounted:** nothing. The block is expert slots.
- **Mounted:** exactly the block, ~6.6 GiB of expert residency. It is never more:
  no hole is lost, and no frontier is pinned.
- **The mount:** the lend plan's copies (hot experts moving out of the block),
  bounded by the block's size, plus the weight copy from staging. Neither stops
  Zen's forwards.

## 5. Accounting

### 5.1 The zone reports what it holds

The zone's `capacity` stays physical while the block is lent: it is the index space,
and `frontier_for_capacity` publishes the KV boundary from it
(`weight_zone.rs:357-359`), so taking the block out of it would move the boundary by
`N` slots. The zone instead counts the lent slots, `lent`, beside `capacity` in
`WeightZoneStats`. `live` and `free` already exclude them, since lent slots are
neither. Every figure that reads capacity as *expert residency* reads
`capacity − lent`. The cache's gauges: `resident_vram_bytes` counts `live` slots,
`zone_lent_bytes` sits beside `zone_bytes`, and the hit references replay at
`zone_bytes − zone_lent_bytes`. The region pool's readings, which the pipeline
thread tells on every lend and return (`set_weight_lent`): `RegionGround` and
`RegionStats` carry `weight_lent_bytes`, and the weight-zone figure admission reads
its residency from (`interleave::effective_weight_zone_bytes`, and through it the
resident fraction the planner's hit exponent is learned against) nets the lent bytes
out with the reserve. Counting a lent block as expert ground would overstate
residency by ~6.6 GiB for the whole of a call.

### 5.2 The planner learns Zen's card, not Zen's card with a call on it

The wave planner learns its copy rate, layer time and decode fit from each forward's
wall time (`rate/learn.rs` `observe_prefill`, `rate/decode.rs` `observe_decode`).
An awake call takes a few milliseconds of every 80 ms on a higher-priority stream,
and shares DRAM bandwidth with a decode that is memory-bound. So Zen's forwards
measure slower during a call, the learned rates drift toward that, and after the call
they relearn at the dampened rate.

The parasite therefore publishes its **duty**, an awake step's time (p50) over the
80 ms frame (`guest::duty::publish_duty`). The scheduler hands it to the planner
before every forward it learns from and every admission pass
(`WaveRate::set_duty`, `Scheduler::wave_rate_now`):
- **Learning** divides a forward's measured time by `1 + duty` before folding it in
  (`observe_prefill_attending`, `observe_decode_at`, `observe_decode_beside`).
- **Projection** multiplies projected forward and step times by `1 + duty` while a
  call is awake. Every projection is built on two primitives,
  `forward_secs_attending` and `decode_step_secs`, and the multiply is in them.

With no call awake, duty is zero and both are the identity.

## 6. Tests

- **Layout:** the startup fill puts the pinned rows at `[0, P)` and the block's
  first tenants at `[P, P + N)`, exactly as a zone without a block fills those
  indices.
- **Floors:** a serving retraction stops at `minimum_resident_slots + N`, a paused
  one at `P + N`, lent or not, so no retraction reaches the block.
- **Lend:** a zone with the block full of experts of known heat answers a plan that
  moves the hottest into free slots outside it, then onto the coldest displaceable
  ones outside it, evicts the rest, and leaves `[P, P + N)` off the free list, not
  live and with no tenant. Asserted against raw slot indices. No pinned expert
  appears in the plan.
- **The gap:** while lent, `alloc` never returns a block slot, and a retraction
  neither relocates into one nor displaces one.
- **Return:** `[P, P + N)` is back on the free list, and the next allocations take
  it first.
- **Never read while lent** (on the card, `tests_guest_block.rs`, `#[ignore]`d, run
  with the card alone): Flash-Next loaded with a block, a greedy continuation taken,
  the block lent and every byte of it set to `0xFF`, and the same continuation again,
  token for token. Returned, the same once more, and a second lend lands at the same
  addresses.
- **Accounting:** `WeightZoneStats` and the effective weight zone fall by exactly
  the block while it is lent. The planner, fed forwards slowed by `1 + duty`, learns
  the layer time it learns with no call; with duty zero its projections are
  unchanged.
- **Fixed addresses:** two mounts in one process place every tensor at the same
  address, the second mount captures no graph, and every pointer the first captured
  lies in `[P, P + N)`. This one is the parasite's, with build step 3's port.
- **Capacity stays physical:** lending leaves `capacity` and `frontier_for_capacity`
  unchanged and raises `lent` by `N`. Returning lowers `lent` to zero.
- **Every slot is live, free or lent** through any mix of allocation, release,
  growth, retraction, lending and return, and the gap is never handed out.
- **The ask:** npcd's `voice` asks for `VOICE_GROUND_BYTES` and nothing else does;
  the merge takes the largest asked.

## 7. Corrections this makes to the voice design

1. **The ground comes from the voice block,** not from KV regions through the
   shedding ladder. A mount therefore cannot be refused for room, and
   `npcd_discord_voice.md`'s "if the ordinary rungs cannot place it" case goes.
2. **The per-call state is larger than first written.** The front end is Moshi's
   7B, 32 layers at d = 4096. PersonaPlex's context, measured at the port, is 2,048
   frames, holding 2 × 4096 × 32 values a frame in K and V: ~1.0 GiB a call in
   BF16, ~0.53 GiB in this tree's `Q8_0` KV format, which the call slots use. The
   ground is ~6.6 GiB. The transcriber's own state is checked at its port.
3. **The duty correction** (§5.2) is needed whichever home the ground has.

## 8. To measure in build step 3

- The lend plan's copy time and how many experts it drops, on BlackWorld at
  ordinary load.
- Zen's decode rate with the block returned, lent but no call awake, and during an
  awake call.
- The learned layer time after an hour's call, against its value before.

## 9. Where it is in the code

| Where | What |
|---|---|
| `candle-nn/src/kv_cache/chunked/weight_zone/block.rs` | `with_block`, `lend`, `return_lent`, `lent`: the block and the gap |
| `candle-nn/src/kv_cache/chunked/weight_zone.rs` | the trade loop a retraction and a lend share (`trade`); retractions held off the block |
| `candle-nn/src/kv_cache/chunked/region_pool/weight_side.rs` | `set_weight_lent`, read back as `weight_lent_bytes` |
| `candle-transformers/src/models/expert_lre/guest_block.rs` | the block a device's daemon states (`set_guest_block_bytes`) |
| `candle-transformers/src/models/expert_lre/handle/construction.rs` | the block set aside before the fill; floors and the all-resident test without it |
| `candle-transformers/src/models/expert_lre/cache/lend.rs` | the lend planned by the retraction's keep key; the paused floor |
| `candle-transformers/src/models/expert_lre/lend_block.rs` | the lend and the return on the pipeline thread |
| `candle-transformers/src/models/expert_lre/handle/guest_block.rs` | `guest_block`, `lend_guest_block`, `return_guest_block`, reached through `ManagedBatchedModel` |
| `candle-conversation/src/engine_slot/core_requests.rs`, `models/builder/` | `guest_block_bytes`, asked, merged and stated before the load |
| `candle-conversation/src/guest/duty.rs`, `scheduler/admit/rate/duty.rs` | the duty, published and learned out |
| `npcd/src/engine/runtime/load.rs` | `voice` and `VOICE_GROUND_BYTES` |
