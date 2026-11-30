# The voice parasite's ground and compaction

**Status:** study, 2026-11-30. Answers to `docs/npcd_discord_voice.md` §6.2 and
`docs/parasite_model.md` §9.5, and corrects both (§8).

## 0. The question

The voice parasite (Mimi, the PersonaPlex front end, the Kyutai transcriber) holds
its ground for as long as a person is in a call's channel: hours, while Zen
forwards beside it. Every guest so far has stood for one drain, with nothing
forwarding (`guest/drain.rs`), so no guest ground has ever met a compaction pass.
What does a long-standing guest ground do to the span, the frontier, the weight
side and the wave planner, and what must the parasite do about it?

## 1. The span, as the code has it

- **One reservation per card, left to right:** the fixed block (held bootstrap,
  persistence staging), the dense weights, the KV regions, the wave transient tier
  (only while a forward runs), and the expert slots, filled from the right
  (`region_pool/mod.rs`). `weight_floor` is the moving boundary between the KV
  side and the expert zone.
- **The frontier is `live_watermark`:** one past the highest live region
  (`region_pool_impl.rs:433`). `live_end` is its address. The tier is placed flush
  on `live_end` with no gap above it (`span_region.rs:92-112`).
- **The weight side reaches only ground above the frontier.** `set_weight_floor`
  refuses a floor that cuts a live region (`region_pool_impl.rs:514-523`). The
  growth negotiation grants at most `free_above_live` = `total − live_watermark`.
  When the free ground is all in holes below a live region, it refuses as
  `Refusal::Fragmented` (`growth_policy.rs:380-381`).
- **Every region tenant counts in `live`.** The tenants are KV band and record
  arenas, the slot tenants (recurrent state, QSA index pages, creep residuals,
  gallery pages, through `tenant_arena.rs`), held ground (`held_ground.rs`), and
  guest ground. Guest ground is `SpanRegion`s taken through `SpanClaims`
  (`guest/ground.rs`). Span regions are counted in `span_live`
  (`span_region.rs:36-43`).
- **Claims recycle the free list lowest-first.** The frontier rises only when a
  claim finds no hole low enough (`claim_region.rs:78-184`).

## 2. Where a voice mount lands

`GuestGround::claim` asks for **runs of up to 64 regions (1 GiB), halving on
refusal** (`ground.rs:246-290`). A run comes from `lowest_run`. That function counts
fresh ground at or past `next` as free (`claim_region.rs:193-211`), and when no
run fits it buys from the weight side (`claim_region_run`, `claim_region.rs:185-197`).

The holes a busy span holds are scattered single regions and short runs, left by
KV churn. So a 64-region ask finds no run among them. It lands on fresh ground at
the top of the KV side, or on ground bought from the floor, which is the same
place. **A ~6 GiB mount therefore lands as the new frontier,** about 384 regions
above the KV that was there.

Halving reaches small runs only after the large asks have already taken the top.
Placement itself does not need the large runs. The largest tensor the voice
parasite places is a few regions:
- the front end's text head, ~32k × 4096 at 4-bit, ~74 MB, 5 regions;
- one FFN projection, 4096 × 11264 at 4-bit, ~26 MB, 2 regions.

Both sizes are estimates and are checked at the port.

## 3. What a standing ground does

### 3.1 It pins the frontier at its top

Compaction's frontier plan is `frontier_relocations` (`span_layout.rs:90-112`). Its
top cursor walks down over the tenant's own live regions and **stops at the first
live region it does not hold.**
- **KV above the voice ground** still packs down into holes anywhere below, since
  the holes are paired by index whatever lies between. So the frontier falls to the
  voice ground's top, and no further.
- **Everything below the voice ground** can pack among itself, but its holes stay
  below a live region. KV claims can use them. The weight side and the tier cannot.

So the ground a standing voice mount costs Zen's expert zone is **its own size plus
every hole below its top.** The holes are what KV churn frees under it over the
call: a decode cohort ending, a prefill's arenas swept, a relief eviction.

### 3.2 How large that is, from what this span has measured

| Where | Holes below a pinned frontier | Ground |
|---|---:|---:|
| WhiteWorld, held ground at region 629 (`held_ground_elimination.md` §4) | 165–194 | 2.6–3.0 GiB |
| WhiteWorld, cohorts refused a tier (2026-10-19, `pack_pools.rs:131-141`) | 346 | 5.4 GiB |
| BlackWorld, span tenants' pass under held ground (2026-11-17, `compaction_stall.rs:132-136`) | 702 | 11 GiB |
| BlackWorld, frontier frozen by an empty reserve arena (2026-11-08) | 1,333–2,300 | 21–36 GiB |

Each of these was a different tenant pinning the frontier, and each was fixed by
making that tenant move: idle held arenas move down (`SpanHeldGround::lower`), live
ones are vacated (`SpanHeldGround::vacate`), slot tenants relocate
(`tenant_arena::plan_slot_moves`), and the reserve arena is released by pointer,
not index. A voice mount that cannot move would be the next row of this table. On
BlackWorld it would cost Zen several times its 6 GiB.

### 3.3 The scheduler cannot see it

- **`frontier_holder` answers "unaccounted".** It names the KV pools, held ground,
  or a `SlotTenant` by label (`pack_pools.rs:212-232`). Guest ground is none of
  these.
- **The gate runs a pass that cannot help.** With a non-KV region on top over at
  least eight holes, `PoolShape::frontier_pass` picks `FrontierPass::SpanTenants`
  (`compaction_stall.rs:72-80`). The span tenants' pass moves recurrent state,
  creeps and gallery pages (`pack_pools.rs:397-537`). None of those is on top, and
  `regions_to_relocate` for each stops at the voice ground.
- **The stall gate then holds that pass.** The frontier did not move, so
  `CompactionStall` holds the pass until a hole opens or the frontier falls
  (`compaction_stall.rs:137-156`). Churn below opens holes, so the futile pass
  reruns at the gate's pace and each run stalls again.
- **The weight side's negotiation refuses as `Fragmented`** for as long as the
  call lasts.

### 3.4 What the wave planner sees

The arithmetic stays truthful. Residency is `effective_weight_zone_bytes`:
achievable weight ground measured **to the frontier**, not to the live count
(`interleave.rs:83-101`). Claims that land in holes get `hole_credit` and dislodge
nothing (`admit/cost.rs:47-52`). So admission prices exactly the residency Zen has.

What goes wrong is the residency itself, and one thing the planner learns.
1. **The residency is low for the call's life,** by §3.1's whole sum. Every rate
   the planner projects is at that hit rate. Prefill width is cut where the tier
   stands near the floors. Decodes stream more experts per layer
   (`rate/decode.rs`). Nothing in the planner is wrong; the card it is pricing has
   lost ground it should have.
2. **The planner learns the parasite's time as Zen's.** `WaveRate` learns the copy
   rate, the layer time and the decode fit from Zen's own forwards' wall times
   (`rate/learn.rs`, `rate/decode_fit.rs`), dampened by `RATE_ALPHA`. An awake call
   takes a few milliseconds of every 80 ms on a higher-priority stream, and shares
   DRAM bandwidth with a decode that is memory-bound. So Zen's forwards measure
   slower during a call, the learned layer time and copy rate drift toward the
   slower card, and after the call they relearn back at the dampened rate. That is
   an error in the planner's accounting, and the only one this study found.

## 4. The fix, in three parts

### 4.1 Mount low

The voice mount claims **runs no wider than the tensors need, lowest first, from
holes before fresh ground:**
- The run width is the widest placement in the pack's tensor table, rounded up to
  regions. It is read at `open`, so the claim asks for what placement needs, not
  1 GiB.
- Runs are taken with `SpanClaims::claim_run_below(k, frontier)` while holes below
  the frontier hold a run of `k`. The rest is taken with `claim_run`, and is bought
  only when the holes are spent.
- `Bump` keeps placing per run (`ground.rs:194-222`), so a scattered ground serves
  every tensor that fits its widest run.

That removes most of the pin at its source: a mount into holes adds almost nothing
above the frontier. It does not remove it all. A ground placed low becomes the pin
as the KV above it shrinks away. So the ground must also move.

### 4.2 Move with compaction

**A new tenant kind: relocatable ground.** The ground registers in the region pool
as a movable span tenant with a label (`"voice parasite"`):
- its held regions, grouped into the runs its placements stand on;
- a move channel to its owner.

It joins the three places that see tenants:
- `frontier_holder` names it, so the log says who holds the frontier;
- `PoolShape` counts its holes, so the gate chooses its pass;
- the span tenants' pass runs it, beside recurrent state, creeps and the gallery.

**The plan, on the driver's thread, between Zen's forwards, in the arena window:**
1. Ask `regions_to_relocate` for the ground's held regions that hold the frontier.
2. Take them **by run**. A placement may span a run's regions, so a run moves whole
   onto a destination run of the same width, never region by region.
3. Claim each destination with `claim_run_below(k, src_start)`. A run with no
   destination stays where it is, so a pass may move only part of the ground.
4. Hand the plan to the parasite: `{src, dst, len}` per run.

**The apply, on the parasite's thread, at a step boundary:**
1. **One launch.** A device memmove over the plan as a descriptor table
   (`AGENTS.md` invariant 2b), on the parasite's stream, ordered after the last
   step that used the source. Destinations are freshly claimed, so no source and
   destination overlap. Per-call state moves the same way, because the stream
   orders it after the step that last wrote it.
2. **Rebase the placements.** Each placement in a moved run is rebased by
   `dst − src`. Every view over it is rebuilt from the new placement, as a mount
   builds them.
3. **The step graph over the new addresses.** Re-captured on the parasite's thread
   while the previous step runs, then updated into the instantiated exec
   (`cudaGraphExecUpdate`, the same topology, new kernel parameters). The step uses
   the tree's own tile GEMMs and no cuBLAS: a cuBLAS handle captured across threads
   invalidates the capture (`docs/decode_graphs.md`).
4. **Launch the step,** then record an event.

**The release, on the driver's thread:**
- The source runs go back when that event has fired, at the next housekeeping
  between forwards.
- `readonly_regions` declares the destination once the copy lands, and releases
  the source (`release_below`) before the region returns. A stale declaration would
  blame the next tenant to claim it.

This is invariant 7's rule for a captured address: no ground is reused while a
launch that captured it can still run.

**Bounded per step.** One step applies at most `VOICE_MOVE_BYTES` = 256 MiB. At
BlackWorld's ~1.3 TB/s, read plus write, that is about 0.4 ms. A larger plan spreads
over steps. A dormant mount in its cooldown has no step to wait for and applies at
once, still bounded, since nothing is due.

**Why the parasite applies its own move.** The span tenants' passes move their
blocks on the driver's stream between forwards, because their readers are Zen's
forwards. The voice ground's reader is the parasite's step, which runs on its own
clock and stream during Zen's forwards. So the plan is the driver's, because the
claim needs the arena window, and the copy is the parasite's, because only its
stream orders the copy against the step.

### 4.3 Keep the planner's lessons clean

The parasite publishes its **duty**: an awake step's time, p50, over the 80 ms
frame, as a device-wide figure beside the call state. The wave planner reads it at
learning and at projection:
- **Learning** divides a forward's measured time by `1 + duty` before folding it
  into the layer time, copy rate or decode fit. The planner then learns Zen's card,
  not Zen's card with a call on it.
- **Projection** multiplies the projected forward and step times by `1 + duty`
  while a call is awake, so a wave is judged on what it will take tonight.

When no call is awake, duty is zero and both are the identity. Build step 3
measures the duty and checks that Zen's learned layer time after an hour's call
matches its value before.

## 5. What it costs

- **A move:** one launch of at most 256 MiB, a graph update, and the claims. At
  most one per step.
- **How often:** as often as KV churn frees holes below the ground and the gate
  finds eight or more. The gate's pace bounds it at one pass per 150 ms
  (`pack_pools.rs:253`), and the per-step bound caps the copy.
- **What it saves:** §3.2's holes, returned to the expert zone for the life of the
  call.

## 6. What stays the same

- The tier moves with `live_end` already: it is placed per forward, flush on the
  frontier as it stands. A lower frontier is a lower tier with nothing else to do.
- The KV pass and the span tenants' pass keep their own copies and their own
  holders. The voice move is one more tenant beside them, not a change to them.
- Held ground keeps its rule: its holders re-take rather than being moved
  (`held_ground_elimination.md` §4). The voice ground is moved by its owner,
  because its owner is a single thread that knows every address it holds.

## 7. Tests

- **Placement:** a span with scattered holes and a voice pack's tensor table claims
  runs no wider than the widest tensor, all below the frontier while the holes
  hold them. The frontier does not rise.
- **The pin, without the move:** a voice ground on top over holes leaves the
  frontier at its top after a KV pass. `frontier_holder` names `"voice parasite"`.
- **The move:**
  - a pass relocates the ground's frontier runs into the lowest holes, run widths
    preserved, and `live_watermark` falls by the runs moved;
  - the moved bytes, weights and per-call state alike, compare equal to the
    source;
  - a placement spanning two regions reads correctly after its run moved;
  - the source regions are freed only after the event of the first step on the
    destination;
  - `readonly_regions` names only the destination runs;
  - a plan larger than `VOICE_MOVE_BYTES` applies over several steps, with every
    step's time under its budget.
- **The planner:** with a fixed duty, a learned layer time from forwards slowed by
  `1 + duty` equals the one learned with no call. With duty zero, projections are
  unchanged.

## 8. Corrections this study makes to the voice design

1. **The per-call state is larger than §6.3 had it.** The front end is Moshi's
   7B: 32 layers at d = 4096. A context of 3,000 frames, about four minutes, holds
   2 × 4096 × 32 values a frame in K and V. In BF16 that is ~1.5 GiB a call, so
   two slots are ~3 GiB, not 0.5. Stored in this tree's `Q8_0` KV format it is
   ~0.8 GiB a call. The ground is then ~7.6 GiB with Q8 state, or ~9 GiB with BF16.
   The context length and the transcriber's own state are checked at the port.
2. **A standing ground's cost is its size plus the holes below its top** (§3.1),
   not its size. §4 is what keeps it to its size.
3. **The wave planner learns an awake call's step time as Zen's** (§3.4), and needs
   the duty correction of §4.3.

## 9. To measure before the build

- **BlackWorld's holes over a working day:** sample `live_watermark − live` from
  the memory report every minute. This is §3.1's cost of a pinned frontier on the
  card the parasite runs on, and it sizes how much the move earns.
- **The move's copy rate** on BlackWorld, region-sized runs, one launch.
- **A step graph's re-capture and update time,** which must fit inside the 80 ms
  frame beside the step.
