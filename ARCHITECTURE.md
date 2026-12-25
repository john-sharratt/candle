# Candle architecture

This document describes the system architecture of the `candle` repository: an
**unbounded-context LLM inference engine** built as a heavily modified fork of
[Hugging Face Candle](https://github.com/huggingface/candle). It is not a
description of upstream Candle. Upstream Candle is a tensor library; this fork
is a persistent inference server that owns request scheduling, a paged and
quantized KV cache spanning three storage tiers, a live provenance-retrieval
index, an MoE expert-streaming pipeline, and an on-disk conversation substrate
— all built on top of Candle's tensor/op layer. Read this document to
understand how those pieces fit together and where to find each one in code.

The canonical technical report is [`docs/unbounded_agents.md`](docs/unbounded_agents.md)
("One Card, One Stack", v3 in draft; the published v2 is
[`docs/unbounded_agents_v2.md`](docs/unbounded_agents_v2.md) and v1
[`docs/unbounded_agents_v1.md`](docs/unbounded_agents_v1.md)); the root
[`README.md`](README.md) is a condensed summary, and every measured figure is
in [`docs/performance.md`](docs/performance.md). This document is the map between that theory and the actual crates,
modules, and files. The design documents behind each section are indexed in
[`docs/README.md`](docs/README.md), and the rules for working in candle are in
[`AGENTS.md`](AGENTS.md).

---

## 1. The thesis: unbounded context is a memory-hierarchy problem

Persistent agentic systems (a coding assistant with institutional memory, an
NPC with a lifetime of narrative history) need context that grows without
bound across sessions. Standard full attention cannot do this: every token
participates in every subsequent generation step with equal structural
weight, so under any finite-precision arithmetic, accumulated numerical
error grows as **O(N)** with context depth N. More VRAM defers the wall; it
does not remove it.

This system's answer is architectural, not a bigger compression ratio:
**decouple the number of tokens attending any generation step from the total
number of tokens in context.** A fixed-size working set is assembled per
step by **provenance-selected attention** — a retrieval mechanism, not a
sequential window — over a **three-tier paged KV cache** (GPU hot → RAM warm
→ NVMe cold). Because the working set size is bounded by a hardware constant
independent of N, `docs/unbounded_agents.md` §11.2 proves the expected
numerical error per generation step is **O(1)**, not O(N):

```
E[Σ ε(t)] ≤ ε_hot + W_warm_max · ε_ret = O(1),   ε_ret = max(ε_warm, ε_cold)
```

Hot-tier tokens are prefill-refreshed (zero decode drift, quantization error
bounded by the selection kernel's threshold); the warm and cold tiers share
the fixed selection budget, so together they contribute at most
`W_warm_max` tokens' error per step regardless of how large either grows.
A retrieved cold token still contributes its full error at any depth, so
cold-tier compression sets the size of the constant, not whether the bound
holds: the highest-compression formats (C7–C10, §4) on cold/V-cache blocks
are a capacity trade-off held in check by each block's seal-time threshold.
Nor is this "just" a compression scheme: full attention over a maximally
compressed history still accumulates O(N) error, since removing the error
term requires removing tokens from the working set, not shrinking them.

Four subsystems implement this thesis:

1. **Provenance-selected attention** (§5) — Q vectors captured live during
   decode; an INT8 tensor-core scan on the GPU ranks the resident gallery
   (§5.3), always off the forward's critical path.
2. **Three-tier paged KV cache** (§4) — GPU hot / CPU RAM warm / NVMe cold,
   32-token block granularity, async migration.
3. **Adaptive per-block KV quantization** (§4) — 11 compression levels
   (`compression_level` 0–10, "C0–C10"), K/V format chosen independently per
   block from normalised reconstruction-error thresholds.
4. **Markov expert prediction + wave-batched MoE** (§6) — prior-layer routing
   predicts current-layer expert loads; many sessions step through layers
   together so PCIe expert loads amortise across the whole batch.

---

## 2. The crate stack

```
web                      the gateway: host → site → upstream routing,
                         sign-in, the cluster's front door
       ↓  one authenticated WebSocket per app (cluster)
motherd                  zend + npcd in one process (host): one HTTP
                         server, one engine per model the tenants name;
                         supervised by keep
       ↓
zend / npcd              the tenants. zend: OpenAI-compatible API, repo
                         ingest (repo_map / code_read), tools, web UI.
                         npcd: the minds of game characters
       ↓
candle-conversation      conversation substrate, projection builder,
(~50 KLOC)               scheduler/wave engine, provenance retrieval,
                         persistence — this is where the "engine" lives
       ↓
candle-transformers      model impls, batched inference API,
                         MoE expert-streaming pipeline
       ↓
candle-nn                layers, VarBuilder, KV cache subsystem
                         (paging, arenas, adaptive quantization)
       ↓
candle-core              Tensor, Device, DType, op dispatch,
                         CPU/CUDA/Metal backends
       ↓
candle-kernels           720+ AOT-compiled CUDA kernels: paged-decode/,
                         paged-prefill/, paged-glue/, quantized/,
                         provenance/, simple/, sampling/
```

Each layer only calls down; `candle-kernels` never depends on anything above
it. `candle-conversation` owns
everything that makes this an *engine* rather than a model-forward library:
the scheduler thread, the provenance index, the persistence layer, and the
projection/substrate system that assembles context windows. `candle-examples`
and integration tests sit alongside `candle-conversation` as consumers.

**The daemon process.** `zend` and `npcd` are tenants of one host process:
`host::run([tenant, …])` (`host/src/run.rs`) owns the runtime, logging,
signals, one engine slot per model the tenants name (`slots.rs`), the one HTTP
server (`server.rs`), the endpoints every tenant shares (`endpoints/` —
`/v1/status`, `/v1/telemetry`, `/ws/logs`) and the web UIs, embedded in the
binary (`ui.rs`); each tenant keeps its own routes and its own substrate.
`motherd` (`motherd/src/main.rs`) is both tenants in one process, and is what
runs in production. Both name the same model — **Qwen4-35B-A3B StyleTune**,
`MODEL` in `zend/src/model.rs` and `npcd/src/model.rs` — so they share one
engine. On each machine **keep** (`keep/`, `keep/keep.yaml`) supervises `web`,
`motherd` and `mcp`: it runs each from a stable path, starts a new executable
as a trial, and puts the last known-good file back unless the trial prints
`INFO serving` within ten minutes. Design:
[`docs/shared_model_host.md`](docs/shared_model_host.md).

**The gateway and the cluster.** Clients reach a daemon through `web`, the
gateway ([`docs/web_gateway_design.md`](docs/web_gateway_design.md)). A daemon
started with `--cluster` dials each gateway over one authenticated WebSocket
per app (`/v1/cluster/:app`) and, once ready, is that app's upstream there: the
gateway dispatches each request as its route declares
(`web/src/cluster/route.rs`) and carries it to a member as a virtual connection
on that member's socket, where the host's own router serves it
(`host/src/cluster/serve.rs`). The `cluster` crate is the protocol — the
handshake over the group key, sessions, claims, Paxos among an app's members,
replication — with `web/src/cluster/` the gateway's end and `host/src/cluster/`
the member's. Every substrate record a member writes replicates to the other
members of its app (§8.3). A newer build joins as a candidate, is certified
against the older members, and is then fetched and installed by each member
through its own keep. `mcp` (`mcp/src/`) is the connector's server, an
aggregator over the MCP servers zend and npcd each run, and everything that
runs longer than a call is a job. Designs:
[`docs/replicated_substrate.md`](docs/replicated_substrate.md),
[`docs/claude_zend_gateway.md`](docs/claude_zend_gateway.md),
[`docs/jobs.md`](docs/jobs.md).

---

## 3. The request lifecycle

This is the single most useful section for understanding the system: what
happens, module by module, from an HTTP request to a sampled token landing on
disk.

```
Client → web gateway                         web/src/proxy.rs, web/src/cluster/
   dispatched as the route declares to a ready cluster member, over a
   stream on that member's socket (the configured upstream while no
   member is ready)
   ↓
motherd — the member's one HTTP server       host/src/cluster/serve.rs,
   (host), which mounts each tenant's routes   host/src/server.rs
   ↓
HTTP POST /v1/chat/completions              zend/src/api/chat.rs
   ↓
ZendSession resolves/creates a Sequence     zend/src/session/mod.rs
   against the Substrate + projection Schema
   ↓
Substrate append + projection Builder       substrate/mod.rs; projection/
   (turns/sections appended; content         builder/mod.rs, resolver/mod.rs,
   resolved via ContentResolver)             project/mod.rs
   ↓
SchedulerRequest over channel                scheduler/requests.rs
   (single background thread owns the forward)
   ↓
SCHEDULER LOOP — admission + wave forming    scheduler/run/scheduler_loop.rs
   drain_submissions → promote_new_prefills (VRAM-gated admission)
   form a wave: decode + prefill + glue row-groups for this quantum
   (continuous fair waves: decode sweeps every layer every wave; a
   large prefill/glue creeps through layers at a throttled rate, §6)
   ↓
FORWARD DISPATCH, per layer                  candle-transformers/src/models/
                                             batched_model/, batched_layer/,
                                             batched_inference/
   paged_decode / paged_prefill / paged_glue attention kernels each
   fill their disjoint rows of one [total_tokens, hidden] buffer
   → shared o_proj → shared MoE grouped-GEMM pass (§6) → residual
   ↓
PROVENANCE CAPTURE, every decode step        candle-conversation/src/provenance/
   live Q vectors from the R16 KV format → a 256-byte signature a
   token over three signed layers (sig_v2/), and the live window's
   Q as int8 probe rows
   ↓
RETRIEVAL / RESELECTION, per reprojection
   BDP scan of the probe vs. the resident gallery arena
     (provenance/gallery_arena/, candle-kernels/src/provenance/)
   → the knowledge base's three phases: phase locks, reverse
     attention, forward attention (provenance/three_phase/)
   → each competition's scores as robust-z bands on the probe at hand
     (candle-conversation/src/normalization/)
   → belief update (provenance/gather.rs, belief.rs)
   → feeds the projection Builder for the NEXT reprojection
   ↓
TIER PREFETCH, async, overlapped with compute
   selected warm/cold blocks promoted toward VRAM hot tier via the
   migration kernel (candle-nn/src/kv_cache/chunked/migrate.rs),
   driven by persistence/transfer.rs, elevate.rs
   ↓
SAMPLING                                     scheduler/sample.rs
   fused single-launch kernel (temperature/top-k/top-p/DRY/…),
   candle-kernels/src/sampling/
   ↓
TURN SEAL, on turn completion                scheduler/seal_turn.rs, perform_seal.rs
   prefill refresh over the completed turn — re-quantizes from clean,
   non-decode-drifted activations; per-block format re-selected
   (candle-nn/src/kv_cache/chunked/compress/)
   ↓
PERSISTENCE                                  candle-conversation/src/persistence/
   sealed chunks appended to the redo log (writer.rs, log_file.rs);
   hot→warm migration on the persistence thread (thread/mod.rs);
   substrate metadata (streams, manifest) kept consistent
   ↓
Streaming response back to zend → gateway → HTTP client (SSE)
```

Two structural points are easy to miss reading the code piecewise.
**Retrieval is decode-time, not query-time-once**: the provenance scan runs
continuously as the model generates (`docs/archived/attention_provenance.md` §5) —
each reprojection reads the live decode window's Q as int8 probe rows, scans
them against the resident gallery, and the next context window is assembled
while the current one is still decoding. **Selection and
forward execution are decoupled by a full wave**: the scheduler never blocks
a forward pass on the scan — the scan's result feeds the *next*
reprojection, which is what keeps the scan off the forward's critical path.

---

## 4. The KV cache subsystem (`candle-nn/src/kv_cache/`)

The most actively developed part of the codebase. Two cache families exist:
`Cache`/`KvCache` (`cache/`) is the contiguous baseline used by
non-batched/simple paths; `ChunkedKvBacking` (`chunked/`) is the paged,
quantized, multi-tenant cache that the batched inference engine actually
runs on.

### 4.1 Chunking, arenas, GIDs

Every KV block is 32 tokens. The constant is written in three places that
must agree: `CHUNK_SIZE` in `candle-nn` (`chunked/types/mod.rs`),
`candle_kernels::CHUNK_SIZE` (`candle-kernels/src/lib.rs`) and
`ARENA_CHUNK_SIZE` in `arena_table.cuh`. No build step compares them, so a
mismatch is wrong attention, not a compile error.

- **`Arena`** (`chunked/arena.rs`) — one-dimensional byte slab of fixed-stride
  slots per `SizeClass` (`ArenaKind::Band` for K/V payload, `ArenaKind::Record`
  for the `KvHead` records the paged kernels dereference), `TARGET_ARENA_BYTES
  = 16 MiB` per arena, carved from the device reservation on the GPU. An arena
  carries no format of its own: a band's format comes from its chunk's tag.
- **`ChunkGidPool` / `ChunkGid`** (`chunked/gid_pool/`) — a lock-free,
  refcounted slab allocator. `ChunkGid` is an RAII handle
  (`id = arena_idx * stride + chunk_idx`); a claim takes the lowest-placed arena
  with room, and within it is O(1) (pop a Treiber recycle stack, else bump a
  high-water mark); the last `Drop` recycles the slot lock-free. `ResolvedArenaInfo` (`arena_table.rs`) resolves a GID to an
  absolute device pointer (`base_ptr + chunk_idx * chunk_byte_stride`) — the
  pattern every other paged subsystem in this codebase (paged-KV kernels,
  the gallery arena of §5.2) reuses.
- **`HeadGids`** (`chunked/head_gids.rs`) — per-head/palette chunk-GID
  collection for one sequence.
- **`KvHead`** (`chunked/meta_pool.rs`) — the per-chunk device-resident record
  of per-head metadata (palette map, and a format, scale and resolved device
  pointer for each palette sub-band) the attention kernel reads once per tile;
  it lives in a device slab and travels with the chunk. There is no per-arena
  table.
- **`SealedSequence` / `SealedChunk`** (`chunked/types/sealed.rs`) — the immutable,
  byte-stable representation of a completed sequence's KV; the unit
  persistence and tier migration operate on.

### 4.2 Adaptive per-block quantization (C0–C10)

`CompressionPolicy` (`chunked/compression_policy.rs`, backed by
`chunked/sampled_selection/params/`) carries a `compression_level: u8`
(0–10) plus per-model K/V error-threshold factors. `production_adaptive_candidates(level)`
returns ordered K and V candidate format lists; `sampled_selection/sampler.rs` evaluates each
candidate at seal time against a normalised reconstruction-error threshold and keeps the
smallest format that passes. Levels 0–1 are the `"quality"` tier, 2–4 are
`"sweet"`, 5–10 are `"compress"` (`PRODUCTION_LEVEL_TIER`). Thresholds are
**asymmetric between K and V** — K is channel-sensitive, V is token-sensitive
— tracked as separate `PRODUCTION_K_QREL_*` / `PRODUCTION_V_QREL_*` tables,
and are **per-model** (one `*_KV_FACTORS` row per family: `LLAMA_KV_FACTORS`,
`QWEN3_8B_KV_FACTORS`, `QWEN3_MOE_KV_FACTORS`, `QWEN35_MOE_KV_FACTORS`,
`QWEN36_MOE_KV_FACTORS`, `QWEN38_KV_FACTORS`, `QWEN4EXP_KV_FACTORS`, and
`QWEN4_35B_KV_FACTORS` for the model the daemons run, in
`sampled_selection/params/dense_factors.rs` and `moe_factors.rs`) because thresholds must be
re-derived per model family. **Attention sink protection**: the selector detects sink tokens by Q·K
alignment, tightens the block's V threshold by its strongest sink, and caps
the head scale at its 95th percentile so sink outliers cannot stretch it
(`candle-kernels/src/quantize/select_kv_format.cuh`); Q8_KS, offered to K at
C0–C1, also gives a 32-element block's first 4 elements a scale of their own. Format is selected
**per chunk, per head, per palette sub-band** — four K and four V formats a
head, read once per attention tile and broadcast across the warp.

### 4.3 The three tiers and migration

```
   GPU VRAM (hot)  ──async──▶  CPU RAM (warm)  ──async──▶  NVMe (cold)
   full-speed attn             pageable CPU arenas           redo log
```

- **Hot** — live `ChunkedKvBacking` arenas in VRAM.
- **Warm** — pageable CPU arenas driven by `candle-conversation/src/persistence/`
  (not the pinned `warm_pool.rs` originally designed in
  `docs/archived/kv_tier_migration.md` — see the divergence note in `AGENTS.md`). An
  evicted `SealedSequence` becomes `ArenaLocation::Cpu` with its GIDs
  re-pointed via `HeadGids::map_unique`; the original GPU GIDs drop,
  reclaiming VRAM through the allocator's RAII.
- **Cold** — the append-only redo log, the segment files
  `substrate/seg-<id>.log` (§8.3).
  Cold storage persists **KV cache blocks, not raw tokens** —
  `docs/unbounded_agents.md` §7 explains why: replaying prefill over stored
  tokens would not reproduce the same KV values the model attended with
  under provenance selection, raising the error floor above what the
  theorem assumes.

Migration is one primitive doing both directions: `kv_pack` (evict, gather
scattered arena chunks into a contiguous staging buffer) and `kv_unpack`
(load, scatter staging back into freshly-allocated chunks), implemented as a
single kernel (`candle-kernels/src/simple/kv_migrate.cu`,
`kv_migrate_copy` — one thread block per copy record, 16-byte-vectorised
where alignment allows) and orchestrated host-side by
`candle-nn/src/kv_cache/chunked/migrate.rs` (`MigrationPlan`,
`MigrationRecord`). A persistence pass is one plan and one launch per
direction, however many sequences it moves, issued by the persistence thread
on the device's one stream, which the thread leases for the group's copy
(`CudaDevice::cuda_stream`, `persistence/thread/pass.rs`). There is no separate
copy stream: the copy runs in issue order with the wave's launches, not
overlapped with them. Archived original design:
[`docs/archived/kv_tier_migration.md`](docs/archived/kv_tier_migration.md).

---

## 5. Provenance retrieval (`candle-conversation/src/provenance/`)

Retrieval replaces "attend to everything" with "attend to what a live
cognitive-state fingerprint says is relevant." Full design:
[`docs/archived/attention_provenance.md`](docs/archived/attention_provenance.md).

### 5.1 Capture

Every token's Q vectors are captured from the R16 KV format at the model's
three signed layers and kept **unfolded** in a 256-byte `SigRecord`
(`sig_v2/record.rs`, [`docs/provenance_signature_v2.md`](docs/provenance_signature_v2.md)):
a token scale, a scale a head, the token id, 128 shared level bits a layer and
every head's 256 signs — the "Binary Directional Provenance" signature, the
packed sign bits of Q itself (bit set ⇔ `q >= 0`) with a level beside them.
Retrieval is therefore a **decode→decode `Q·Q` consensus**: a query token's
int8 Q rows (`sig_v2/probe.rs`) are multiplied against every gallery token's
stored signs and levels, not against K and with no PCA projection. At turn
seal the capture kernel writes each token's part at each signed layer
(`sig_v2/gpu_capture.rs`), the host assembles the records
(`scheduler/provenance_capture.rs`), and the turn's history is persisted on the
substrate as the `wide_q_sigs` blob (`substrate/`).

### 5.2 The paged VRAM gallery arena

Re-uploading every candidate turn's signatures on every scan was the
bottleneck; `provenance/gallery_arena/` fixes this by keeping the records
**resident in VRAM** between reprojections. A turn occupies fixed-size
group-major pages of `PAGE_TOKENS = 32` tokens (`gallery_arena/pages.rs`; 8 KiB
for a page holding all three signed layers — 10 words a token a layer, signs
then level bits — and its 2-word-a-token header strip),
each page one slot of the device's own slot arenas carved from the reservation
(`gallery_arena/setup.rs`), so an evicted or re-sealed turn releases only its
slots and an empty arena hands its region back to the span. Like the paged-KV
→ CUDA interface, a scan uploads only the **addressing** (the page's absolute
device address for each group, the segment prefixes and the probe) and the
paged BDP kernel reads the resident pages in place (`gallery_arena/scan/`).
Residency is keyed by stream, so every conversation on the card shares one
arena, and a layer nothing weighs is left out of a page
([`docs/gallery_residency.md`](docs/gallery_residency.md)). The warm/cold tiers
already exist independently (the substrate's `wide_q_sigs` blob and the redo
log); the arena owns only hot-tier VRAM residency and rebuilds an evicted turn
from the substrate's encoded signatures on demand. Archived original design:
[`docs/archived/paged_gallery_arena.md`](docs/archived/paged_gallery_arena.md).

### 5.3 The scan kernels (`candle-kernels/src/provenance/`)

The version-2 scan (`bdp_v2.cu`, [`docs/provenance_selection_v2.md`](docs/provenance_selection_v2.md)
§9.3) is the only scan: INT8 tensor cores (`mma.m16n8k32.s8`, sm_80+ incl.
Blackwell) multiply each probe token's int8 row against the gallery's stored
values `s · (1 + L)`, signed statistics per case — 2.30 ms at 1M slots × 256
probes × 3 layers on the RTX PRO 5000. `bdp_v2_heads.cu` runs the per-head
passes (phase 1's scaled reading, reverse attention), and `prov_lock_score.cu`
the fused phase-lock score. Each is held to its CPU reference exactly
(`sig_v2::gpu_scan_tests`); the ranking of a segment's cases is
`bdp_vote.cuh`'s. `prov_forward_q2k.cu` is phase 3 on the card — questions'
raw Q against sections' keys held as Q2_K pages beside the signature pages —
and `prov_dedup_codes.cu` names each token's gallery dedup code
([`docs/gallery_dedup.md`](docs/gallery_dedup.md)).

### 5.4 Scoring, normalization, and feeding selection

Raw scores are not comparable across candidates, so
`candle-conversation/src/normalization/` reads each competition's candidates
as robust z-scores among themselves on the probe at hand, places the z on a
band where 1000 is "1 in 100", and cuts the competition to a bounded pool
(`robust_z.rs`). A competition is a turn group or a section collection —
never across scopes, never at the token-budget "layer" level. Nothing is
learned from traffic: a candidate reads the same on its first probe as on its
thousandth. Design:
[`docs/provenance_selection_v2.md`](docs/provenance_selection_v2.md) §4.5; the
learned-background engine it replaced is recorded in
`docs/archived/provenance_score_normalization.md`.
Normalized scores update an online per-tool/per-turn belief
(`provenance/gather.rs::belief_step`, `provenance/belief.rs::ToolBelief`)
that `projection::Builder`/`resolver/mod.rs` reads on the *next* reprojection to
decide which turns, sections, and tools are in-window. The knowledge base's
files are chosen in three phases (`provenance/three_phase/`,
[`docs/provenance_selection_v2.md`](docs/provenance_selection_v2.md) §5–§6): the
phase lock shortlists, reverse attention cuts, and forward attention orders what
the cut keeps into the budget.

### 5.5 The immutable summary forest

History beyond raw turns is indexed at multiple resolutions by an
append-only 8-ary Merkle Mountain Range (`summary_tree/`, `tree/`) —
`SummaryOfTurns` leaves over one exchange, `SummaryOfSummaries` nodes over
exactly 8 same-level children. Nodes are immutable once created (no
AVL-style rotation, no `dirty` bit); the BDP scan drills from a coarse
"peak" node down into its immutable children to recover detail — the same
provenance-selected attention, rooted at multiple resolutions instead of one
global root. Archived original design: [`docs/archived/immutable_summary_forest.md`](docs/archived/immutable_summary_forest.md).

---

## 6. The MoE expert pipeline and Markov prefetch

Every daemon runs **Qwen4-35B-A3B StyleTune** (35B total, 3B active, the
`qwen4exp` architecture — `MODEL` in `zend/src/model.rs` and
`npcd/src/model.rs`, [`docs/qwen4_35b_a3b.md`](docs/qwen4_35b_a3b.md))
whatever the card. A MoE model of that size cannot hold every expert
resident on a 16 GB card, so `candle-transformers/src/models/expert_lre/`
keeps every expert readable by the GPU at all times — from a VRAM slot, from
pinned host memory, or, cold, from the NVMe pack once a stager thread has
staged it — and names where in a live table (`live_table.rs`,
`docs/moe_live_dispatch_design.md` §0). The forward thread (`dispatch/`) enqueues
each MoE layer (bucketize, gather, gate/up/down, scatter) and never waits on
the host; the expert kernels' worker blocks copy every non-VRAM expert's row
tiles into VRAM scratch and compute them. The pipeline thread
(`pipeline/mod.rs`, handle in `handle/mod.rs`) owns VRAM residency — scores,
the Markov transition matrix, promotion, eviction — off the critical path,
with `&mut self` on `ExpertCacheInner`. Eviction is a retarget (every expert has
a copy in the pack, so it moves no bytes) ranked by `score × position`: an LFU
score with recency decay, times a mild multiplier that falls with forward
(wrapped) reuse distance, run first over the experts the warm tier holds and
over pack-only experts only for the shortfall; the first `PINNED_LAYERS` MoE
layers are never evicted.

**Markov expert prediction** (`expert_lre/transition.rs`) — an online,
self-learning transition matrix predicts a layer's expert routing from the
prior layer's observed routing (no offline calibration), 69% hit rate on
Qwen3-30B-A3B (`docs/archived/markov_expert_prediction_eval.md`). It is one of
three predictors: each row ahead's candidate list is the union of the router
look-ahead's votes, the tables' candidates and recent decode routing, ranked by
measured worth and cut at a cap (`expert_lre/blend.rs`). Prediction is worth
nothing at prefill width, where the next layer routes to most of its experts;
a prefill-width row promotes the next row's scored experts instead. Eviction
inside a wave prefers **the layer the wave just left** (`L-1`, wrapping) — the
longest reuse distance until the next full sweep (`cache/policy.rs`,
`behind_protection`).

**Wave-batched grouped GEMM** (`expert_lre/dispatch/`) steps every
in-flight session through a layer together, so an expert loaded over PCIe is
shared by every token routed to it that wave — PCIe cost amortises across
the batch instead of being paid per session. **Continuous fair waves**
(`docs/continuous_fair_waves.md`) decouples the *layer* traversal from the
*inference* wave: a decode cursor sweeps every layer every wave (its hot
experts stay continuously re-touched, never aging out of the LRU) while a
background prefill/glue cursor creeps through layers at a rate set by a
per-layer `decode_priority` (`Low`/`Normal`/`High`/`Urgent`, the
decode-to-prefill airtime ratio). Where the two cursors coincide at a layer,
their tokens co-batch through one grouped GEMM.

---

## 7. The CUDA kernel layer (`candle-kernels/`)

Kernels are compiled **ahead-of-time**, not JIT-loaded at runtime.
`candle-kernels/build.rs` (shared logic in `candle-kernels/build_utils.rs`)
partitions `src/*.cu`/`*.cuh` into named **archive groups** (`simple`,
`quantized`, `sampling`, `provenance`, `paged-decode`, `paged-prefill`,
`paged-glue`, …), computes a **SHA-256 hash per kernel and per group**, and only
re-invokes `nvcc` for groups whose hash changed — the rest come from cached `.a`
static archives. Every kernel builds for the whole fleet: one `-gencode` per
entry of `KERNEL_ARCHES = [86, 89, 120]` (Ampere sm_86, Ada sm_89, Blackwell
sm_120), **SASS only, with no embedded PTX** — a card outside the list has no
image to load, so a new card is a new entry there, and
`CudaDevice::validate_compute_capability` refuses an unlisted card at device
creation. Archives link statically (`cargo:rustc-link-lib=static=<group>`) into
the final binary; there is no runtime kernel-loading step.

The 32-token block size is written three times — `CHUNK_SIZE` in `candle-nn`
(`kv_cache/chunked/types/mod.rs`), `candle_kernels::CHUNK_SIZE`
(`candle-kernels/src/lib.rs`) and `ARENA_CHUNK_SIZE` in `arena_table.cuh` — and
no build step compares them (§4.1): it is a correctness constant, not a tuning
knob.

| Directory | Contents |
|---|---|
| `paged-decode/` | Single-token-per-sequence attention over the paged KV cache; `SlotHeader`/`slot_types.cuh` absolute-pointer addressing |
| `paged-prefill/` | Multi-token prefill attention, INT8 context path |
| `paged-glue/` | Boundary gap-fill attention for reprojected context stitching |
| `paged-latent/` | Latent (K≡V) attention for the sparse-latent MoE family (`latent_moe/`) |
| `delta-net/` | DeltaNet decode-step, conv-step and fused prefill-scan kernels for the hybrid recurrent models |
| `quantized/` | Native quantized matmul (GEMV/GEMM ladder, greedy decomposition), `impl/` and `loader/` subtrees |
| `provenance/` | The version-2 provenance kernels — `bdp_v2.cu` (the INT8 tensor-core scan), `bdp_v2_heads.cu` (per-head passes), `prov_lock_score.cu` (the fused phase-lock score), `prov_forward_q2k.cu` (phase 3's forward attention over Q2_K key pages), `prov_dedup_codes.cu` (the gallery dedup codes), shared `bdp_chunk.cuh`, `bdp_v2_chunk.cuh` and `bdp_vote.cuh` |
| `dit-attn/` | Dense INT8 tensor-core attention for the diffusion-transformer image model (`dit_attn_int8.cu`) |
| `rope/` | The RoPE rung tables every paged attention kernel takes (`rope_table.cuh`) |
| `sampling/` | The fused all-modifier sampling kernel |
| `simple/` | Small utility kernels, including `kv_migrate.cu` (the tier-migration copy kernel) |
| `dequant/`, `quantize/`, `convert/`, `mma/` | Format conversion and MMA building blocks shared across the above |

**Adding a kernel**: add the `.cu`/`.cuh` under the right `src/<subdir>/`,
register it in that subdir's archive group in `build.rs` (SHA-256 picks up
the change automatically), declare the `extern "C"` FFI signature in that
subdir's `api.rs` — or, in `simple/`, in a `<kernel>.rs` beside the `.cu`,
declared in `simple/mod.rs` — (re-exported from `candle-kernels/src/lib.rs`), and call it
`unsafe` from `candle-core/src/cuda_backend/`, or directly from
`candle-nn`/`candle-transformers` for paged/provenance kernels that touch
chunked-cache internals.

---

## 8. Conversation substrate & persistence

### 8.1 Substrate model

`substrate/mod.rs`'s `Substrate` is the concrete per-session store of turns and
sections; `projection/` is a **pure structural reconciler** that compresses
that unbounded substrate into a fixed-size context window every
reprojection — it owns no content, no tokenizer, no scoring, only the
declared schema and the budget/selection rules. The schema (authored as
YAML, `projection/yaml/mod.rs`, `projection/schema/mod.rs`) declares a hierarchy:

```
Schema
├── SystemPrompt → [Section, Section, ...]        (static, shared by every layer)
└── Layers                                        (ordered; "dialogue", "repo_map",
    ├── Layer { score_formula, budget, ... }        "code_reading", etc.)
    │   └── Groups
    │       └── Group { selection rule, budget }
    │           └── Turns                          (append-only, opaque to this crate)
```

Selection rules are a closed set (`SelectionRule`, `projection/schema/selection.rs`) —
`always_visible`, `top_k(k)`, `single`, `conversation { recent,
historical_top_k, lineage_base }` (`Sequence`), `birth { window }` (a
conversation by birth: its lineage, then its newest exchanges whole while they
fit), the collection-only `named` and `offered`, and `working_set { share }` —
evaluated by score (except the explicit `named` pick and `birth`, which goes by
recency), but
turns always **emit in insertion order** (score decides who's in-window;
sequence order decides how it reads). Archived original design:
[`docs/archived/conversation_builder.md`](docs/archived/conversation_builder.md).

### 8.2 Timelines, turns, sections, collections

A **turn** is one user/assistant exchange. A workspace's folders and files are
not turns: each is sealed into the knowledge base as placed sections of the
`files` collection (§9). A **timeline** (`TimelineId`) is a distinct KV-bearing
projection lineage — a re-scan or fork mints a new timeline rather than
mutating an old one, keeping provenance normalization scopes (§5.4) and KV
sharing well-defined. A **section** is a system-prompt fragment; a
**collection** is a named group of sections filled from a folder or the tool
registry — `zend/src/ingest.rs` derives load plans purely from the schema's
declared structure, so nothing about *how* to populate a layer lives in the
YAML itself.

### 8.3 The redo log and why persistence is mandatory

`candle-conversation/src/persistence/` is a generalized (not
conversation-specific) module: an append-only, content-addressed, segmented
redo log — the files `substrate/seg-<id>.log`, each sealed at ~4 GiB
(`SEGMENT_TARGET_BYTES`) with a fresh one opened above it (`segment.rs`,
`segmented_log.rs` — [`docs/archived/segmented_substrate_log.md`](docs/archived/segmented_substrate_log.md)).
**There is no in-memory-only mode** — `Substrate` cannot be
constructed without a backing log; every turn append and section ingest goes
through this layer, no `Option<Persistence>` seam. One concern per file:
framing (`record/mod.rs`), the append/fsync log itself (`log_file.rs`), the
skip-load header walk (`walker.rs`), the in-RAM last-writer-wins index
(`manifest.rs`), the recovery chains (`content_hash.rs`, `header_index.rs`,
`recovery.rs`), O(1) dead-byte accounting and whole-file rewrite
(`accounting.rs`, `compaction/mod.rs`), multi-log/shared-base loading
(`inherit.rs`), the tier-migration orchestrator that drives `candle-nn`'s
`kv_pack`/`kv_unpack` (`transfer.rs`), the background thread (`thread/mod.rs`),
warm→hot promotion (`elevate.rs`), and the NVMe→VRAM bridge
(`cold_load.rs`). Archived original design:
[`docs/archived/kv_tier_migration.md`](docs/archived/kv_tier_migration.md) §13.

**Replication.** In a cluster a substrate is one member's full copy of a store
every member of its app holds. Each record carries its origin, its sequence
there and a version stamp, and is applied so that the greatest stamp on every
value wins whatever order records arrive in (`substrate/apply_records.rs`).
The persistence layer tracks which records of each origin this member holds,
so a catch-up asks only for what is missing (`persistence/replication.rs`,
`replica/`, `remote/`); the `cluster` crate carries the records between
members over the gateways' sockets (`cluster/src/replicate/`), driven from the
member's side by `host/src/cluster/store.rs`. Replication stays off the hot
path: a remote record enters the substrate cold, and `elevate_to_hot` brings it
to VRAM when a projection first reads it. Design:
[`docs/replicated_substrate.md`](docs/replicated_substrate.md) §6–§7.

---

## 9. The `zend` daemon (`zend/`)

`zend` turns the conversation engine into a running service, as a tenant of
the host process (§2; in production inside `motherd`, beside `npcd`). Its
OpenAI-compatible routes (`zend/src/api/`, built in `api/mod.rs` —
`/v1/chat/completions`, `/v1/models`, the `/v1/substrate/zend/*` introspection
routes, `/v1/conversations/*`) are mounted on the host's one server, beside
the endpoints every tenant shares (`host/src/endpoints/` — `/v1/status`,
`/v1/telemetry`, the `/ws/logs` websocket) and the web UIs the host embeds
(`host/src/ui.rs`). They front a `ZendSession` (`session/mod.rs`) that owns
the `ConversationEngine`.

**Ingest** populates non-dialogue layers of the projection schema with no
per-layer code: `ingest.rs` derives a load plan purely from the schema's
declared structure (the `Sequence`-selection group is the live dialogue
layer and is excluded; `repo_map` and `code_reading` are recognised by
convention and ingested from the repositories' branches
(`zend/src/branch_ingest/`); a layer declaring an `ingest:` block is built from
the layers below it (`zend/src/layers/`, `docs/zend_layers.md`); everything else
reads ChatML records from a same-named folder).
Two pipelines matter architecturally, and both seal what they read into the
**knowledge base** — the `files` collection (`zend/src/files/`,
[`docs/provenance_system_collection.md`](docs/provenance_system_collection.md)) —
as placed sections, not as reading turns in a conversation. **`repo_scan/`**
seals each folder a branch lists as its listing (`files/listing.rs`) and records
it as a file's text is. **`code_read/`** keys each file by its path and blob id,
cuts it into sections where `file_read` pages it (`files/sections.rs`), and seals
them as members, each section continuing the ones before it in its file
(`files/ingest.rs`). The file's text is prefilled, never decoded: the one thing
decoded is the summary a section's header carries (`files/section_header.rs`,
`files/section_summary.rs`). Each section is sealed under that header, and when
sections are placed only their headers are computed live, one after another in a
single run ([`docs/section_scaffold.md`](docs/section_scaffold.md)). A file is
sealed again only when no record carries its key. Files ingest **in parallel**
(`CODE_READ_PARALLELISM` workers), each worker's forwards coalescing into the
scheduler's shared multi-session batching, amortising the MoE expert load
exactly as any other wave.

**Tools** (`tools/mod.rs`, `tool_def/mod.rs`, YAML specs under `zend-tools/definitions/`) are
declared data — network sessions (SSH/TCP/TLS/HTTP/SQL), crypto primitives,
file/credential management, code execution — surfaced as the `tools`
section collection and selected into context by the same
provenance/normalization machinery as everything else (§5.4).

**Projection schema**: `zend/src/prompts/projection.yaml` is the concrete
schema zend runs — its layers (`repo_map`, `code_reading`, `dialogue`), the
system prompt's collections, the dialogue layer's `decode_priority: urgent`
for the continuous-fair-waves throttle (§6; a layer that states none is
`Low`), and their budgets.

---

## 10. Concurrency and the VRAM governor

The scheduler (`candle-conversation/src/scheduler/`) is a **single background
thread** that owns the forward — model weights, KV arenas, the expert pool,
the provenance gallery arena. The other threads that issue device work — the
persistence thread's tier copies (§4.3), the expert pipeline — do so on the
device's one stream, under a lease. Caller threads never touch the GPU; they
submit `SchedulerRequest`s (`scheduler/requests.rs`) over a channel and
receive `TurnHandle`s (`handle.rs`).

**Waves.** A wave is the unit of scheduling: a mixed forward whose rows are
the union of in-flight decode (`q_len == 1`), prefill, and glue tokens for
one step, built as one packed batch header spanning all three
(the archived original is `docs/archived/unified_wave_inference_engine.md`;
the scheduler as it runs is `docs/continuous_fair_waves.md`). Attention runs
per-type (three kernel launches, each into its disjoint row range of one output
buffer);
everything after attention — `o_proj`, FFN norm, the MoE grouped GEMM — runs
**once** over all rows, which is where the PCIe-amortisation gain comes
from. Continuous fair waves (§6) decouple the decode cursor's per-wave full
sweep from prefill/glue's throttled creep so a large ingest never evicts the
live decode session's hot experts.

**Admission and the VRAM governor.** `candle-core/src/vram/` owns a
process-global `VramGovernor` per GPU, and its role is startup: a "balloon and
measure" boot step establishes the true resident capacity `C` (not raw
`cuMemGetInfo` total); allocations are tagged by `AllocClass` (`Weights`,
`Expert`, `Scratch`, `Kv`) purely for accounting, never as an availability
gate — the live measurement (DXGI on Windows, `cuMemGetInfo` on Linux) is the
sole source of truth, and the expert cache and the KV reservation are sized
from `C` once. The reservation is one contiguous device span shared by persist
staging, KV regions, the per-forward transient tier and the expert weight
zone, with the elastic `weight_floor` between the last two
([`docs/vram_span_partition.md`](docs/vram_span_partition.md)); because the memory
is claimed once there is no runtime relief ladder, and the scheduler reads an
exact free-region count when it admits work. KV is moved to the warm tier by
the persistence thread's drain (§4.3). Startup measurement design:
[`docs/vram_governor_design.md`](docs/vram_governor_design.md).

---

## 11. Where to look

| Concern | Directory / file |
|---|---|
| Gateway (routing, sign-in, the cluster's front door) | `web/src/`, `web/src/cluster/` — `docs/web_gateway_design.md` |
| Daemon process: startup, the one server, shared endpoints, UIs, engine slots | `host/src/` (`run.rs`, `server.rs`, `endpoints/`, `ui.rs`, `slots.rs`) — `docs/shared_model_host.md` |
| Daemon entry points | `motherd/src/main.rs` (zend + npcd, what production runs), `zend/src/main.rs`, `npcd/src/main.rs` |
| The model the daemons run | `zend/src/model.rs`, `npcd/src/model.rs` (`MODEL`) — `docs/qwen4_35b_a3b.md` |
| Supervision, trials, last known-good binaries | `keep/src/`, `keep/keep.yaml` — `docs/replicated_substrate.md` §3.5–§3.11 |
| Cluster socket, consensus, membership, rollouts | `cluster/src/`, `host/src/cluster/`, `web/src/cluster/` — `docs/replicated_substrate.md` |
| Substrate replication | `candle-conversation/src/persistence/replication.rs`, `replica/`, `remote/`, `substrate/apply_records.rs`, `cluster/src/replicate/` |
| NPC daemon | `npcd/src/` — `docs/npc_engine_design.md` |
| MCP connector, jobs | `mcp/src/`, `zend/src/mcp/`, `agent/src/jobs.rs` — `docs/claude_zend_gateway.md`, `docs/mcp_app.md`, `docs/jobs.md` |
| zend's HTTP API | `zend/src/api/` |
| Repo/code ingest | `zend/src/repo_scan/`, `zend/src/code_read/`, `zend/src/branch_ingest/` |
| Knowledge base (files as placed sections) | `zend/src/files/`, `candle-conversation/src/provenance/three_phase/` |
| Tool catalog | `zend/src/tools/`, `zend-tools/definitions/` |
| Conversation engine entry point | `candle-conversation/src/engine/mod.rs` |
| Scheduler / wave loop | `candle-conversation/src/scheduler/run/scheduler_loop.rs`, `scheduler/requests.rs`, `scheduler/mod.rs` |
| Projection schema + builder | `candle-conversation/src/projection/` |
| Substrate (turns/sections storage) | `candle-conversation/src/substrate/` |
| Summary forest | `candle-conversation/src/summary_tree/`, `tree/` |
| Provenance capture + BDP scan (host) | `candle-conversation/src/provenance/` (signatures in `sig_v2/`) |
| Provenance gallery VRAM arena | `candle-conversation/src/provenance/gallery_arena/` |
| Score normalization | `candle-conversation/src/normalization/` |
| Redo log / tier migration (host) | `candle-conversation/src/persistence/` |
| Chunked KV cache (paging, arenas, GIDs) | `candle-nn/src/kv_cache/chunked/` |
| Adaptive quantization policy | `candle-nn/src/kv_cache/chunked/compression_policy.rs`, `sampled_selection/` |
| Migration kernel binding | `candle-nn/src/kv_cache/chunked/migrate.rs` |
| Batched inference API | `candle-transformers/src/models/batched_inference/mod.rs`, `batched_model/mod.rs`, `batched_layer/mod.rs` |
| MoE models + expert pipeline | `candle-transformers/src/models/qwen4exp/` (the daemons' model), `quantized_qwen3_moe/mod.rs` (the benchmarking MoE), `expert_lre/` |
| VRAM governor | `candle-core/src/vram/` |
| CUDA kernels (AOT) | `candle-kernels/src/` (see §7 table), `build.rs`/`build_utils.rs` |
| Design docs (authoritative) | `docs/*.md`, `docs/deepseek/*.md` (index: `docs/README.md`) |
