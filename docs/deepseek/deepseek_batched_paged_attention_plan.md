# DeepSeek-V4 — batched/paged hybrid attention + kernelization plan

## Abstract

DeepSeek-V4-Flash replaces dense attention with a **natively sparse, learned** form: one 512-d
latent per position serves as both K and V, and each query attends a **fixed ~640-key budget** — a
sliding window plus an Indexer-selected top-k over a pooled compressed corpus — regardless of
context depth. This plan ports that model from its working single-session prototype (host-tensor KV,
green on the "Paris" golden, fully int8) onto the engine's production **batched/paged substrate**:
the window moves into the arena KV cache, the compressed corpus into a tiered gallery (`FloatGallery`:
an int8+BF16 latent cache plus f32 scoring keys), and the attention into a thin `paged-latent` fork of
the tuned INT8 paged kernels, batching ~64 sessions with exactly one host readback per decoded token.

Two ideas carry the design past the model's native 1M-token limit. First, **retrieval becomes
two-stage**: the engine's training-free binary BDP scan runs as a cheap recall filter *inside the
Indexer's own learned space*, and the Indexer float-rescores only the shortlist — so the learned
selector never sees a corpus larger than it was trained on, removing both its cost bound and its
training bound. Second, **persistence is position-free**: KV is stored
pre-RoPE, and the compressor is a monoid (`GroupPartial` is its reference algebra, §C), but the persistence
design does not carry an open `(m,l,acc)` accumulator across a turn boundary — it closes the
partial group at turn seal and persists it as an ordinary corpus entry
(`deepseek_turn_seal_persistence.md`; the model-side seal is built, the conversation side is Not built).
The glue-phase compression fold designed in §E/§G.6 is **not
built**. Everything static stays baked (sealed turn interiors, intra-turn markers); only the few
dynamic seams regenerate (static system-prompt tree glue is designed in §F and **not built**). The implementation advances
along a strict test ladder — frozen CPU reference → kernels on synthetic data → the "Paris" engine
golden → a temp-substrate conversation engine — with each step gated on the previous rung staying
green, and the reported compression re-baselined against what a traditional FP16 dense-attention
model would hold at the same depth.

## Key principles (what drove every outcome below)

1. **Attend a relevant subset, never the full history.** Qwen does it externally (BDP elevates
   what dense attention sees); DeepSeek does it natively (the Indexer). Same idea, different layer —
   so wrap the native selector with the external one instead of choosing between them (§A, §D).
2. **Coarse-to-fine: training-free recall wraps learned precision.** Binary sign-space BDP handles
   unbounded recall cheaply; the learned float Indexer supplies exact top-k on a shortlist it can
   trust. Each stage does only what it is good at (§B, §D).
3. **The attended budget is fixed; only the addressable corpus grows.** ~640 keys per query at any
   depth — that bound *is* the O(1)-error property. Scaling to 1M+ means growing RoPE extent and
   corpus tiers, never the window or top-k (§B, §L).
4. **The conversation is the KV corpus.** Token ids are ground truth; per-layer KV (window ring +
   compressed pair, the partial group closed at seal) is the persisted cache that makes resume O(1). The residual
   stream is per-token scratch and is never persisted (§C).
5. **KV is position-free and relocatable.** Store pre-RoPE; derive position and apply RoPE in the
   kernel at read time. Bit-identical KV at position 100 or 900,000 is what enables prefix sharing,
   tier migration, and reassembly (§C).
6. **Streams fold as monoids; boundaries are cuts in the fold.** The compressor pool is associative
   under the LSE merge — the same primitive as split-KV combine — so turn-aligned persistence and
   ratio-aligned compression can coexist by carrying `(m,l,acc)` across the cut (§C). The
   turn-seal design cuts the fold at the turn seal instead (the partial group is closed and stored), and
   `GroupPartial` stays reference algebra.
7. **Embed everything static; regenerate only what reordering invalidates.** Sealed interiors and
   intra-turn glue are baked and Arc-cloned; only inter-turn seams re-prefill. The designed
   extensions — static tree glue baked per branch (§F) and the compression fold riding the glue seam
   (§E) — are **not built**.
8. **Reuse the substrate; fork only what attention control flow forces.** The per-band dequant, int8 MMA wrappers,
   32-token paging and split-KV combine transfer verbatim; the fork exists only for K≡V single-latent,
   the index-driven walk, and partial RoPE (§G, Part III).
9. **Everything stays on the GPU; one readback per token.** The sampler sync is the only
   host round-trip decode is allowed. The big weights are prepared offline; only the small float
   weights (and the per-group output projection) are requantized at load (§1, §2).
10. **Every step is gated on a frozen golden.** The CPU reference is never edited to make a kernel
    pass; kernels validate on synthetic data before touching live state; the substrate enters last;
    "Paris" must survive every rung (Part IV).

---

Synthesis of a code investigation across the paged attention kernels, the arena KV system, the
wide-Q per-conversation state machinery, and the DeepSeek decode path. This is the plan that
turned the original **single-session prototype** (host `Vec<Tensor>` KV) into the
**batched/paged engine on the production substrate** (`latent_moe/wave/`), plus the smaller fixes.
Where a section below still reads as a plan, its status line (or §K's table) says what is built.

---

## 0. Where we are

- The batched/paged engine is built. `latent_moe::Engine` (`latent_moe/engine.rs`) holds the
  resident weights, the arena KV (`ChunkedKvBacking`) and the shared `ExpertCache`;
  `latent_moe::BatchedEngine` (`latent_moe/wave/`) wraps it as a `ManagedBatchedModel` (§K step 5)
  that the scheduler binds for `ModelArch::DeepSeekV4`
  (`candle-conversation/src/models/builder/load_arch.rs`), driving the **paged-latent attention
  kernels** (`candle-kernels/src/paged-latent/`) over the arena KV cache and a `FloatGallery`
  per compression layer. The block-streaming reference (`latent_moe/streaming.rs`,
  `latent_moe/transformer.rs`, host-tensor `attention.rs`) remains the correctness oracle.
- The Qwen3-MoE production path that this plan reused: `quantized_qwen3_moe/model.rs` implements
  `BatchedModelCore` + `BatchedAttentionLayer`, drives the **paged INT8 attention kernels**
  (`paged-decode/`, `paged-prefill/`) over the same **arena KV cache** (`candle-nn/kv_cache/chunked/`),
  batching ~64 sessions spatially across the grid. The int8 weight work carries over unchanged.

_Reuse audit (built components): the int8-KO forward is reused verbatim (`QMatMul::forward_via_int8` in `candle-core/src/quantized/qmatmul_forward.rs`, `dense_qmatmul` in `candle-core/src/quantized/cuda/dense_matmul.rs`). `QLinear` (`latent_moe/linear.rs`) Quant/Int8 arms overlap the transformers `QMatMul` wrapper (`quantized_matmul.rs`) — only its `Dense` reference arm is additive (a fold-able cleanup). MXFP4_KO (`candle-core/src/quantized/ko_quant/mxfp4_ko.rs`), Sinkhorn (`candle-kernels/src/simple/sinkhorn.cu`), `prepare_ko_gguf` (`candle-core/src/quantized/prepare.rs`, which reuses `repack_to_host` in `candle-core/src/quantized/cuda/repack_host.rs`), and the Compressor/Indexer/mHC math are NOVEL — no prior art._

---

# Part I — Architecture foundations (why the design is what it is)

## A. How DeepSeek attention differs from Qwen3 (the premise)

**Qwen3-30B** (what the paged kernels were built for): standard GQA, **dense over the full causal
history**, separate K/V per KV head, full-vector RoPE. The model has no notion of relevance — it
attends whatever is resident. "Unbounded context" for Qwen is achieved **outside the model**: the
BDP/provenance layer scans the corpus with per-token Q signatures
(`docs/provenance_signature_v2.md`), ranks past chunks/turns, and
**elevates the winners into the hot KV tier** so the dense kernel only *sees* a relevant subset.
Coarse (chunk/turn), residency-level, external, low-bit, training-free → demonstrated to 25M.

**DeepSeek-V4:** selection is **inside the model, and trained.**
- **Latent single-KV (K≡V):** one 512-d latent per position serves as **both K and V**, shared
  across all query heads (MQA, `n_kv_head=1`). The "value" is the (partially-roped) latent itself.
- **Hybrid two-source attention:** each query attends `[ sliding window (last window_size raw
  tokens) ‖ indexer-selected top-k compressed entries ]`. A **Compressor** pools every `ratio` raw
  tokens into one compressed entry; the **Indexer** (learned `q·k`) picks the top-k.
- **Layer kinds:** SWA (window only), HCA (window + all compressed), CSA (window + indexer top-k).
- Per-head learned **sinks**; **partial-range RoPE** (nope‖rope); grouped low-rank output proj.

Both systems implement the same idea — *attend a relevant subset, not all of history* — at different
layers: **Qwen = dense attention + external BDP retrieval; DeepSeek = native learned sparse
attention (the Indexer).** The Indexer is "**BDP, but learned, float, per-query, trained-for-1M.**"
That correspondence is the whole design.

## B. What bounds DeepSeek to 1M

The **attention is O(1) in context** — each query attends a fixed budget (`window_size + index_topk
≈ 640` keys) regardless of depth. That is the O(1)-error property; it is **not** the limit.

The limit is the **Indexer**, two ways:
1. **Learned → trained for ≤1M.** The Indexer (and the YaRN RoPE on the long-context layers) is
   calibrated to the context distribution seen in training. Past ~1M its top-k stops being the
   actually-relevant entries. *Quality bound.*
2. **O(N) float scan.** The Indexer scores **all** `N/ratio` compressed entries every step to find
   the top-k — a linear float `q·k` scan. *Cost bound.*

BDP has neither: training-free (position never goes OOD) and cheap-binary (XNOR+popcount, 3–10 ms
over the full corpus). That contrast is the entire lever for §D.

## C. Persistence — the conversation *is* the KV corpus

**Two clocks.** The residual/mHC stream flows layer→layer but is **rebuilt from scratch every token**
and discarded — it is one token's computation, not conversation state. The conversation state is the
**KV cache** each layer accumulates; the inter-layer flow is never persisted, the KV is.

**The persisted unit** (per attention layer, per conversation):
```
window ring     [window_size, 512]   — pre-RoPE
attn corpus     [G, 512]             — pre-RoPE, post-RMSNorm   (attended values)
indexer corpus  [G, 128]             — pre-RoPE, post-RMSNorm   (scoring keys)
trailing partial group (per compressor: attn AND indexer)      — pre-RoPE
```
_As designed and as built on the model side, the trailing partial group is not persisted open: the turn seal closes it into a corpus
entry (`IncrementalCompressor::close`), so the persisted unit is the window ring plus the closed corpus
pair (`deepseek_turn_seal_persistence.md`)._

Ground truth is the **token ids** (the KV is a cache, replayable in O(N)); we persist the KV to make
resume O(1) (no re-prefill). The corpus is a **pair** (512 attended + 128 scoring) — persist both, or
the Indexer has nothing to score against on resume.

**Position + RoPE are NOT persisted** — same as the paged kernels: store KV **pre-RoPE**, and the
decode/prefill kernel applies RoPE at read time from a position **derived from the arena layout**
(window: token seq-pos from `TokenSlice.rope`+offset; compressed: group-start = `f(corpus index)`).
This drops the position counter entirely and makes the persisted KV **position-free / relocatable**
(bit-identical at pos 100 or 900,000) — the property that already lets the paged cache prefix-share
and tier-migrate.

**Turn/group misalignment — the compressor is a monoid.** Persistence is **turn-aligned**;
compression is **`ratio`-aligned**; so groups straddle turn boundaries, leaving partials. The pool
is a per-channel softmax-weighted sum:
```
s_t      = score_t + ape[within_group_offset(t)]
entry[c] = Σ_t softmax_t(s_t[c]) · kv_t[c]          # pre-RoPE
```
which is **associative under the online-softmax (LSE) merge** — the *same* primitive as the attention
split-KV combine. Represent a partial as per-channel `(m, l, acc) = (max s, Σ e^{s−m}, Σ e^{s−m}·kv)`;
merge two partials of the same group by the LSE rule; finalize `acc/l` → RMSNorm when the group
completes. So a turn persists its complete groups **+ a trailing `(m,l,acc)`**; on resume the next
turn's leading tokens fold in and the group finalizes — **exact, no re-prefill**. The fold is
position-free; the only thing riding along is each fragment's bounded **within-group offset**
(`0..ratio−1`), because `ape` is *relative*. (Overlapping `ratio=4`: same fold, the partial also
carries the retained prev-half; dependency window is `2·ratio`.)

The compressor being a monoid `⟨(m,l,acc), LSE-merge, identity (−∞,0,0)⟩` is **why** turn-aligned
persistence and ratio-aligned compression coexist: you are folding a stream, and folds do not care
where you cut them, as long as you carry the accumulator across the cut. **The turn boundary is just
a cut in the fold.**

> **Where the fold fires (see §E) — Not built; plan of record.** The monoid is the merge *operator*;
> it does not run at persistence time. On a **reassembly** (BDP reorders the prefix) the boundary group is
> *reorder-dependent* — its tokens' hidden states change — so it must be **re-folded against the new
> order in the glue phase**, using the boundary tokens' freshly re-prefilled compressor projections.
> Only the trailing partial `(m,l,acc)` is persisted; the finalized boundary entry is regenerated at
> the seam, never stored baked. On a plain resume with no reorder this degenerates to the pure
> arithmetic replay above.
>
> _Status: the persistence side of this is superseded by `deepseek_turn_seal_persistence.md`: the
> partial group is closed at seal and persisted as an ordinary corpus entry, no open `(m,l,acc)` crosses a
> turn boundary, and `GroupPartial` is reference-only algebra._

## D. Corpus selection — BDP recall (in Indexer space) → Indexer precision

**Use a BDP sign scan as the *recall* stage, not as a replacement for the Indexer.** Two
refinements make it right:

1. **Run BDP in the Indexer's own learned 128-d space** — sign the *Indexer's* query and the
   *Indexer's* keys, XNOR+popcount agreement over that space (not the raw attention Q). The model
   *trained* that space to make relevance ≈ similarity, so the domain gap is small (query and key are
   the same learned relevance representation — unlike the tool-selection call-vs-def gap that runs at
   chance). Theory: sign-agreement is SimHash — Hamming agreement estimates the cosine **angle**,
   which is the direction signal the Indexer's `Σ_h relu(q·k)·w_h` is dominated by.
2. **Binary is lossy on precision** — it drops the Indexer's per-head gating (`weights_proj`), the
   relu, and magnitude. So BDP is a faithful **recall** filter but a lossy **precision** selector,
   and the model was QAT-trained on the Indexer's *exact* top-k.

**Two-stage, coarse-to-fine:**
- **BDP recall** (cheap binary, training-free, O(N) but ms over millions): scan the full corpus —
  *including past 1M* — and shortlist up to 1024 candidates in the sign space (`shortlist_m`).
- **Indexer precision** (learned float `q·k`, now **O(shortlist)** not O(corpus)): re-score the
  shortlist → the top-k the model expects.

This **kills both 1M bounds at once**: the **cost bound** (Indexer's O(N) float scan → cheap BDP
O(N) + float O(shortlist)); the **training bound** (BDP handles the >1M recall; the Indexer only ever
re-scores a shortlist that fits inside its ≤1M competence — it *never sees a corpus bigger than it
was trained on*). And it is **one retrieval hierarchy**: the engine's BDP is the outer recall stage,
DeepSeek's Indexer is the inner precision stage — the same coarse-to-fine that turns 32K into 25M,
now wrapping the model's native selector instead of a dense attention.

**Cadence (what keeps the one-readback rule intact):** both stages run on the same clock — every
wave, for every CSA layer, fully on-device. `two_stage_select_batched`
(`latent_moe/gallery/select.rs`) runs Stage 1 for the whole wave in one launch per kernel:
`bdp_recall_batched` (`latent_moe/gallery/recall.rs`, kernel `candle_kernels::simple::bdp::run_bdp_recall_batched`)
scores every session's resident sign index — read in place through a device pointer table, never
concatenated — and `topm_select_batched` keeps the top-M per session (`M = shortlist_m(top_k) = clamp(2·top_k, 64, 1024)`,
so 1024 at the checkpoint's `top_k` of 512). Stage 2 gathers the shortlist's scoring keys (tier-aware: in place when hot, from CPU RAM when
spilled), rescores the whole batch in one padded `bmm` + `indexer_score_reduce` + one batched argsort,
and returns the selected gids as device tensors that `comp_idx::build` expands for the decode kernel
(§G.4). Nothing in either stage reads back to the host; the per-token `to_vec1` + host sort of the
reference Indexer (`latent_moe/indexer.rs`) is exactly what this replaces (§2's −C syncs). A session
whose gallery holds no more than `M` entries skips Stage 1 and takes the whole gallery as its
shortlist, so a batch of short conversations pays no recall cost; the recall launch is paid only by
sessions whose corpus is wider than the shortlist, which is where the Indexer's O(N) float scan would
have been.

_Replaced design: this plan first ran BDP recall as asynchronous, per-turn shortlist maintenance off
the decode hot path (`run_batched_bdp_scan`, refreshing which entries sat in a hot tier), with only the
Indexer re-score per token. The code runs recall inside every wave instead: the gallery's sign index is
GPU-resident at any depth (§L), so the scan reads it in place with no readback, and the shortlist is
then a function of the current query rather than of the last maintenance pass; no separate
maintenance pass exists._
_Prefill takes the same recall in-regime (`batched_causal_select_device`, corpus ≤ `M`, where recall
degenerates to the exact full Indexer top-k); the out-of-regime prefill recall is per token and reads
back (hot-path open items)._

**Must be measured, not assumed:** BDP **recall** — does the sign-space top-M contain the Indexer's
float top-k? Sweep M vs recovered-fraction, **per layer**, on real traces (the
`provenance-experiment-findings` harness is the instrument). Shortlist size trades recall for Indexer
cost. Pure-BDP replacement (drop the Indexer) is possible but bets the model tolerates OOD selection;
the two-stage version does not require that bet.

_Measured (first real-trace sweep, `indexer_recall_sweep_real_traces`, 416-token generation, G=96
entries/CSA layer, probe k=8): recall@M is **moderate, not strong** at this depth — per-layer
recall@M=32 spans 0.00–1.00 (median ≈ 0.5), recall@M=64 spans 0.38–1.00. The relu + per-head gate
weights discard information plain sign-agreement can't see — exactly the precision loss anticipated
above. Consequences: (1) the two-stage structure stands (any M-superset is valid; the Indexer
re-ranks), but the shortlist must be sized generously and re-measured at depth — the step-6
long-context runs re-sweep at G in the tens of thousands, the regime that actually matters; (2) if
depth confirms weak recall, the recall kernel has headroom: gate-weight-aware agreement (weight each
head's popcount by its `w_h`) is a small kernel change. Machinery validated exactly: recall@G ≡ 1
per layer, two-stage ≡ full Indexer when the shortlist covers the corpus._

**Storage:** the compressed corpus is unbounded + per-layer (tens of GB at 1M), so it lives in a
tiered store. The provenance corpus's *tiering skeleton* (`StreamId` residency, fingerprint upload,
free-list pool, LRU + rebuild-from-warm) transfers, but its leaf is sign-bits; the compressed entries
are floats. So build a **`FloatGallery`** — a lifecycle like that skeleton's, **float leaves**
(`[G,512]` attended + `[G,128]` scoring) — with **BDP sign-signatures stored alongside** for the
recall scan. We reuse the corpus's *tiering* idea + add a *sign-index for recall*; we do **not** reuse its
BDP *selector* verbatim (it returns case-votes, not per-entry top-k — see §"Decisions").
_Built:_ `FloatGallery` (`latent_moe/gallery/mod.rs`) is a per-sequence store, not a sibling of
`GalleryArena`: it does not use the `StreamId` residency / LRU machinery. Its attended latent is held
as the int8+BF16 two-region cache (`deepseek_int8_hot_corpus.md`) rather than `[G,512]` floats; the
`[G,128]` scoring keys stay f32. The two-region cache and the keys spill together to CPU RAM past
`HOT_ENTRY_CAP` (8192 entries), and the sign/position index stays GPU-resident at any depth (§L).

## E. The glue phase — the seam, and where the compression merge lives

**What glue is (the seam problem).** On every projection, BDP reselects and **reorders** which past
turns/sections sit in the slot. Sealed KV Arc-clones for free (immutable, position-relative via slice
`rope_base`). But the **inter-turn boundary markers** (`user_start` opening a turn, `assistant_end`
closing it, the `/no_think` switch) have hidden states **dominated by whatever causal prefix now
precedes them** — which changed under the reorder. So their KV is invalid after reassembly and must
be **re-prefilled** against the freshly-assembled order. That re-prefill is the **glue phase**: a
co-batched forward (the `[decode | prefill | glue]` wave) running a decode-derivative **`paged-glue`
kernel** that scatters recomputed marker KV into gap chunks reserved *in place* at their true logical
positions (`reserve_glue_gap_chunk`: `offset = 32 − n`, "full by construction", so
`rope_base == logical position`) and attends each marker **backward-unbounded + forward-windowed**
(`cpos ≤ row_pos + fwd_ahead`, the bridge into the following section). Sealed content is preserved;
only the reorder-dependent glue is recomputed. The codebase already calls the deferred version
"**ingest / compression gap-fill**" (`candle-conversation/src/scheduler/prefill/`).

**DECISION — DeepSeek glue is causal-only; drop the forward bridge.** The `fwd_ahead > 0` forward
window (a glue token peeking into the first `TURN_BRIDGE_FWD_AHEAD (16)` tokens of the turn it
introduces) is an asymmetric, semantically fuzzy special case whose quality effect is unmeasured. For
DeepSeek we set **`fwd_ahead ≡ 0`** — glue attends **backward-unbounded, strictly causal**. This is a
single-parameter change; the kernel
already treats `fwd_ahead==0` as pure causal, so nothing else moves. _Built:_ `BoundaryMarkers::causal_only_glue`
(`scheduler/projection_assembler/assembly.rs`), keyed on the dialect at construction, makes
`apply_segments_build` (`apply_build.rs`) reserve every glue island with `fwd_ahead = 0` instead of the
`glue_bridge_window` of `walk.rs`. Benefits: (a) removes the
forward "unknown"; (b) removes the dependency on the *following* turn being resident-in-place for the
bridge — glue needs only its backward (sealed-before + earlier-glue) context; (c) **cleaner
compression seam** — the boundary group's tokens are then projected under standard causal attention,
consistent with how every interior group was computed, so the §C fold has no asymmetric-context
caveat. Scope: the DeepSeek glue fork; the existing Qwen glue is left as-is unless we choose to drop
its bridge too.

**DECISION — thinking markers: DeepSeek always thinks, so emit no think/no-think markers.** This is
pure per-model **`Dialect`** config (`candle-transformers/src/models/dialect.rs`) — the main-engine
machinery is untouched; DeepSeek's dialect simply leaves the fields empty:
- **`no_think`** = the `/no_think` soft-switch text, emitted as a glue island on *suppressed*
  (prefilled, never-decoded) turns. `"/no_think\n"` for Qwen3/ChatML; **`""` for DeepSeek** → the
  `no_think` node tokenises to an empty run → **the `/no_think` glue island is empty, nothing is
  emitted.** That is the flag: an empty dialect `no_think` suppresses the marker *and* its glue with
  zero code change.
- **`think_block`** (`<think>`) is **no longer force-prefilled** — a thinking model emits its own
  `<think>` as its first *decoded* token, so for DeepSeek it is just part of the normally-decoded,
  normally-sealed assistant turn. The field is kept only as a BDP structural-noise seed (set it to
  DeepSeek's `<think>` string).
- **`no_think_block`** (the closed `<think>\n\n</think>` block) is descriptive-only / BDP-seed, never
  prefilled → **`""` for DeepSeek** (it never runs no-think).

Net effect on the glue set: DeepSeek drops the `/no_think` island entirely; only the **turn-framing
boundary glue** (`user_start`/`assistant_end`) remains as the seam (§E), and even that is now
causal-only. Implementation: add a DeepSeek `DialectType` (or reuse one) with `no_think=""`,
`no_think_block=""`, `think_block="<think>…"`, and the model's own role markers — no change to the
`no_think` node / glue machinery, which stays for Qwen3.

_Built:_ `DialectType::DeepSeek` + `Dialect::deepseek()` (`candle-transformers/src/models/dialect.rs`); pure data (Llama2/3 already ship the empty no-think fields).

**The identical problem exists for the compressed corpus — and it is *why* the merge belongs here.**

> **Status — Not built; plan of record.** Everything from here to the end of §E (the compression-merge
> descriptor on `GapFillPlan`, the finalized entry's reserved gap, the fold inside the glue kernel, and
> the wave fire) is the designed compressed-corpus seam. What is built is the dense seam only: causal-only
> glue and the glue scatter (§G.6). For persistence the turn-seal design supersedes it: the turn seal
> closes the partial group into an ordinary corpus entry, so no open `(m,l,acc)` crosses a turn
> boundary and every group is turn-local (`deepseek_turn_seal_persistence.md`, Artifacts B and C).
> That design stores the closed entry as invariant, whereas the argument below holds that a group
> straddling a reprojection seam is reorder-dependent; the tension is an open item (end of this
> document).

A compressed entry is `Compressor(x_t…)` — a pool of the group's tokens' hidden states `x`, and `x`
is **prefix-dependent** (it came from attention over the prefix). So:
- **Compressed groups wholly inside a sealed turn pair** → treated **invariant** (Arc-cloned, like
  sealed KV). This includes groups that span the turn's own **intra-turn** glue
  (`user_end`/`assistant_start`, `<think>`), because that glue is **left embedded in the turn's KV +
  substrate** (content-dominated, never regenerated). So these groups are **continuous and inserted
  as-is.**
- **Only the group that STRADDLES a reprojection slice/recombine point** (an **inter-turn** seam,
  where `user_start`/`assistant_end` glue regenerates) → **reorder-dependent, exactly like the
  boundary markers.** Its tokens' `x` changes when the prefix reorders, so its compressed entry is
  invalid after reassembly and **must be regenerated, not restored.**

**Scope optimization (leave intra-turn glue embedded).** The regeneration set is *not* every
group boundary — it is exactly the handful of **slice/recombine points** the reprojection cuts
between selected turns, the same points where inter-turn glue is already re-rendered. Everything
inside a turn pair (content + intra-turn glue) stays baked in the sealed KV/substrate, so its
compression groups are **maximally continuous and insert as-is** with no fold. This mirrors the
existing intra-turn(baked) / inter-turn(regenerated) marker split — the compression-merge scope
rides on top of it for free: `merge only where glue regenerates`.

This **corrects §C**: the monoid LSE fold is not a pure *persistence-time* arithmetic replay — on a
**reassembly** (reorder) the boundary group must be **re-folded against the new prefix**, and the
boundary tokens' fresh compressor projections come from the **glue re-prefill that is already
recomputing them**. So the fold **runs in the glue phase**. (On a plain resume with *no* reorder it
degenerates to the pure §C replay — same LSE operation, no re-prefill needed. So §C's monoid is still
the merge *operator*; §E is *where and when* it fires when the prefix changed.)

**One seam, done once, for both.** At the start of a turn the glue phase recombines, at the same
boundary:
1. the **dense seam** — re-prefill the boundary marker KV (existing behavior), and
2. the **compressed seam** — fold the last turn's persisted **partial tail `(m,l,acc)`** with the
   boundary tokens' freshly-recomputed compressor contributions (§C LSE), finalize `acc/l` →
   RMSNorm, and write the completed compressed entry into the corpus via a reserved gap.

Both write into in-place gaps at true logical positions, so the compressed-corpus seam is coherent
with the dense seam — the "excellent seam between the two."

**Insertion — all at the existing glue hooks (no new pipeline):**
- **Assembly-time** (`scheduler/projection_assembler/apply_build.rs::apply_segments_build` / `SegmentWalker`,
  `reserve_glue_island` / `glue_bridge_window`) — the one point that sees the reassembled adjacency:
  attach a **compression-merge descriptor** to the `GapFillPlan` alongside `glue_write_slice`/
  `fwd_ahead` (which boundary group, its persisted partial `(m,l,acc)`, and the boundary tokens that
  complete it).
- **Gap reservation** (`reserve_glue_gap_chunk` / `reserve_glue_gap`) — reserve the finalized
  compressed entry's slot the same full-by-construction way (preserving `rope_base == logical pos`,
  which the `apply_segments_build` convention assert enforces).
- **Descriptor staging** (`PendingGlue` / `GlueMeta`) — a per-boundary merge channel threaded flat to
  the kernel; zero new plumbing.
- **Kernel** (the DeepSeek **fork** of `paged_glue_kernel.cuh`): during the boundary re-prefill, run
  the compressor on the boundary tokens, fold with the incoming `(m,l,acc)` (LSE), finalize, scatter
  the compressed entry into its gap — piggybacking the kernel's dequant-once stream.
- **Wave fire** (`fire_gap_fill_batch` / the `[decode|prefill|glue]` wave) — co-batch the compression
  merge in the same launch as the glue, so it amortizes one forward.

**Consequence for persistence (ties back to §C; as designed, Not built — the turn-seal design closes the
partial group at seal instead):** you persist only the small trailing partial
`(m,l,acc)` per boundary group; you do **not** persist a "finalized" boundary entry, because it is
reorder-dependent and gets regenerated at the next reassembly. Complete interior groups persist as
invariant entries. The seam is never stored "baked" — it is always re-folded in glue against the
current order, exactly as the boundary markers are.

**Note:** the glue kernel must be **forked for DeepSeek** (single-latent K≡V + the compressor fold),
same as the decode/prefill forks — a `paged-latent` glue variant sharing the fork's substrate (built as the glue scatter only; see §G.6).
(The stale `col_actual_pos` doc-comment in `paged-glue/api.rs` is gone; the live signature
derives position from `slice_rope`.)

## F. Embed the static system-prompt glue too (same principle, applied to the prompt)

The system prompt is a **`SectionTree`** — a **bounded** decision tree (`∏ option_count` variants
over its selector `dims`, a mixed-radix cross-product enumerable at build time). Its sealed sections
(`TreeOption.variants`) and collection members are **pre-sealed per ancestor-branch and Arc-injected
by GID reference** — the shared static prefix, reused across every projection target/layer, cached
hot/warm/cold in the substrate. A selector *switch* just picks a different pre-sealed variant; it
never re-prefills the nodes below.

**But `TreeGlue` is the one part not baked.** Every structural marker in the tree is emitted
`ProjectionSegment::Generated` (live-prefilled via a gap-fill forward) on **every** projection —
even glue that sits between two purely-static sealed nodes (`candle-conversation/src/projection/project/emit.rs`;
`assemble_pieces` routes it into a `Glue` island → `reserve_glue_island` → gap-fill). Only the
`options`/collection-member variants are baked.

**Fix — classify tree glue into static-interior vs seam** (build-time, from node adjacency):
- **Static-interior glue** (between sealed nodes, no adjacent collection) → **bake it**: give it a
  `Vec<TreeVariant>`, one sealed per ancestor-branch (its prefix is the *same* bounded cross-product
  as the sections around it), and emit **`Sealed`** (Arc-injected) instead of `Generated`. Nodes
  below fold it into their `in_tree_prefix`. Still `∏ option_count` variants — **no explosion**. It
  joins the shared static prefix reused across all conversations/layers.
- **Seam glue** (the `<tools>`/`</tools>` markers wrapping a collection, and the collection's
  `member_glue` between selected members) → **stays `Generated`/live.** Its attention prefix depends
  on the belief-selected member subset (up to `2^N`, non-enumerable), so it cannot be baked. But
  there are only **O(#collection nodes)** such seams — a handful, one per `tools`-style block — **not
  per-permutation.**

Result: per-projection gap-fill fires only for the few **tree↔collection seams**; every other
structural marker in the system prompt drops in as-is with the Arc-injected sealed KV. This is the
exact system-prompt analogue of the turn-pair rule (§E): **embed static glue, regenerate only at the
dynamic seams** — and it stacks with DeepSeek being causal-only (§E) and carrying no thinking markers
(§E), so the system-prompt glue work per projection collapses to just the collection seams.

**Why collections themselves can't be baked (the permutation wall you named):** a collection's
surviving subset is one of up to `2^N` combinations that shift turn-to-turn with belief scores; the
codebase deliberately keeps collection members **out of the prefix chain**
(`SystemPromptSchema::is_collection_member`) so their variance never cascades into downstream sealed
KV. A `SectionTree` is cacheable precisely because its dims are a **finite enumerable radix set**;
its design *contains* the combinatorial collection inside a **prefix-transparent** node so the
variance can't leak into the sealed nodes below.

**Touch-points + caveat.** Add a build-time static-interior/seam flag on `TreeGlue`; seal
static-interior glue per branch (the build-time cross-product sealing AND the runtime
`add_section_to_collection` per-branch allocation, `candle-conversation/src/projection/builder/sections.rs`, must stay in lockstep); emit
`Sealed` for it in the tree arm of `emit_system_prompt_items` (`candle-conversation/src/projection/project/emit.rs`); keep seam
glue on the `Generated` path (`push_member_glue`). **Caveat:** the new sealed glue ids must be
counted by the `pack`/`ancestors` accounting and the `all_section_ids`/`is_collection_member` walks,
and nodes-below prefixes shift — so the two sealing sites move together. This is a **shared-engine**
improvement (it helps Qwen too), gated behind the same dialect/config; it is not DeepSeek-specific,
but DeepSeek benefits from it directly.

_Prior art: EXTEND — reuse the per-branch seal + `TreeVariant` (`projection/schema/system_prompt.rs`, `projection/builder/sections.rs`, `TreeOption.variants`); give `TreeGlue` a `variants` vec routed through it. A sealed glue drops prefix-transparency (the intended static-interior semantic) — a new node mode over existing seal/inject primitives, not a rewrite._
_Status: **Not built; plan of record.** `TreeGlue` is still a live-prefilled marker that allocates no sealed variants and is prefix-transparent (`projection/schema/system_prompt.rs`); `variants` exists on `TreeOption` and collection members only._

---

# Part II — Implementation plan

## 1. Weight preparation: offline KO pack for the big weights, requantize at load for the small ones

**Built.** The weights reach the engine already in their int8-KO form. `prepare_ko_gguf`
(`candle-core/src/quantized/prepare.rs`) rewrites the merged GGUF offline into the pack the engine opens:
the routed experts become `MXFP4_KO` (an exact 4-bit byte-reorder), and every other KO-tileable matmul
weight — `Q8_0` attention, shared-expert and dense weights, and the BF16/F16 float projections
(compressors, indexer, router, mHC, head) — becomes its KO twin. `qlinear_int8` (`latent_moe/loader.rs`)
wraps an already-KO tensor directly (`QLinear::from_int8` over the byte-copied `QTensor`), so those weights
see no dequantize and no requantize at load. `qtensor_from_ggml` (`candle-core/src/quantized/ggml_file.rs`)
has no repack arm; the GPU repack primitive is `QCudaStorage::repack_ko`
(`candle-core/src/quantized/cuda/matmul_methods.rs`), reached through `QMatMul::repack_for_optimization`.

**What is requantized at load.** `qlinear_int8` repacks on the device whatever the pack left un-KO:
- **A float matmul weight** (a pack built without the float repack, or a weight the pack could not
  tile): dequantized to F32, quantized to `Q8_0`, then repacked to the KO twin
  (`repack_for_optimization`). A shape the KO tiling cannot take (`nrows % 8`, `ncols % 128`) falls back
  to native-width dense.
- **A quantized weight that is not yet a KO twin**: repacked directly with `repack_for_optimization`,
  falling back to the dequantizing `Quant` path when its shape does not tile.

`load_wo_a_groups` always requantizes the grouped output projection: `prepare_ko_gguf` leaves
`attn_output_a` as `Q8_0` (a per-group batched matmul has no single 2-D KO form), so the loader
dequantizes it once per layer, quantizes each of the 8 groups to `Q8_0`, and repacks each to its own KO
twin. The F32 materialization is a per-layer transient of about one weight, freed after the requant.
Non-matmul constants (`ape`, norm scales) are widened to F32 once at load so the compressor's per-call
casts are no-ops (`deepseek_hot_path_invariants.md`, Invariant 1).

_Replaced design: this plan decided DeepSeek is offline-repack only, with no GPU repack at load, because
a per-tensor dequant → requant transient made the CUDA pool retain freed buffers and inflated resident
memory to 11.2 GB. The pack keeps that rule for the big weights. The code does not hold it absolutely:
the output projection is requantized at load, and any weight the pack left un-KO takes the load-time
repack, each a one-weight transient. Building the general GPU-repack path into `qtensor_from_ggml` (so a
standard `Q8_0` GGUF would load with no offline step) was not done._

---

## 2. Drive host round-trips to zero (audit result)

Measured host readbacks per decode token ≈ **N + C + 1** (N = layers ≈ 43, C = CSA layers ≈ 20 →
~64 syncs/token). Every one except the sampler is eliminable, and all fold into the batched refactor:

| Op | Before | Fix |
|---|---|---|
| **MoE route dispatch** (`engine.rs` `to_vec2` + host counting-sort, ×N) | GPU→CPU readback of route indices then host sort | **DONE — −N syncs.** The live MoE dispatch (`docs/moe_live_dispatch_design.md`): `ExpertCache::forward_routed` runs `moe_bucketize` over a live expert table and the grouped GEMMs at once; the routing summary reaches the host through a mapped ring nothing on the device waits for. |
| **Indexer top-k** (reference `latent_moe/indexer.rs` `to_vec1` + host sort, ×C) | readback + host partial sort | **DONE — −C syncs.** The wave selects on-device (`two_stage_select_batched`, `latent_moe/gallery/select.rs`) and returns a **device index tensor**; the host `to_vec1` remains only in the reference Indexer and the out-of-regime prefill recall. Prefill's `build_mask` (`attention.rs`) does the same top-k on-device in the reference forward (`arg_sort_last_dim` + `narrow` + `scatter_add`). |
| **KV gather** (reference `attention.rs` `Vec<Tensor>` + `stack`, ×N) + window ring `remove(0)` | host-orchestrated per-step gather | **DONE** — KV lives in arenas and the attention kernel reads it (§3–5). |
| **Sinkhorn** | ✅ already fused (shipped) | one kernel launch |
| **Sampler argmax→`to_scalar`** | 1/token | **UNAVOIDABLE** — the autoregressive sync point. |
| Embedding host lookup | 1/token, tiny | intentional (embed in RAM); not a readback. |

**Target: exactly 1 unavoidable readback per token** (the sampler).

---

## 3–9. The batched/paged hybrid attention — the big piece

### The two kinds of per-conversation state (and their correct homes)

DeepSeek decode keeps two buffers, both naive host `Vec<Tensor>` in the reference
`IncrementalAttention` (`latent_moe/attention.rs`); the batched engine gives each its own home:

1. **Linear sliding-window buffer** — the last `window_size` raw KV vectors (K≡V, one 512-d latent
   per token). Grows, then rings. **→ Arena KV cache**, exactly like the normal engine:
   `ChunkedKvBacking` per layer (shared pool via `new_layer`, `set_single_latent(true)`), one **slot per
   sequence**, append per token, seal every 32 tokens in the fixed two-region window format
   (§H — the nope dims `[0,448)` FP8 E4M3, the 64 rope dims BF16; no adaptive C-level, since the C0–C9 candidate
   tables assume per-head separate K/V and do not apply to the single latent). DeepSeek is
   single-latent-KV → `n_kv_head
   = 1`, `head_dim = 512`, which splits into **16 bands of 32 dims** (`D512_R64_B16`, `latent_moe/geometry.rs`;
   14 nope bands + 2 rope bands, one m16n8k32 tile per band). The sliding-window bound = a bounded slot
   (`evict_window_front` frees chunks that left the window → recycle to the pool).

2. **Stateful compressed-entry corpus** — the pair `[G,512]` attended + `[G,128]` scoring, growing
   one row per completed group, attended via a **top-k selected subset** (§D). **→ a
   `FloatGallery`** (Part I §D), **plus BDP sign-signatures stored alongside** for the recall scan.
   Selection is **two-stage**: BDP recall in the Indexer's sign space → Indexer float precision on the
   shortlist. _As built_, the gallery is a per-sequence store appended once per wave (`append_batch_all`)
   and spilled by access pattern (§L); it does not use the provenance corpus's `StreamId`-keyed
   residency, fingerprint-gated upload, LRU or rebuild-from-warm machinery that the plan modelled it on.
   Its persisted form is the closed-corpus `CorpusSnapshot` of the turn-seal design, not the
   position-free monoid form of §C. We reuse the corpus's *sign-scan* idea, NOT its case-vote *selector*.

   _Prior art: the provenance `GalleryArena` tiering skeleton (free-list pool, StreamId residency, LRU, fingerprint upload; `candle-conversation/src/provenance/gallery_arena/`) is the model for the float store; only its leaves are sign-bit, and the float warm tier is new (`FloatGallery`, `latent_moe/gallery/`). Two-stage recall→rescore = NOVEL composition of existing halves (the BDP scan, `candle-conversation/src/provenance/gallery_arena/scan_plan.rs` + `candle-kernels/src/provenance/`, and the Indexer top-k, `latent_moe/indexer.rs`); no pluggable selector interface exists._

### The attention math, and how it splits (your point 9 — and it's the clean win)

The final softmax normalizes over `[window ‖ selected-compressed]` **jointly**, with per-head
learned **sinks** (a virtual zero-value key adding to each denominator). This decomposes exactly onto
the **split-KV combine** the paged kernels already have: compute two partial attentions, each
emitting `(Σw·V, running-max m, denom l)`, and merge with the existing **log-sum-exp combine
kernel**. So:

- **Window attention** = a paged-decode-style kernel over the arena KV: sequential slice-scan +
  **sliding-window bound** + **per-head sink**, single-latent K≡V.
- **Compressed attention** = a second kernel over the staged compressed entries: an
  **index-driven walk** over the indexer's top-k device index list, single-latent K≡V.
- **Combine** = the existing split-KV LSE combine → identical output to today's joint softmax.

This is the split you hoped for: **two attention functions sharing the combine**, not one monolith.
The window function is close to the stock paged kernel; only the compressed function is genuinely new.

### Fork vs flag (your points 6 & 7)

**A fork is required** — and there's precedent (`paged-glue/` is already a decode-derivative fork
with its own archive group). But it's a *thin* fork: the entire quantization/compute substrate is
**orthogonal to attention control flow and transfers verbatim**, which is what gets you "pal_map
compression + int8-MMU compatible + already tuned" for free:

- **Inherited unchanged:** `ArenaAccessor` + the per-format dequant-in-kernel
  (`dequant_element_inline`, reached through `load_band_elem`), `mma_int8_m16n8k32`
  wrappers, the `SlotHeader`/`TokenSlice` 32-token paging + on-device `len` commit, the split-KV
  combine, and the launcher/grid scaffolding. (The `pal_map` per-head palette routing is not used: the
  latent kernels read an identity band layout, dim `d` → band `d/SUB`; and the INT8 read-through MMU
  is not used either, since K≡V is loaded once and re-quantized for QK.)
- **Free flags (no SMEM cost):** per-head **sinks** (fold into the `(m,l)` init), **sliding-window**
  bound (clamp the tile range).
- **What forces the fork (not flaggable):**
  1. **Single-latent K≡V** — the stock kernel assumes *separate* K and V arenas per head with the
     `SUB_HEAD_DIM==32` MMA geometry; DeepSeek stores one latent used as both K and V.
  2. **Top-k selected subset** — the stock tile-walk is a monotonic sequential slice-scan; a
     selected subset needs an **index-driven walk** over a GID list passed as a new kernel param.
  3. **Partial-range RoPE** — nope/rope head-dim split vs the stock full-vector RoPE.

SMEM is already at the wall (hd256 forced single-stage; prefill has a hard 25.6 KB arena assert), so
bolting the index-walk + latent-KV onto the production kernels behind flags would be a net loss —
a clean fork is correct.

### Batched engine (your point 3)

The attention kernels are inherently batched (grid.x = active slots; each block reads its own
`SlotHeader` from GPU memory, so ragged-depth sessions co-batch with no host raggedness). To use
them, DeepSeek joins the batched engine rather than the single-session reference. _Built as_
`BatchedEngine` (`latent_moe/wave/`), a `ManagedBatchedModel` directly rather than a
`BatchedModelCore` + `BatchedAttentionLayer` pair (see §K step 5): the scheduler binds it as
`Box<dyn ManagedBatchedModel>`, so the mHC loop stays private to the wave. The MoE side uses the batched,
GPU-native dispatch (`ExpertCache::forward_routed` + `moe_bucketize`, `docs/moe_live_dispatch_design.md`).

---

## Decisions (locked)
- **§1 repack policy:** the big weights are **offline-repacked** (`prepare_ko_gguf`) and byte-copied at
  load; `qtensor_from_ggml` carries no GPU-repack arm. The code additionally requantizes the grouped
  output projection and any weight the pack left un-KO at load (§1, "Replaced design").
- **Sequencing:** **Build toward the batched core directly.** Start with arena-KV integration + the
  forked decode kernel; the sync-elimination fixes land inside the batched core, not on the
  throwaway single-session prototype. The reference forward (`latent_moe/streaming.rs`,
  `transformer.rs`, `attention.rs`) is kept as the **numeric golden reference** to validate the
  kernel against; `latent_moe::Engine` (`engine.rs`) is the resident-weight engine the batched wave wraps.
- **Compressed-entry store + selection (§C, §D):** a **`FloatGallery`** holding the attended latent
  (as built: the int8+BF16 two-region cache, not `[G,512]` floats) and `[G,128]` f32 scoring keys, plus
  **BDP sign-signatures for recall**. Selection is **two-stage: BDP recall in the Indexer's sign space → Indexer float
  precision on the shortlist** — this removes both 1M bounds (cost + training) and unifies the
  engine's BDP (outer recall) with DeepSeek's Indexer (inner precision) into one hierarchy. We do
  **not** reuse the BDP *case-vote selector* (it returns label votes, not per-entry top-k). Persist
  position-free (pre-RoPE window ring + the corpus pair with the partial group closed at seal, per
  `deepseek_turn_seal_persistence.md`); RoPE + position live in the kernel. **To validate:** BDP recall (sign top-M ⊇ Indexer top-k),
  swept per layer.
- **Latent KV:** confirmed — one **512-d latent used as both K and V** (K≡V, `n_kv_head=1`),
  split into 16 bands of **32-d** each (`D512_R64_B16`: 14 nope bands + 2 rope bands), one m16n8k32 tile per
  band — the stock band width, which is why none of the §G.2 widening blockers applied to the built fork.
- **First kernel:** **full-hybrid decode in one shot** (window + compressed top-k + sink), developed
  against a standalone correctness test vs `attention.rs::sink_attend` before wiring live data.

## Build order (revised)
1. **`paged-latent/` decode kernel** (the long pole; the plan called the directory `paged-deepseek/`):
   fork `int8_decode_kernel.cuh`, single-latent
   K≡V `KvHead` variant, hybrid loop (sequential window + index-driven compressed top-k), per-head
   sink, windowed RoPE, reusing arena_table/convert/mma/slot_types + split-KV combine. Rust op
   wrapper mirrors `prefill_utils/mod.rs`. Develop against a **standalone test** with synthetic arena
   KV + selection, checked vs the CPU reference. _Built:_ `candle-kernels/src/paged-latent/`
   (`latent_decode_kernel.cuh`, `latent_common.cuh`), wrapper `latent_moe/paged/decode.rs`.
2. **Arena-KV window integration** — `ChunkedKvBacking` per layer, single-latent 512-d/16-band
   layout, slot per conversation. _Built_ (`BatchedEngine::create_batched_session`).
   _Prior art: REUSE (zero new cache code) — `KvCache::set_chunked_backing`, `chunked_write_kv` (`candle-nn/src/kv_cache/cache/kv_cache_pair.rs`) via `BatchedInferenceSession`._
3. **`FloatGallery` + two-stage selection (§C, §D)** — the tiered corpus store; BDP sign-index for
   recall; Indexer float re-score on the shortlist. _Built_ (`latent_moe/gallery/`). Persistence is
   position-free (RoPE/position in the kernel) and closes the partial group at seal rather than
   folding it across the turn boundary via LSE (`deepseek_turn_seal_persistence.md`). BDP recall
   (sign top-M ⊇ Indexer top-k) was swept per layer (§D, measured).
4. **`paged-latent/` prefill kernel** — one shot. _Built:_ `latent_prefill_kernel.cuh`,
   `latent_moe/paged/prefill.rs` (`deepseek_prefill_tensorcore_pv.md`).
5. **`paged-latent/` GLUE kernel + compression-seam merge (§E)** — fork `paged_glue_kernel.cuh`
   for single-latent K≡V, **causal-only** (`fwd_ahead ≡ 0` via `glue_bridge_window → 0`, so the fork
   drops the forward-window path entirely), and add the boundary compressed-group fold: attach a
   compression-merge descriptor on the `GapFillPlan` (`scheduler/projection_assembler/apply.rs`), reserve the
   finalized entry's gap, thread it via `PendingGlue`/`GlueMeta`, and in the forked glue kernel run
   the compressor on the boundary tokens + LSE-fold with the persisted `(m,l,acc)` + scatter the
   entry. Co-batched in the `[decode|prefill|glue]` wave. _Status:_ the causal-only glue (`causal_only_glue`)
   and the glue scatter into reserved gaps (`latent_glue_scatter_kernel`, `paged_latent_glue_scatter` in
   `latent_moe/paged/glue.rs`, driven from the `sweep_wave.rs` glue islands) are built. **Not built:** the
   compression-seam merge (the compression-merge descriptor on `GapFillPlan`, the finalized entry's gap, the
   fold in the glue kernel) — plan of record. For persistence the turn-seal design supersedes it: it
   closes the partial group at seal instead (`deepseek_turn_seal_persistence.md`, Artifact B), and
   `GroupPartial` stays reference-only algebra. (The stale `col_actual_pos` doc-comment in
   `paged-glue/api.rs` is gone.)
6. **DeepSeek in the batched engine** — assemble the batched engine. _Built as_ `BatchedEngine`
   (`latent_moe/wave/`), a `ManagedBatchedModel` directly (§K step 5), not a `BatchedModelCore` pair.
   _Replaced design: the plan composed the model from `BatchedModelCore` + `BatchedAttentionLayer` and
   extracted the attention, layer-body and session-KV seams as defaulted trait methods
   (`deepseek_v4_flash.md` §6.4). The code implements `ManagedBatchedModel` directly
   (`latent_moe/wave/managed.rs`) because the wave owns the mHC loop, the attention kernel and the session
   KV creation, so no seam in the Qwen layer traits was needed and no existing model was touched._
   _Prior art: `BatchedModelCore` (`batched_model/model_core.rs`) + `BatchedAttentionLayer` (`batched_layer/mod.rs`); `quantized_qwen3_moe/model.rs` (Qwen3) is the template for those traits._

---

# Part III — `paged-latent` kernel design (the plan called it `paged-deepseek`)

Grounded in the measured budgets of the stock INT8 kernels (48 KiB decode static cap; 25.6 KB
prefill union arena at 4 blocks/SM; 64-reg `__launch_bounds__` → 67% occupancy on Ada; `-maxrregcount`
96 decode/glue, 128 prefill; `mma_int8_m16n8k32` M=16/N=8/K=32; split-KV "~2 waves at 3 blocks/SM").
Shape assumptions: **HEAD_DIM=512, K≡V single latent, `n_kv_head=1` (MQA), `H` query heads, per-query
attended keys `K ≈ window_size + index_topk ≈ 640`** (bounded — the O(1) budget).

## G.1 Reused verbatim (the substrate — the reason a fork is cheap)
`arena_table.cuh` (`ArenaFormat`, `ArenaAccessor`), `convert/convert_all.cuh`
(`dequant_element_inline`), `mma/mma_wrappers.cuh`
(`mma_int8_m16n8k32`), `paged-decode/slot_types.cuh` (`SlotHeader`/`TokenSlice`/`KvHead`, on-device
`len` commit), `fast_exp` (base-2 online softmax), the split-KV **combine** kernels, the persistent
partial pool, and the launcher grid/split heuristics. This buys the per-format dequant + int8 MMA +
already-tuned scaffolding for free.

_Prior art: int8-KO forward + MoE dispatch reused verbatim (`QMatMul::forward_via_int8`; `ExpertCache`/`moe_bucketize` in `candle-transformers/src/models/expert_lre/`). Partial-range RoPE + per-head sinks existed HOST-side (`attention.rs` `rope_last`, `sink_attend`) and are now kernel work in `paged-latent/` — no stock paged kernel has a nope/rope window or a sink scalar (the `Q4_KS`/`Q8_KS` "attention-sink formats" are an unrelated block-quant naming collision)._

## G.2 The four structural blockers at HEAD_DIM=512 / SUB=128 (the plan's constants; not met by the built fork)
_Built geometry: 16 bands of SUB=32 (`D512_R64_B16`), so blockers 2-4 below do not arise (a band is one
m16n8k32 step, the rank pack stays 6-bit, `PalIter` is not used). Blocker 1 was met by templating the
kernels on `<HEAD_DIM, ROPE_DIM, NPAL>` (`geometry_ok` in `latent_common.cuh`). The analysis stays as the
record of the SUB=128 design._
Hard (compile-fail or overflow), not tuning:
1. `static_assert(VEC <= 8, "HEAD_DIM <= 256")` (stock `paged-decode/int8_decode_kernel/`) → VEC=16 at HD=512. The
   fork templates `VEC` up to 16 (or head-dim-tiles), auditing every `float regs[VEC]`.
2. `static_assert(SUB >= 16 && SUB <= 64)` prefill rank pack `(palette<<6)|rank` — SUB=128 rank
   reaches 127 → needs **7 bits**. Repack `(palette<<7)|rank` (u16 table) OR tile the palette to 32.
3. `static_assert(SUB_HEAD_DIM == 32)` batched-M MMA — SUB=128 = **4× m16n8k32 K-steps** (K=32 each,
   accumulate the 4 into one C). The tensor-core math is unchanged; only the fragment loop grows ×4.
4. `PalIter::scatter` is `uint8_t[VEC]` (stock `pal_iter.cuh`) — index `3*128+127=511` overflows. Widen
   to `uint16_t`.
Plus: the 25.6 KB **prefill arena only closes at HD=128** (§G.5).

## G.3 The K≡V single-latent leverage (the design's spine)
K and V are the **same** (partially-roped) 512-d latent. Per key: **load once → RoPE once
(partial nope‖rope) → requant int8 for QK → reuse the SAME staged FP latent for the PV accumulate.**
This halves KV memory traffic vs the stock separate-K/V (which cp.async-loads K then V again), and
collapses two smem staging regions into one — the headroom that makes HD=512 fit. (Exactly the
`skt`-reuse the bmma PV pass and the glue dequant-once already do.)

## G.4 Decode kernel — grid, SMEM, occupancy
**Grid** = `dim3(num_slots, head_tiles, num_splits)`; `head_tiles = ceil(H / HEADS_PER_BLOCK)`,
`HEADS_PER_BLOCK = 16` (one MMA M-tile). Block = `dim3(256)` = 8 warps, owning
`(slot, 16-head M-tile, KV-split)`; it reads the slot's bounded KV (window ∪ selected-compressed),
redundant across head-tiles but **L2-resident** (~640×512×1 B ≈ 320 KB/slot). Split-KV over total `K`
reuses the "~2 waves at 3 blocks/SM" factor; the stock LSE combine merges. (For small `H` where
`head_tiles==1` this degenerates to the batched-M layout.)

**SMEM (per block, single-stage; K≡V halves the need for double-buffer):**
```
Q-tile int8   [16][512]      =  8192 B   (this M-tile's heads, quantized once)
scaleQ        [16][NPAL=16] f32 = 1024 B
latent FP     [8][512] T     =  8192 B   (8-key tile; RoPE + PV reuse — the K=V share)
latent int8   [8][512+16]    =  4224 B   (requant for QK, padded for ldmatrix)
scaleK        [8][NPAL] f32  =   512 B
scores        [NPAL][16][8] f32 = 2048 B  (per-band partials, summed after the band loop)
                              ---------
                    total  ~= 23.7 KB  -> fits 48 KiB; <=25.5 KB => 4 blocks/SM (67%)
```
**out accumulator** `out_reg[16 heads × 512]` = 8192 floats / 256 threads = **32 F32/thread** —
identical to the prefill dim-half `o_acc` budget that already closes at 64 regs. Target
`__launch_bounds__(256, 4)` → 64 regs → **67% occupancy**, matching stock decode. (Optional
double-buffer of the 8-key latent = +8 KB → 3 blocks/SM; skip it — occupancy hides the single load.)

**QK:** M=16 heads, N=8 keys, K=512 = **16 bands × 1 k-step** of `mma_int8_m16n8k32`; scaled-acc
`acc += c · scaleQ[h][p] · scaleK[key][p]`. **PV:** FP `fmaf` over the reused staged latent.
**Sink:** fold per head at the end — `m'=max(m,sink[h]); l = l·e^{m−m'} + e^{sink−m'}`.
**RoPE:** read from a **factored cos/sin table** (`rope_lookup`, `latent_common.cuh`) — neither the
flat position-indexed `rope_cs` table (`rope_cs_at`, stock `paged-decode/decode_helpers.cuh`; hundreds of MB growing with N,
§L) nor per-key in-kernel trig (f64 runs at 1/64 rate on consumer Blackwell, and every key needs
`rope_head_dim/2` angles per tile). The position splits at bit 10 — `pos = hi·2¹⁰ + lo` — and the
angle-addition identity `sin θ = s_hi c_lo + c_hi s_lo`, `cos θ = c_hi c_lo − s_hi s_lo` recombines
two tiny blocks: (sin, cos) of `(hi·2¹⁰)·f` and of `lo·f`, `(2048+1024)×NF` float2 ≈ **768 KB per
frequency set** — L2-resident, covering every position below 2M (context hard-cap 1M) with size
independent of N. The table is built **once per frequency set at model load**
(`latent_rope_table_kernel` → `build_rope_table`) using the fork's exact trig primitives: the angle
`pos·freq` reduced to quadrant + residual **in f64** (an f32 product is unusable at depth:
ulp(10⁶ rad) ≈ 0.06 rad, and `__sincosf` degrades outside the principal range), sin/cos from
plain-arithmetic minimax polynomials (`rope_angle`/`ds_sincos`, `_rn` intrinsics so the compiler
cannot contract them). The runtime combination is 2 float2 loads + 6 exact-rounded f32 ops per
(key, pair) — accurate at any position AND reproduced bit-for-bit by the CPU mirror oracle
(`table_sincos`), gated by `rope_table_device_matches_mirror` + the bit-exact mirror suite.

**Hybrid loop (one online-softmax, two key sources):**
- **Window pass** — the stock gap-aware sequential slice-scan over the slot's window chunks, bounded
  to the last `window_size` (a `tile_lo` clamp), strictly causal (§E: no forward bridge).
- **Compressed pass** — an **index-driven walk** over the Indexer's top-k selected GIDs (device index
  tensor from the two-stage BDP-recall→Indexer-precision, §D), gathering each selected 512-d latent
  from the `FloatGallery`, into the *same* `(m_i, l_i, out_reg)`. The index tensor is produced
  **on-device each token**: BDP recall and the Indexer re-score both run inside the wave (§D cadence),
  with no readback between them and the kernel.
Both are key streams feeding one accumulator; the split-KV `num_splits` spans their union.

## G.5 Prefill kernel — per-query decode geometry over a settled slot
_Status: the wave absorbs prompts with the multi-query `paged_latent_prefill_raw` kernel (one launch per
layer across the whole prompt fleet; `deepseek_prefill_tensorcore_pv.md`, `deepseek_hot_path_invariants.md`
Inv 5). It attends each sequence's fresh new-token diagonal from a per-sequence `new_meta` slice,
fake-quantised to the writer chunk's float format, and is gated tolerance-based against per-token decode
(`prefill_rows_equal_decode_steps`, `wave_prefill_state_matches_decode_steps`: next-step argmax equality).
Speculative-verify blocks, which need decode numerics, run the decode kernel over one virtual slot per
position instead (`deepseek_v4_speculative_decode.md` §4.3). What follows is the analysis of why a
settled-slot prefill and per-token decode differ; the per-token mechanism it describes
(`build_decode_metadata_at` in `batched_inference/decode_metadata.rs`, `kernel_attn_decode_step` in
`latent_moe/kernel_attention.rs`) is the original prompt-absorption path, and the palette-tiled-arena plan it
replaced assumed the stock adaptive-format staging, which the fixed-format direct-load fork obviates._
The original implemented prefill was
the **decode step itself, run once per prompt token inside the wave**. The wave's real batching
win is the MoE (one grouped call per layer per wave, amortized over every row, with no routing
readback — `docs/moe_live_dispatch_design.md`); attention absorbs the prompt through `kernel_attn_decode_step` — the SAME launch the decode
rows use: in-kernel FP8 writer scatter, push→select→attend corpus order, auto split factor.
Mechanism: `build_decode_metadata_at(seqs, generation, offset_overrides)` pre-builds one header
snapshot per prompt token at wave entry (token `t` serialized at offset `base+t`, all layers;
non-prefill slots are frozen for the wave, so snapshot 0 serves the decode and glue rows). This is
**bit-identical to per-token stepping by construction** — same kernel, same launch geometry, same
accumulation order. The multi-query prefill kernel (`latent_prefill_kernel`; the plan called it `deepseek_prefill_kernel`) was the glue-row path (arbitrary per-query positions
over a settled slot) but it is **NOT the prompt-absorption path** — and the reason is a genuine
semantic fork, not a reassociation. The decode kernel **bf16-stages the current token's PV** (the
query's own key contributes to the value sum at bf16 precision), while a settled-slot prefill reads
every key — its own diagonal included — from the FP8 arena. On real bf16 activations the FP8
diagonal differs from decode's bf16 diagonal; early SWA layers weight self-attention heavily
(≈0.9), so FP8's ~12% mantissa error on the diagonal value shifts the layer output ~11%, which
flips a downstream CSA top-k selection — a discrete cliff, not smooth drift — and 43 layers compound
it into an argmax flip (measured: garbage output, `" The\n * GNU General Public License…"` instead
of `Paris`). **No single-launch batched prefill can bit-match per-token decode**, because decode
transitions each key from bf16 (diagonal at step _t_) to FP8 (window key at step _t+1_), while a
batched pass has one representation per key. The correct fast batched prefill is therefore a
**kernel change, not a host reshuffle**: give the prefill kernel a `[s, HEAD_DIM]` bf16 `diag_src`
and, when a window key's `key_pos == q_pos[qi]` (the diagonal), read it from `diag_src[qi]`
bf16-staged (int8-from-roped-f32 for QK, matching decode) instead of the arena FP8 — window keys
`[t-w, t-1]` still come from the arena. That reproduces the decode walk exactly and is gated by
`prefill_rows_equal_decode_steps` extended to compare against a per-token decode reference on
**real** (not fp8-exact synthetic) activations. The per-token path above was correct at ~5 tok/s, which
sufficed for the step-6 recall gate at multi-thousand-token depth. **Residual batched-float variance** (independent of the above): the
wave's row-parallel non-attention ops (mHC projections, MoE gate/experts) reduce in shape-dependent
order, so a multi-row wave's hidden states carry a few-ulp drift vs strict per-token stepping — the
same variance multi-session co-batched decode waves already carry by design. With attention
absorption order-exact (per-token), the residual is ≤1 fp8-ulp window drift and a ~2.7 max logit gap
with IDENTICAL argmax. The audit gate (`wave_prefill_state_matches_decode_steps`) therefore asserts
**next-step argmax equality** — the property the product depends on — not bitwise state equality.

## G.6 Glue-recombine kernel — attention seam + compression fold in one launch

_Status: **Not built** as a fused attention-seam-plus-fold kernel; plan of record. The built glue path is
the causal-only glue plus the scatter `latent_glue_scatter_kernel` (`paged_latent_glue_scatter`); the
compression fold below is superseded for persistence by the turn-seal design._

Fork `paged_glue_kernel.cuh` (decode-derivative, **causal-only** — `fwd_ahead≡0`, drop the
forward-window path), single-latent K≡V. Register-resident flash-state (glue is occupancy-bound); at
HD=512 the `q_reg`+`o_reg` per glue token is large, so **`GLUE_G_TILE=1–2`**, O distributed across
threads (32 F32/thread), glue runs fanned across `gridDim.z`.

**+ compression fold (§C/§E) — the LSE monoid operator is IMPLEMENTED host-side; the glue-kernel fold is NOT
built.** The turn-seal design closes the partial group at seal instead of persisting an open `(m,l,acc)`
(`deepseek_turn_seal_persistence.md`, Artifact B: `IncrementalCompressor::close`), so `GroupPartial` stays
reference-only algebra and the glue kernel (`latent_glue_scatter_kernel`) only scatters recomputed KV.
(`latent_moe/compressor/pool.rs::GroupPartial`: `identity` / `fold(scores,kvs)` / `merge` / `finalize`, proven by
`group_partial_seam_fold_matches_whole` — a group's pooling rows cut at every interior seam and
re-merged equal the single-shot softmax pool, and the identity law holds). The glue kernel transcribes
this same per-channel recurrence in-register. The glue forward already recomputes the boundary
tokens' hidden states `x`. Add a pass that runs the compressor projections (`wkv`/`wgate` →
per-channel `kv`, `s = score + ape[within-group offset]`) on those tokens and **LSE-folds them per
channel** with the incoming persisted partial `(m,l,acc)`:
```
per channel c:  m' = max(m, s_c);  l = l*e^(m-m') + e^(s_c-m');  acc = acc*e^(m-m') + e^(s_c-m')*kv_c
finalize on group completion:  entry_c = acc_c / l_c  -> RMSNorm   (pre-RoPE; RoPE at read)
```
A per-channel reduction over `<2·ratio` boundary tokens + the partial — a handful of registers (the
512-ch `(m,l,acc)` triple distributes 2 f32/thread over 256 threads). Scatter the finalized 512-d
entry into its reserved gap (like the glue KV scatter). Descriptors ride `PendingGlue`/`GlueMeta`;
co-batched in the `[decode|prefill|glue]` wave — one launch does both seams.

_Prior art: the `(m,l,acc)` fold reuses the split-KV combine LSE monoid — `int8_decode_combine_kernel` (`paged-decode/int8_decode_kernel/split_kv_combine.cuh`), with the tile-fold in the decode kernel beside it. The host-side LSE merge is `GroupPartial::merge` (`latent_moe/compressor/pool.rs`)._

## G.7 Occupancy / budget summary
| kernel | grid | block | SMEM | regs / launch_bounds | blocks/SM | occ |
|---|---|---|---|---|---|---|
| decode | (slots, head_tiles, splits) | 256 | ~24 KB single-stage | 64 / (256,4) | 4 | 67% |
| prefill (built) | (total_q, splits), two head-passes of 32 | 512 | ~50 KB | 64 / (512,2) | 2 | — |
| glue+fold (Not built; §G.6) | (slots, kv_head=1, glue_tiles) | 256 | ~12 KB + reg flash-state | 96 max, no LB | occ-bound | high |

**Net:** the tensor-core math + the whole quant/paging substrate are reused; the fork's real work is
(1) the 512/128 constant re-derivation (§G.2), (2) the K≡V single-load restructuring (§G.3), (3) the
hybrid two-source loop (§G.4), (4) the palette-tiled prefill arena (§G.5; not needed by the built
fixed-format fork), (5) the glue compression fold (§G.6; Not built). Decode first (validate vs `attention.rs::sink_attend` on synthetic KV+selection), then
prefill, then glue — each one-shot to amortize the slow compiles.

---

# Part IV — Test-driven implementation & migration plan

The whole port advances behind **one invariant: the model still answers "Paris."** Every step below
is gated on that answer surviving, so a regression is caught at the step that caused it, not three
kernels later. This part defines the golden ladder, reconciles the compression harness (which no
longer matches this model), and gives each build-order step its concrete test + gate.

## H. The compression harness no longer matches this model (the C0–C10 mismatch)

The Qwen harness measures KV compression with `InferenceMode` C0–C10 (`batched_inference/inference_mode.rs`) and
`compression_ratio_by_sequences` → `16.0 / bpe` (`batched_inference/stats.rs`). Both assume Qwen's KV
shape: **per-head 128-d K and V, format-selected per 32-token block** against cosine thresholds. None
of that is true for DeepSeek:

- DeepSeek KV is **one 512-d latent, K≡V, MQA `n_kv_head=1`** (§A, §G.3), split into 16 bands of 32 dims.
  There is no per-32 K/V format pair to select, so the C0–C10 candidate tables are
  meaningless here.
- The *real* memory win is not per-block bit savings — it is that each query attends to a **bounded
  `window + top-k ≈ 640` keys** (§B, Part III) instead of the full O(N) history, plus a **pooled
  compressed corpus** (§C) instead of one KV entry per token.

**Decision — window-KV format: the fixed two-region latent, no adaptive compression.** The WRITER chunk
stores the nope dims `[0,448)` as FP8 E4M3 at unit scale (`F8E4M3 = 34`) and the 64 rope dims `[448,512)` as
BF16 (the rope tail must not lose precision); the fused/glue scatters write exactly that, and
`BatchedEngine::create_batched_session` pins it. Single-latent KV is never adaptively compressed:
`quantize_sealed_in_place` (`candle-nn/src/kv_cache/chunked/compress/quantize_impl.rs`) refuses a single-latent
backing, the gap quantize (`docs/kv_quantize_in_the_gap.md`) takes none, and the persistence thread's hot→warm
drain moves single-latent chunks format-preserving. An earlier revision of this plan added an adaptive
per-band latent compressor (`latent_band_quant.cuh` + `quantize_sealed_latent`, one format per
(chunk, 128-dim band) chosen by round-trip rel-L2); that direction was reversed and removed, for four
reasons, any one sufficient. (1) It compressed the wrong store: the window is a 128-slot ring, while the
store that grows with context is the corpus, which that compressor never touched. (2) The magnitude-sort
palette regroup it relied on permutes which dims land in which band, but the 64 rope dims `[448,512)` must
stay in fixed BF16 rope bands, so the regroup is incompatible with rope protection (the palette map was
already dead at inference — the kernels launched with the mapped path off). (3) The reference has no
adaptive or palette scheme — its window and compressed cache use one fixed format — so an adaptive format
has nothing to match and only adds bit divergence. (4) The 2-bit-per-dim palette map could not name 8 or
16 bands. History: `docs/archived/deepseek/deepseek_palquant_removal_plan.md`. Neither the kernel nor the function nor its
gates (`latent_band_select_convert_matches_codec`, `latent_compressed_arena_roundtrip_decode`) exist. The
paged-latent kernels still dispatch per band on the KvHead format tags (`load_band_elem`), so a chunk carrying
quantized bands would read directly; the dispatch is gated bit-exact by `mirror_bit_exact_mixed_band_formats`
(decode) and `prefill_mixed_rows_equal_decode_steps` (prefill) against synthetic slots. The compressed-corpus
entries are the int8+BF16 two-region cache (`deepseek_int8_hot_corpus.md`) plus f32 scoring keys, held in
`FloatGallery` (§C/§D) — their job is retrieval, not compression.

**Decision — the ratio we report:** re-baseline against *traditional FP16 linear attention*, as
requested. Add `fp16_linear_baseline_bytes(n_tokens) = n_tokens · head_dim · 2 (K and V) · 2 B
(FP16) · n_layers` (what a traditional dense-attention FP16 model would hold — separate full-history
K and V, every token, every layer; `latent_moe/footprint.rs`) and `deepseek_kv_footprint()` = FP8 window + corpus pair +
`(m,l,acc)` tails, summed **per layer kind** (SWA layers hold only the window; HCA/CSA add the
corpus pair — a flat per-layer count over-states the footprint by the SWA fraction). Report
`baseline / actual`. _Accuracy of `footprint.rs` against the built store: it does not match — it
accounts the corpus as an f32 pair and the tails as `(m,l,acc)` accumulators; see Open items._ This is a
**system-level** ratio (bounded attention × FP8 × corpus pooling), not the per-chunk `16/bpe`, and it
is where the number becomes dramatic: at 1M tokens dense FP16 is hundreds of GB; DeepSeek holds a
bounded window + a pooled corpus.

- **Test:** raw-byte unit test on both accounting functions for a synthetic `N` (assert exact byte
  counts, not a tolerance — AGENTS.md TDD rule for codec/accounting code), plus a `ratio vs FP16
  linear` line printed alongside the Paris/RULER stats.
- **Gate:** host forward is untouched, so the streaming/engine Paris goldens are unaffected — this
  step lands independent of the kernel.

## I. The golden ladder (four rungs, each gates the next)

1. **CPU host reference** — `attention.rs::sink_attend` / `rope_last`, `streaming.rs::forward`.
   Green: the `latent_moe` CPU reference modules' parity tests (`rope`, `hyper`, `compressor`, `indexer`,
   `attention`, `moe`, `transformer`) and the real-weight block-streaming gates in `streaming.rs`
   (`full_model_streaming_forward`, `full_model_generate_coherent`) and `loader.rs`
   (`real_attention_layer_runs`, `real_moe_layer_runs`, `real_block_runs`). **Frozen** — never edited to
   make a kernel pass; the kernel conforms to it.
2. **Kernel vs CPU reference** — standalone, **synthetic arena KV + selection, no substrate, no
   model**, with **two oracles** (the `moe_bucketize` precedent): **(a) arithmetic mirror** — a CPU
   reference that applies the kernel's exact numerics (the FP8 round-trip on window latents, the
   int8 requant for QK), gated **bit-exact**; **(b) model quality** — `sink_attend` in float, gated
   at tolerance. (The window is the FP8-stored path and the corpus stays float; naive bit-exactness
   against float `sink_attend` is impossible by construction once QK requants to int8 — a sloppy
   oracle here costs days.)
   _Achieved (decode): green, bit-exact **including live RoPE**. Three hard-won mirror-contract
   facts, load-bearing for the prefill/glue forks too: the SM80+ `fast_exp` runs its PTX-asm
   variant with different FMA-tuned coefficients (mirror THAT); all fork trig is own-polynomial
   `_rn`-intrinsic code (`rope_angle`/`ds_sincos` — `__sincosf` is neither mirrorable nor accurate
   at depth; the attention path reads them through the factored table + `_rn` angle-addition,
   mirrored by `table_sincos`); and the kernel quantizes int8 from roped f32 registers while PV reads the bf16-staged
   latent — the mirror keeps both (zero-rope tests cannot catch this: fp8 ⊂ bf16). Device-vs-mirror
   bit probes for `ds_exp`/`ds_sincos` + a nullable kernel stage-dump are permanent regression
   infrastructure (`latent_moe/paged/mod.rs`)._
3. **Engine vs CPU reference** — `engine_generate_paris_fast` and `engine_generate_paris_kernel`
   (`latent_moe/engine.rs`, `#[ignore]`d, need the merged GGUF) answer Paris
   with the kernels swapped into `latent_moe::Engine`.
4. **Conversation-engine vs engine** — same Paris after migration into `BatchedEngine` (a
   `ManagedBatchedModel`) + a (temp-file) substrate, plus a persist→reboot→new-conversation check and a
   two-turn live seam (`candle-conversation/tests/deepseek_rung4.rs`: `deepseek_rung4_part1_paris`,
   `_part2_reboot`, `_part3_live_seam`). Live continuation into a resumed timeline is not gated here: the
   conversation side of resume is Not built (`deepseek_turn_seal_persistence.md` §9.2).

**Standalone-first rule (your ask):** build every attention function against synthetic inputs at
rung 2 *before* any live data. Substrate enters only at rung 4. This is why the temp-substrate helper
(§J) is the **last** piece of test infra, not the first.

## J. Substrate hosting for tests (temp-file, Zend-less)

`ModelBuilder::workspace_path(dir)` (`candle-conversation/src/models/builder/mod.rs`) roots persistence at `dir/substrate/`.
The rung-4 tests point it at a fixed folder under the system temp directory (`rung4_workspace`,
`candle-conversation/tests/deepseek_rung4.rs`) and build a no-daemon engine on the real model (gated
on file presence, like the existing `#[ignore]` goldens). The folder is fixed because the parts run
as separate processes over it: a reboot is a process boundary. Persistence stays mandatory
(AGENTS.md) — it is simply rooted outside the checkout, so persist and reboot are covered without Zend.
Only rung 4 uses it; rungs 1–3 never construct a `Conversation` at all (they are kernel/engine tests
below candle-conversation). **Never pass `workspace_path = None` in a test:** `None` does not disable
persistence — the builder falls back to the *current directory*
(`candle-conversation/src/models/builder/build_engine.rs`) and would silently
write `substrate/` into the repo checkout. Rung 4 always passes an explicit workspace.

## K. Per-step plan — implement / test / gate

Each step keeps the prior rung green as its gate; that green rung is the **next step's baseline**.

| # | Implement (build order) | Test (rung) | Gate |
|---|---|---|---|
| 0 | FP8 window wiring (`Float(F8E4M3)`, §H) + `fp16_linear_baseline` / `deepseek_kv_footprint`; one-line comment fixes (the `arena_table.cuh` header now reads `F8E4M3=34`; the stale `col_actual_pos` comment in `paged-glue/api.rs` is gone) | raw-byte footprint units + ratio line | streaming Paris unaffected |
| 1 | `paged-latent` **decode** kernel (BO §1) | rung 2, both §I oracles: arithmetic-mirror **bit-exact**; `sink_attend` at tolerance | rung 2 green **before any wiring** |
| 2 | Arena-KV window: single-latent 512-d/16-band `ChunkedKvBacking` (BO §2) | write→read round-trip **raw bytes**; kernel over arena == kernel over synthetic | rung 2 still green through the arena |
| 3 | `FloatGallery` + two-stage select (BO §3) | (a) **BDP recall ⊇ Indexer top-k**, swept per layer (§D validation); (b) corpus round-trip raw bytes; (c) two-stage == full Indexer top-k on synthetic gallery | rung 2 corpus path matches `sink_attend` (oracle b) over the same selection |
| 4 | `paged-latent` **prefill** kernel (BO §4) | rung 2: prefill vs `streaming.rs::forward` on synthetic prompt → then **rung 3** | **`engine_generate_paris_fast` green on the real kernel path** (host attention gone) |
| 5 | `ManagedBatchedModel` (`BatchedEngine`) + temp-substrate migration (BO §6), incl. the §2 sync eliminations (`moe_bucketize` routing −N, on-device Indexer top-k −C) | **rung 4**: same Paris through the conversation engine; persist→reboot replays the substrate and a fresh engine answers a new conversation correctly; a two-turn live seam stays crisp; instrumented **readbacks/token == 1** (the sampler). Resume-exact KV after a reboot is not asserted — the conversation side of the turn seal is Not built (`deepseek_turn_seal_persistence.md` §9.2) | rung 4 Paris + reboot + seam + one-readback assert |
|   | _Implemented as `ManagedBatchedModel` directly (`latent_moe/wave/` — the scheduler binds `Box<dyn ManagedBatchedModel>`, so the mHC loop stays private; zero scheduler changes). Readback accounting, measured and asserted at the time (the `wave_paris` gate; no test of that name remains, the wave gates are in `latent_moe/wave/tests_prefill.rs`): the Indexer top-k and prefill selections are fully on-device (−C ✓); MoE routing is read back nowhere — the live MoE dispatch (`docs/moe_live_dispatch_design.md`) serves the **streaming** `ExpertCache` without the host seeing expert ids first, so the wave readback budget (`latent_moe::readback`) is zero. Budget = 1 sampler readback/token, nothing else._ | | |
| 6 | Dynamic corpus/RoPE budgets to 1M (§L) | NIAH needle recall via `ruler_gen` (generic over `ManagedBatchedModel` — needs the step-5 core) + footprint **flat** as N grows | Paris green; footprint-flat + needle recall hold |
| 7 | `paged-latent` **glue** kernel + compression-seam merge (BO §5, §E; the glue scatter and causal-only glue are built; the seam merge is **Not built** — see §G.6) | rung 2: glue-recombine vs host LSE fold (raw `(m,l,acc)`) → two-turn seam-straddling group reconstructs == single-shot forward of the concatenation | rung 4 Paris across a 2-turn seam |
| 8 | **Intra-turn glue embedding (LAST)** (§E optimization) | equivalence: embedded-intra-glue reconstruction == fully-regenerated-glue reconstruction | no Paris/coherence regression |

Three ordering notes: the **batched core (step 5) precedes the 1M work (step 6)** because the NIAH
harness (`ruler_gen::sweep_parallelism`) is generic over `ManagedBatchedModel` — there is nothing to
drive it with until the core exists; the **glue kernel (step 7) lands after** the batched core +
substrate exist, because its payoff (seam reconstruction) is only observable across a persisted
multi-turn conversation; and the **intra-turn glue optimization (step 8) is dead last**, an
equivalence-gated change over an already-green stack so it cannot destabilize an earlier gate. Steps
0–4 need no substrate at all — the first product-level milestone is **step 4: Paris on kernels with
zero host attention.**

## L. Window budget — dynamic sizing toward 1M

`window_size = 128` (`Config::window_size`, from the GGUF's `sliding_window`; the prototype's `max_seq`
RoPE-cache constant no longer exists). Scaling to 1M does **not** grow the per-query attended set — that stays bounded at
`window + top-k ≈ 640` (the O(1) budget, and the entire premise). What must become dynamic:

- **RoPE to 1M — a factored table with N-independent size (IMPLEMENTED).** The inherited kernels
  index a position-sized `rope_cs` table (`rope_cs_at`, `paged-decode/decode_helpers.cuh`); at 1M positions that table
  is hundreds of MB of device memory growing with N — a quiet violation of the fixed-budget
  principle. The `paged-latent` fork splits the position at bit 10 and recombines two tiny cos/sin
  blocks via the angle-addition identity (`rope_lookup`, §G.4): ≈768 KB per frequency set covering
  all positions below 2M, size **independent of N** — the fixed-budget principle holds because the
  factorization is logarithmic in extent, not because the table was banished. Entries are built once
  at load by `latent_rope_table_kernel` with the exact f64-reduction + minimax-polynomial trig, so
  the per-key cost drops from an f64 reduction (1/64 rate on consumer Blackwell) to 2 cache-hot
  float2 loads + 6 f32 ops, bit-mirrorable as before. The host `RotaryCache` (`latent_moe/rope.rs`)
  is **table-free**: it holds only the `rope_head_dim/2` `yarn_freqs` and computes `cos`/`sin` per
  call for exactly the positions requested (`apply(start, seq)` / `apply_positions(&[u32])`), same
  `f64`-angle math (the `max_seq` constructor argument is gone — 15 call sites updated). A query at
  position 10⁶ costs the same memory as one at position 10; the indexer/compressor projections and
  reference forwards are all position-unbounded.
- **Corpus tier budget (IMPLEMENTED).** The `FloatGallery` splits its storage by access pattern:
  the sign/pos **index** (`signs` [G, sign_words] u32 + `pos` [G] u32, `sign_words·4 + 4` B/entry)
  stays GPU-resident at any depth — the BDP recall scan reads all of it, and it is tiny (≈105 MB at
  1M tokens across the compression layers). The **hot pair** (the two-region latent cache `nope_i8`/`nope_scale`/`rope_bf` + `keys` [G,
  index_head_dim], the bulk) spills to CPU RAM past `HOT_ENTRY_CAP` (8192) entries; per query, only the
  bounded shortlist (`gather_keys`, ≤`top_m`≤1024 rows) and the selection (`gather_corpus_into`,
  `top_k` rows) are gathered back to the GPU, and the kernel walks that compacted block densely. The
  resident GPU footprint is therefore the index alone — bounded — while the corpus grows in RAM;
  `spilled_corpus_selects_exactly` proves selection stays bit-exact vs the full-residency oracle
  across the spill boundary. Below the threshold a gallery is fully hot, so short conversations pay
  nothing.
- **Window itself stays 128.** "Extend the window beyond current budgets" resolves to *extend the
  addressable context and corpus*, while the attended window and top-k remain fixed — that bound is
  what keeps error O(1) at 1M.

The **step-6 footprint-flat assertion is exactly this test**: drive N large, assert the attended-set
and hot footprint stay bounded while corpus tiers spill, and a needle planted at depth is still
recalled (BDP→Indexer). If footprint tracks N, the bound is broken; if it plateaus, 1M holds.

---

## Open items

Designed but **Not built** (plan of record, stated where each is described): the compression-seam fold in
the glue kernel and its descriptor plumbing (§E, §G.6, build order 5, step 7), and baking static
`TreeGlue` per branch (§F).

Defects and leftovers in code that exists:

1. **`latent_moe/footprint.rs` accounts the wrong store.** `CORPUS_DTYPE` is `F32`, so
   `deepseek_kv_footprint` charges every compression-layer entry `(head_dim + index_head_dim) · 4` =
   2560 B and every mid-group layer an f32 `(m,l,acc)` tail of `3 · (head_dim + index_head_dim) · 4`. The
   gallery stores the attended latent as the int8+BF16 two-region cache (448 + 14·4 + 128 = 632 B per
   entry — `deepseek_int8_hot_corpus.md` quotes 576 B for the int8 and BF16 regions; the 14 f32 band
   scales are the difference), the scoring keys as f32 (512 B), and a sign/position index
   (`sign_words·4 + 4` B), and the compressor buffers raw partial-group rows rather than an `(m,l,acc)`
   accumulator. `deepseek_kv_footprint` and `ratio_vs_fp16_linear` therefore overstate the resident corpus
   and the tail; the raw-byte tests in `footprint.rs` pin the f32 arithmetic and pass.
2. **The reorder-dependence of a seam-straddling compression group is unresolved.** §E argues such an
   entry is prefix-dependent and must be regenerated at reassembly; the turn-seal design
   stores the closed partial entry as an invariant, turn-local entry. Neither a regeneration nor a
   measurement showing the difference is immaterial exists.
3. **Open hot-path violations** in `latent_moe/` — the q/kv F32→BF16 input casts, the
   `PrefillSel::Host` arm, and the per-session `kernel_attn_decode_capture` — are catalogued in
   `deepseek_hot_path_invariants.md` ("Open items").

