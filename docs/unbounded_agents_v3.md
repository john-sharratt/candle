# One Card, One Stack: Constraint-Driven Architecture for Asymptotically Stable Inference over Unbounded Agent Memory

> **Version 3**, 26 December 2026 ([10.5281/zenodo.25646655](https://zenodo.org/records/25646655)). Earlier versions of this paper, and an erratum: Appendix A.

**Abstract**

Persistent agents need context that grows without bound. Under full attention every cached token takes part in every later step, so the stored error a step is exposed to grows with context depth, and more VRAM only defers the point where tokens must be compressed or evicted. We argue the coupling is architectural, and that decoupling the working set from context depth is sufficient to bound the exposure.

**Theorem (§11.2).** Under provenance-selected attention over a tiered context, the change stored K/V error makes to each attention head's output is bounded by a constant, and a selected token whose score leads the working set by a margin keeps an attention weight bounded below by a constant, both independent of context depth N, so each head's signal-to-perturbation ratio is bounded at any depth. In short: the context can grow without bound; what a step reads cannot. Under full attention the needed token's weight falls as 1/N among comparable distractors, against the same perturbation, and the summed stored error a step reads grows linearly in N.

The system combines (1) online Markov expert prediction with wave-batched grouped GEMM, for MoE inference with only part of the model in VRAM; (2) per-block adaptive KV quantization across eleven levels (C0–C10), refreshed at every turn seal, compressing the KV cache 4.35–7.6× at the top level; (3) attentional provenance indexing, which finds the stored content a step needs by matching the model's own query (Q) vectors on the GPU; and (4) an unbounded three-tier context, VRAM-hot, RAM-warm and disk-cold.

Implemented in Rust on a Candle fork, the system runs a **180B-parameter MoE model on a 16 GB laptop GPU**, decoding one session at 34.9 t/s and eight at 108.5 t/s aggregate. The first is above the 27.5–29 published for an RTX 5080, the same 16 GB class with twice the host RAM; the second is above every published llama.cpp run of the model and every published multi-session figure for it. On a 72 GB RTX PRO 5000, Flash-Next keeps **96–99% of its prefill and 93–111% of its decode** from 32K to 128K tokens across two tasks. One card's aggregate decode is **1.4–37.9×** the best published llama.cpp single-stream rate for the same model and card class, reaching **2,869.9 t/s across 64 sessions**, and a **284B model serves sixteen sessions from one GPU**, their aggregate decode 4.1× the best published single-GPU decode.

On the system's own codebase, then a gallery of 36.1 million tokens, Q-signature agreement alone ranks one of a question's answer files first among 7,943 files on 49% of 121 questions and in the top five on 69% (the folded signature, on Flash-Next). With the production signature and three-phase selection on Qwen4-35B-A3B, an answer file is in the working set for 83% of 128 questions by the time the answer begins.

Retrieved is not read: sections stored apart were computed without sight of one another, and a model reading them side by side confuses them. The **attention tree** repairs this by one rule: store the bodies, compute the headers. Each section is sealed behind a short header the model writes for it, and when sections are placed together only their headers are computed again, live, in one run. That run is the stem, each stored section a branch, and the header the knot that joins them. Nothing is trained. On 7 questions the memory had failed with the answer files placed, each laid out two ways, replies name 69% of those files against 38% as stored, for about a second of prefill. The knot rule: a header read live anchors only a section sealed behind it. Over 13 such questions replies named 41% of the files with no header, 52% with a sealed header, and 64% with the sealed header also read live.

Answering 128 questions from a memory of 13,974 files and 48.7 million tokens, with tools forbidden, the model recalls **53.0%** against 1.6% without the memory, **51.4 points**, in 49% of the median time that reading the source with tools takes to recall 99.3% (§9.12). That is about half the answers, in under half the time, without opening a file. Re-selecting the memory while the model reasons was worth **5.3 points**, and continuous re-selection 6.9 over a single retrieval, on Flash-Next over three to seven runs an arm, every interval clear of zero; on the production model, whose opening already places most answer files, the battery does not resolve them (+4.7 and +3.1). Mid-decode reprojection selects every turn planted in a history twelve times the working set, at the top compression level as at near-lossless, where a single projection and a rolling window select none. Reading what was sealed that far away is the problem the tree was built for (§9.11.2).

---

## 1. Introduction

Long-running assistants and autonomous agents need context that grows without bound. Under full attention, each token they keep adds one more stored, compressed or rounded value for every later step to read. More VRAM moves the cliff, the depth at which tokens must be compressed or evicted; it does not remove it. The other remedies give something up. RAG moves memory outside the model and loses the continuity of attention. Longer native windows buy hardware against an architectural ceiling. Summarization and eviction throw away the verbatim detail that persistent memory exists to keep.

The fix here is to separate the tokens that take part in a step from the tokens in the context: the context can grow without bound; what a step reads cannot. §11.2 shows what that buys at any depth: a bound on how much stored error a step reads, and a bound on how far that error can move each attention head's output against the weight a needed token keeps. A full-attention system cannot offer the same bounds, because every step attends to its whole context. Nothing foreign to the model is added to do it. Attention was always retrieval, queries selecting among keys, and the system runs it in two stages: approximate over everything stored, exact over what is selected (§11.4).

The system came from two constraints held together. The first was persistent agent conversations, the hardest form of the memory problem: verbatim recall across unbounded sessions, for many agents at once. The second was a single 16 GB consumer GPU. Each constraint ruled out the standard solution, and each thing that would not fit became a design. Dequantising weights for matrix multiplication ran out of memory, so the kernels read quantized weights directly. The full context could not be held on the card, so attention became provenance-selected. Holding whole turns at F16 ran out of memory, so quantization became two-phase (§11.5). The result, on that card and two larger ones:

- A **180B-parameter MoE model** (Qwen3.8-Flash-Next, 6B active) on a 16 GB laptop GPU with 32 GB of RAM, decoding one session at 34.9 t/s against the 27.5–29 published for an RTX 5080 with 64 GB [32], and eight at 108.5 t/s aggregate, above every published llama.cpp run of it and above Strata's published 63.1 t/s across four sessions (§9.6.4, §9.6.5).
- **Throughput flat in depth**: Flash-Next keeps 96–99% of prefill and 93–111% of decode from 32K to 128K across two tasks on the RTX PRO 5000 (§9.6.2).
- **KV compression up to 7.6×**, each 32-token block choosing its format as it is sealed; at 8K the top level costs 2–8% of decode for 4.6–6.3× (§9.6.3). Compression moves the constant, never the bound (§11.2).
- **Concurrency**: aggregate decode 1.4–37.9× the best published llama.cpp rate for the same model and card class, 2,869.9 t/s across 64 sessions on one card; a 284B model at sixteen sessions on one GPU, in aggregate 4.1× the best published single-GPU decode (§9.6.4, §9.6.6).
- **Retrieval over its own codebase**: an answer file first of 7,943 on 49% of 121 questions and top-five on 69% by sign agreement alone (the folded signature, on Flash-Next); on the production model, the memory worth 51.4 points of recall with tools forbidden, 53.0% against 99.3% from reading the source with tools, in 49% of the median time (§9.12). About half the answers, in under half the time, without opening a file.
- **Re-selection during reasoning**: worth 5.3 points of recall, and 6.9 over retrieving once, on Flash-Next, each clear of zero after Holm correction (§9.12). On the production model, whose opening already places most answer files, the battery does not resolve them (+4.7 and +3.1).
- **Stored K/V, read together**: retrieved is not read, and sections prefilled apart are confused when read side by side. The attention tree (§6.5) stores the bodies and computes the headers, so the sections hang as branches from a live stem. On 7 questions the memory had failed with the answer files placed, each laid out two ways (14 cases), replies name 69% of those files against 38% as stored, for about a second when the sections are first laid out (§9.12). The store keeps the content; the coherence is computed, and kept thin.
- **Selection at depth**: every turn planted in a history twelve times the working set is selected, at C10 as at C0. Past 30K tokens the right turns were selected but still not recalled. That showed the fault was in reading, not selection, and led to the attention tree (§9.11.2).

The agent use case shows that the parts run together; it is not the subject of the paper. A cache of fixed size bounds exposure only by discarding what does not fit. To our knowledge no prior serving system bounds per-step error exposure at unbounded depth while keeping every token retrievable. An 80 GB card holds more tokens at full precision, but once a token is compressed or evicted it is in the same position as on a 16 GB card (§11.2).

The paper offers something to three audiences. For inference engineers, a 180B model on a 16 GB laptop, and concurrency at 1.4–37.9× the published rates (§9.6). For those who study KV compression and attention, a bound on error exposure that does not depend on depth (§11.2), and the attention tree (§6.5). For system builders generally, a method: each constraint that ruled out a standard solution forced a better one (§11.5).

### 1.1 Technical Contributions

1. **Online Markov expert prediction** (§4) — a transition matrix learned from live routing, with no calibration, and a wave-batched grouped GEMM that amortises each expert's transfer across the sessions that route to it.
2. **Two-phase KV quantization** (§5) — K/V re-prefilled from the finished turn at its seal, removing decode drift, then a per-block format chosen independently for K and V by error metrics matched to K's softmax-amplified and V's linear error paths [AsymKV, COLING 2025].
3. **Attentional provenance indexing** (§6) — an index of the model's own Q vectors. Keys hold what the text says; queries hold what the model wanted. Each token's Q is kept as a 256-byte signature and matched against a live Q on the GPU, over a gallery held in VRAM: a million gallery tokens against 256 probe tokens at three layers in 2.3 ms in the kernel's benchmark. The knowledge base is selected in three phases on the card (§6.7): lock, cut, order. Ordered runs of agreement make a shortlist. The stored content then attends to the question, an attention hit that reads no stored K/V, and cuts the list. Last, the question attends to the stored keys that remain and orders them. What they select is placed as sealed sections at the end of the system prompt, and the think block is the probe that decodes ahead of the answer.
4. **The attention tree** (§6.5, §9.12) — store the bodies, compute the headers. Each section is sealed under its own header, written in words: where it stands, a paragraph the model writes of it, and the names it defines. When sections are placed, only their headers are computed live, in one run through all of them. The run is the stem, each stored body a branch, and the header the knot that is in both: the last thing the stem computes and the first thing the branch was sealed behind. Nothing is trained, the bodies are reused untouched, and the live cost of a placed section does not grow with the context.
5. **Unbounded three-tier context** (§7, §11.2) — VRAM-hot, RAM-warm and disk-cold paging, with the proof that the stored error entering a step is bounded independent of depth under provenance-selected attention.
6. **Native quantized kernels** (§8, supporting) — matmuls that never materialise a full-precision weight copy, greedy batch decomposition, and a fused sampling kernel.

### 1.2 Terms

A few terms recur throughout.

- **K/V.** For every token it reads, a transformer stores a key (K) and a value (V) at each attention layer. Later tokens attend to them through a query (Q). The stored pairs are the KV cache, and they are the model's memory of what it has read.
- **Working set.** The tokens whose K/V takes part in a step. Under full attention it is the whole context; here it is a selected part, never larger than a fixed budget.
- **Seal.** To finish a piece of text, a turn or a section, and store its K/V for reuse.
- **Provenance.** The record, kept as signatures of Q vectors, of what the model was reaching for when it read or wrote a token (§6).
- **Projection.** The laying out of a working set for a step from stored pieces. **Reprojection** is doing it again while the model decodes.
- **Hot, warm and cold.** K/V held in VRAM, in host RAM, and on disk (§7).
- **C0 to C10.** The levels of KV compression, from near-lossless to the strongest (§5).

---

## 2. Background and Related Work

The system builds on six lines of prior work. Each is reviewed, with its references, in Appendix B.

- **MoE expert offloading** (Fiddler, HybriMoE, DAOP) places experts across CPU and GPU from an offline profile or a per-layer schedule. Ours predicts online from live routing and merges expert work across concurrent requests (§B.1).
- **KV cache quantization** (KIVI, KVQuant, TurboQuant, Kitty) optimises the compression *primitive*. None treats format assignment as a per-block decision with a quality guarantee, and none states a result on error scaling with depth (§B.2).
- **Error accumulation and attention sinks** (GEAR, RefreshKV, StreamingLLM, KVSink) are what the turn-end refresh and the selector's sink protection answer (§B.3, §B.4).
- **KV-based retrieval** (RetrievalAttention) measured the gap between queries and keys, which provenance avoids by matching queries with queries (§B.5).
- **Reusing K/V computed apart** (CacheBlend, EPIC, KV Packet, SurroKV and others) is the work nearest the attention tree, which shares an ingredient with several of these and is none of them: its header is written for its own section, in words, with no training, sealed with the section and recomputed live among the other sections' headers. To our knowledge no prior system combines these (§B.6).

---

## 3. System Architecture

One requirement organises the system: the number of tokens attended at any step must be bounded, whatever the depth of the context. This is the property §11.2 uses. Figure 3-1 shows one decode step and the two loops that feed it. No part of the system builds an intermediate the next operation does not need: there is no dequantised copy of the weights, and no BF16 expansion between the logits and the sampling modifiers. What the scan selects is not recomputed either. It enters the working set as stored K/V, hung as branches from a live stem of section headers (the attention tree, §6.5).

<figure class="fig">
<svg viewBox="0 0 640 292" role="img" aria-label="Figure 3-1. One decode step: embedding, attention over a working set, MoE experts streamed from VRAM, RAM and NVMe, a fused sampling kernel, and the next token. Every 64 decoded tokens the last 128 Q signatures are scanned against the VRAM gallery, in about 9.5 ms over 591 thousand tokens and a median 83 ms over a 36.1 million-token gallery of folded signatures, off the critical path, and the result lays out the knowledge base the next forward reads, at the end of the system prompt. When a turn ends it is re-prefilled and each 32-token block is sealed in its own format, C0 to C10, into three tiers: VRAM hot, RAM warm, disk cold, which also hold the gallery.">
  <text class="ttl" x="16" y="20">Figure 3-1 · One decode step, and the loops that feed it</text>
  <text class="ttl-sub" x="16" y="36">each forward attends a working set, never the whole context</text>
  <rect class="box" x="16" y="56" width="96" height="52" rx="6"/>
  <text class="t-lbl mid" x="64" y="78">Embedding</text>
  <text class="t-dim mid" x="64" y="94">host lookup</text>
  <rect class="box weights" x="132" y="56" width="132" height="52" rx="6"/>
  <text class="t-lbl mid" x="198" y="78">Attention</text>
  <text class="t-dim mid" x="198" y="94">paged KV, working set</text>
  <rect class="box c-violet" x="284" y="56" width="132" height="52" rx="6"/>
  <text class="t-lbl mid" x="350" y="78">MoE experts</text>
  <text class="t-dim mid" x="350" y="94">VRAM → RAM → NVMe</text>
  <rect class="box c-warn" x="436" y="56" width="96" height="52" rx="6"/>
  <text class="t-lbl mid" x="484" y="78">Sampling</text>
  <text class="t-dim mid" x="484" y="94">one fused launch</text>
  <rect class="box" x="552" y="56" width="72" height="52" rx="6"/>
  <text class="t-lbl mid" x="588" y="86">token</text>
  <rect class="box c-info" x="132" y="140" width="400" height="50" rx="6"/>
  <text class="t-lbl mid" x="332" y="161">Provenance scan, every 64 decoded tokens</text>
  <text class="t-dim mid" x="332" y="178">last 128 Q signatures vs the VRAM gallery · off the critical path</text>
  <rect class="box c-crit" x="132" y="222" width="284" height="50" rx="6"/>
  <text class="t-lbl mid" x="274" y="243">Turn seal: re-prefill the finished turn</text>
  <text class="t-dim mid" x="274" y="260">fresh K/V; each block's format C0–C10</text>
  <rect class="box weights" x="436" y="222" width="188" height="50" rx="6"/>
  <text class="t-lbl mid" x="530" y="243">Three tiers</text>
  <text class="t-dim mid" x="530" y="260">VRAM hot · RAM warm · disk</text>
  <path class="ax" d="M112 82 H132 M264 82 H284 M416 82 H436 M532 82 H552 M588 108 V165 H532 M198 140 V108 M480 222 V190 M416 247 H436 M88 247 H132"/>
  <path class="t-dim" d="M132 82 l-6 -3.5 v7 z M284 82 l-6 -3.5 v7 z M436 82 l-6 -3.5 v7 z M552 82 l-6 -3.5 v7 z M532 165 l6 -3.5 v7 z M198 108 l-3.5 6 h7 z M480 190 l-3.5 6 h7 z M436 247 l-6 -3.5 v7 z M132 247 l-6 -3.5 v7 z"/>
  <text class="t-dim" x="542" y="182">Q signatures</text>
  <text class="t-dim" x="206" y="128">knowledge base, under live headers</text>
  <text class="t-dim" x="486" y="210">gallery, K/V</text>
  <text class="t-dim" x="16" y="251">turn ends</text>
</svg>
</figure>

---

## 4. Online Markov Expert Prediction and Wave-Batched MoE

### 4.1 The Problem

*§4.1–§4.3 describe the cache as first built, on Qwen3-30B-A3B; the production cache and dispatch close §4.3 and fill §4.4.*

Qwen3-30B-A3B has 48 MoE layers of 128 experts, ~18 GB at Q4_K_M. With half of a 16 GB card given to experts, 44% of them are resident. Without prediction the other 56% of activations are cold misses, and each one stalls the stream for a copy from pinned memory, ~116 μs [R1].

### 4.2 Online Markov Transition Matrix

After each forward the predictor updates a `[128 × 128]` count table per layer pair, `T[L][from][to]`. It counts a transition only when `to` was not already active at the source layer, so it learns the *cold* experts, the ones a prefetch must cover. Successors are scored by pointwise mutual information (PMI), which discounts globally popular experts that are cached already:

```
PMI(α)[j] = Σ_i P(j | i) / P(j)^α,   i ∈ active experts at L,   α = 0.5
```

A read-ahead takes an empty slot first, and otherwise evicts a ranked victim from the layers the wave has left. A wrong prediction therefore costs link time and a slot, never correctness. The Markov table is one of three predictors, beside a look-ahead through the next layers' routers and the decode's recent routing. Their candidates are ranked together by what each combination of evidence has proved worth, and fetched only when the odds are better than even.

We tested the predictor out of sample, by 21-fold leave-one-out over a 21-prompt routing trace. PMI with a cross-prompt prior and the live session's matrix covers **4.7×** the cold experts a popularity baseline does at a fan-out of four (3.9× for plain PMI), with top-1 precision of 80–91% against 22% (§9.7). A session's own transitions predict its next layers better than any average across prompts.

### 4.3 Eviction Policy

Evicting by timestamp alone cascades: a miss at layer L evicts an expert that L+5 needs. This halved single-token decode. Four rules remove the cascade. Evict the bottom 5% by timestamp at the end of each pass, leaving ~140 free slots. On a forced eviction, evict from completed layers first. Pin layers 0 and 1, which have no compute ahead of them to hide a reload. Prefetch into free slots only. Weighting recency by frequency cuts the miss rate from LRU's 22.9% to 14.7% at half the working set, where a learned recurrence model did worse than LRU (39.5%) (§9.7).

**Production: three tiers.** The production cache treats the expert pack on disk as authoritative, and VRAM and pinned RAM as independent copies of it, so eviction never writes anything back. It ranks an expert by how often it is used, weighted by how many layers away its next use is. That is Bélády's rule, and here it can be computed rather than predicted, because the wave of layers is a cycle. Against the two-tier cache this lifts prefill 12–88% (Figure 4-1). The figure's Q8_0 ×20 gate now measures 6,139.1 t/s on the laptop with its experts streaming (§9.6.5).

<figure class="fig">
<svg viewBox="0 0 640 262" role="img" aria-label="Figure 4-1. Aggregate prefill on Qwen3-30B-A3B, RTX 4090 Laptop GPU, two-tier against three-tier expert cache. F16 one context 377.5 to 708.1 t/s, plus 88 percent. BF16 one context 509.4 to 780.6, plus 53 percent. BF16 ten contexts 1,931.4 to 2,726.1, plus 41 percent. Q8_0 twenty contexts 2,448.1 to 2,732.5, plus 12 percent. C9 two contexts 951.4 to 1,463.1, plus 54 percent.">
  <text class="ttl" x="16" y="20">Figure 4-1 · The three-tier expert cache, against two tiers</text>
  <text class="ttl-sub" x="16" y="36">Qwen3-30B-A3B · RTX 4090 Laptop 16 GB · aggregate prefill t/s · upper two-tier, lower three-tier</text>
  <path class="grid" d="M335.7 54 V226 M471.4 54 V226"/>
  <path class="grid base" d="M200 54 V226"/>
  <text class="cat" x="16" y="72">F16 × 1 context</text>
  <text class="cat-sub" x="16" y="85">+88%</text>
  <rect class="them" x="200" y="60" width="51.2" height="11"/>
  <rect class="us" x="200" y="73" width="96.1" height="11"/>
  <text class="v-them" x="257.2" y="69">377.5</text>
  <text class="v-us" x="302.1" y="83">708.1</text>
  <text class="cat" x="16" y="106">BF16 × 1 context</text>
  <text class="cat-sub" x="16" y="119">+53%</text>
  <rect class="them" x="200" y="94" width="69.1" height="11"/>
  <rect class="us" x="200" y="107" width="105.9" height="11"/>
  <text class="v-them" x="275.1" y="103">509.4</text>
  <text class="v-us" x="311.9" y="117">780.6</text>
  <text class="cat" x="16" y="140">BF16 × 10 contexts</text>
  <text class="cat-sub" x="16" y="153">+41%</text>
  <rect class="them" x="200" y="128" width="262.1" height="11"/>
  <rect class="us" x="200" y="141" width="370" height="11"/>
  <text class="v-them" x="468.1" y="137">1,931.4</text>
  <text class="v-us" x="576" y="151">2,726.1</text>
  <text class="cat" x="16" y="174">Q8_0 × 20 contexts</text>
  <text class="cat-sub" x="16" y="187">+12%</text>
  <rect class="them" x="200" y="162" width="332.2" height="11"/>
  <rect class="us" x="200" y="175" width="370.8" height="11"/>
  <text class="v-them" x="538.2" y="171">2,448.1</text>
  <text class="v-us" x="576.8" y="185">2,732.5</text>
  <text class="cat" x="16" y="208">C9 × 2 contexts</text>
  <text class="cat-sub" x="16" y="221">+54%</text>
  <rect class="them" x="200" y="196" width="129.1" height="11"/>
  <rect class="us" x="200" y="209" width="198.6" height="11"/>
  <text class="v-them" x="335.1" y="205">951.4</text>
  <text class="v-us" x="404.6" y="219">1,463.1</text>
  <text class="tick mid" x="200" y="244">0</text>
  <text class="tick mid" x="335.7" y="244">1,000</text>
  <text class="tick mid" x="471.4" y="244">2,000 t/s</text>
</svg>
</figure>

### 4.4 Wave-Batched Grouped GEMM

Prefill and decode requests go through the expert layer together, as a wave. The set of experts the wave needs is then the *union* of the requests' activations, which is smaller than their sum because similar content routes alike: when two requests need expert 7, its weights load once. In an MoE model this merging is the real batch dimension.

The production dispatch [R2] keeps routing on the device. At each layer a kernel classifies every routed expert as VRAM, host RAM or cold, and writes a summary into a mapped ring in host memory. The grouped GEMM reads VRAM experts in place. It copies the host ones itself, or hands them to a pool of CPU threads that computes them where they sit. The device waits for two things only: a cold expert, on a mapped word the loader publishes, and the rows it handed to the pool. No host CUDA call reads the routing. Modelled on the held-out trace at 60% residency, prefetch and eviction leave ≈13% of accesses as stalling misses, and 7.8% when tuned for stall cost rather than hit rate (§9.7). The live predictor's precision is 66–85%, typically 74%.

### 4.5 Early-Layer Pinning and Prediction

Layers 0 and 1 stay resident. They have no compute ahead of them to hide a transfer behind, so the predictor and the warm tier skip them, and prediction runs from layer 2.

---

## 5. Two-Phase KV Cache Quantization

Quantized decoding has two sources of error, and each needs its own fix. **Decode drift**: each decoded token's K/V is computed over predecessors that are already quantized, so error compounds along the chain [GEAR, Kang et al., 2024]. **Per-block noise**: a sealed 32-token block has the error of its own rounding, which does not spread. The two phases answer one each (Figure 5-1).

**Phase 1 — quantize each block soon after it fills.** The scheduler quantizes every complete 32-token block in the gap before the next forward, choosing its K and V formats against its live activations. The quantized copy takes the native one's place one gap later. Between forwards, then, only each session's unfinished block and the blocks still waiting for that swap stand at F16. Holding whole turns instead, 200 sessions of 500 tokens on Qwen3-30B-A3B at 96 KB a token, would need ~9.8 GB beyond the weights. The unsealed tail is always at F16 precision, so the most recent tokens are always read at full precision.

**Phase 2 — re-prefill the finished turn.** When a turn ends, one batched prefill recomputes its tokens in parallel. None of them depends on a quantized predecessor, and the clean K/V replaces the drifted blocks. The cost is the turn's length, not the context's. RelayCaching [Geng et al., ICML 2026] confirms that prefill gives the ground-truth K/V.

<figure class="fig">
<svg viewBox="0 0 640 214" role="img" aria-label="Figure 5-1. Two-phase quantization. During decode each complete 32-token block is quantized in the gap after the forward that filled it, its format chosen per block, while the unsealed tail stays F16. When the turn ends it is re-prefilled in parallel, giving fresh K/V with no decode drift, and every block is quantized again.">
  <text class="ttl" x="16" y="20">Figure 5-1 · Two phases: seal as you go, refresh at the turn's end</text>
  <text class="ttl-sub" x="16" y="36">one turn, 32-token blocks · each block in its own format, keyed below</text>
  <text class="cat" x="16" y="76">during decode</text>
  <rect class="q2" x="150" y="58" width="50" height="28" rx="3"/>
  <rect class="q3" x="204" y="58" width="50" height="28" rx="3"/>
  <rect class="q2" x="258" y="58" width="50" height="28" rx="3"/>
  <rect class="q4" x="312" y="58" width="50" height="28" rx="3"/>
  <rect class="q3" x="366" y="58" width="50" height="28" rx="3"/>
  <rect class="q2" x="420" y="58" width="50" height="28" rx="3"/>
  <rect class="q3" x="474" y="58" width="50" height="28" rx="3"/>
  <rect class="box weights" x="528" y="58" width="34" height="28" rx="3"/>
  <text class="t-dim" x="568" y="76">tail, F16</text>
  <text class="t-dim" x="150" y="102">each block quantized in the gap after it fills · K/V over quantized predecessors</text>
  <path class="ax" d="M356 108 V128"/>
  <path class="t-dim" d="M356 134 l-3.5 -6 h7 z"/>
  <text class="t-dim" x="364" y="124">turn ends: re-prefill the whole turn at once</text>
  <text class="cat" x="16" y="156">after the seal</text>
  <rect class="q2" x="150" y="138" width="50" height="28" rx="3"/>
  <rect class="q2" x="204" y="138" width="50" height="28" rx="3"/>
  <rect class="q3" x="258" y="138" width="50" height="28" rx="3"/>
  <rect class="q2" x="312" y="138" width="50" height="28" rx="3"/>
  <rect class="q4" x="366" y="138" width="50" height="28" rx="3"/>
  <rect class="q2" x="420" y="138" width="50" height="28" rx="3"/>
  <rect class="q3" x="474" y="138" width="50" height="28" rx="3"/>
  <rect class="q1" x="528" y="138" width="34" height="28" rx="3"/>
  <text class="t-dim" x="150" y="182">fresh K/V, no decode drift · every block quantized again from it</text>
  <g class="legend">
    <rect class="q1" x="150" y="194" width="10" height="9"/><text x="164" y="202">sub-4-bit</text>
    <rect class="q2" x="240" y="194" width="10" height="9"/><text x="254" y="202">4-bit</text>
    <rect class="q3" x="310" y="194" width="10" height="9"/><text x="324" y="202">5-bit</text>
    <rect class="q4" x="380" y="194" width="10" height="9"/><text x="394" y="202">8-bit</text>
  </g>
</svg>
</figure>

**Why the refresh sets the floor.** Under §11.2 the stored error a step is exposed to is bounded by $\varepsilon_{\text{hot}} + W_{\text{warm\_max}} \cdot \varepsilon_{\text{ret}}$. Hot tokens (the current turn, pinned system context, refreshed recent history) are attended at every step, so their error is a permanent floor. The refresh removes decode drift from that floor and leaves only the seal's own threshold. Retrieved warm and cold tokens share a fixed budget and add at most $W_{\text{warm\_max}} \cdot \varepsilon_{\text{ret}}$, which is bounded but not zero. Outside the hot tier, then, compression can be aggressive only as far as the per-block threshold bounds $\varepsilon_{\text{ret}}$.

### 5.1 Boundary Reconstruction via Projection Segments

The two phases cover **interior content**. The 4–6 **structural template tokens** at each seam (`<|im_start|>role\n`, `<|im_end|>\n`, block envelopes, role markers) are different. They carry no content, but the model attends to them heavily to find its bearings, and their K encodes the content before them. Under provenance selection every projection puts a different prefix in front of them, so a structural token's K/V computed against one prefix is wrong for the next. This is a third kind of error, frame drift, separate from quantization noise and decode drift: a structural token can be numerically perfect and still describe a prefix that is no longer there.

A projection, the layout of the context for a step, is a sequence of segments. **`Sealed`** segments patch stored K/V onto the slot by reference, in microseconds. **`Generated`** segments name template tokens, which are prefilled live against whatever actually precedes them; adjacent ones run together in one `forward_batched` call, batched with the other slots' prefills. **`NewUserMessage`** carries the incoming turn, committed at its seal.

On an attention-only model every turn's markers can be generated this way. A recurrent model cannot compute a token inserted in mid-sequence, and the DeltaNet layers of Flash-Next and of the production model are recurrent. So a turn's opener and closer are sealed into the turn's own K/V, and fall under the interior bound [R3 §4.6–§4.7d]. Production does this on every model, and generates only the system prompt's own template runs. The attention tree (§6.5) brings the live segment back in a form a recurrence can run. Nothing is inserted between sealed pieces. Instead one run reads on from the prompt through a header for each placed section, and its rows are laid over the first blocks of what is stored.

---

## 6. Attentional Provenance Indexing

### 6.1 Core Insight

As a model reads or writes, it computes a query vector, Q, for every token: what that token is looking for in the text before it. Together these vectors record the model's state, not only what the content says but the reasoning it was produced in. We call this *attentional provenance*. Each token's Q signature is captured as it is computed and stored beside its K/V, building an index held in VRAM (§6.6). The index is scanned over the whole corpus before generation and, crucially, during it, so the working set can be re-selected at every reasoning boundary from the model's own Q vectors. Keys hold what the text says; queries hold what the model wanted. A later query in a similar state therefore matches a stored one even when the two share no words.

### 6.2 What the Signature Must Do

Calibration (§9.10) set the principle production keeps: **Q→Q sign agreement over a flat scan**. It also gave two findings that shape the design. Q vectors from prefill and from decode occupy different regions of signature space, so a probe must match stored text of its own kind. And two unrelated binary signatures agree on 50% of their bits by chance, so that half must be removed before scores are summed. The rest of this section builds on these: the signature of three unfolded layers (§6.7), the per-token votes (§6.3), scores read against the other candidates (§6.4), the GPU gallery (§6.6), and reprojection during decode (§6.5). Figure 6-1 shows how tools and dialogue are selected; the knowledge base has its own path (§6.7).

<figure class="fig">
<svg viewBox="0 0 640 228" role="img" aria-label="Figure 6-1. The provenance path. Each token's Q vectors at three layers are reduced to signs and magnitude bits, a 256-byte signature. The gallery holds these in VRAM in 32-token pages. A probe, the last 128 decoded tokens, is compared with every gallery token on the GPU by XNOR and popcount; each probe token votes for its best eight files by z times margin; scores are read against the other candidates' on the same probe; whole conversations enter a pool, and the model's own sparse-attention indexer decides which of their blocks fill the window.">
  <text class="ttl" x="16" y="20">Figure 6-1 · From a token's Q to the working set</text>
  <text class="ttl-sub" x="16" y="36">stored at every token · scanned every 64 decoded tokens · the result feeds the next forward</text>
  <rect class="box c-info" x="16" y="56" width="180" height="46" rx="6"/>
  <text class="t-lbl mid" x="106" y="76">Q vectors</text>
  <text class="t-dim mid" x="106" y="92">three layers, every token</text>
  <rect class="box c-info" x="222" y="56" width="180" height="46" rx="6"/>
  <text class="t-lbl mid" x="312" y="76">Sign and level</text>
  <text class="t-dim mid" x="312" y="92">L15 and the top two, unfolded</text>
  <rect class="box weights" x="428" y="56" width="196" height="46" rx="6"/>
  <text class="t-lbl mid" x="526" y="76">Signature, 256 B a token</text>
  <text class="t-dim mid" x="526" y="92">signs · levels · scales</text>
  <rect class="box c-violet" x="16" y="140" width="140" height="50" rx="6"/>
  <text class="t-lbl mid" x="86" y="161">GPU scan</text>
  <text class="t-dim mid" x="86" y="178">XNOR + popcount</text>
  <rect class="box c-warn" x="172" y="140" width="140" height="50" rx="6"/>
  <text class="t-lbl mid" x="242" y="161">Votes</text>
  <text class="t-dim mid" x="242" y="178">best 8, z × margin</text>
  <rect class="box c-warn" x="328" y="140" width="140" height="50" rx="6"/>
  <text class="t-lbl mid" x="398" y="161">Normalize</text>
  <text class="t-dim mid" x="398" y="178">vs other candidates</text>
  <rect class="box weights" x="484" y="140" width="140" height="50" rx="6"/>
  <text class="t-lbl mid" x="554" y="161">Pool → window</text>
  <text class="t-dim mid" x="554" y="178">indexer fills window</text>
  <path class="ax" d="M196 79 H222 M402 79 H428 M526 102 V120 H86 V140 M156 165 H172 M312 165 H328 M468 165 H484"/>
  <path class="t-dim" d="M222 79 l-6 -3.5 v7 z M428 79 l-6 -3.5 v7 z M86 140 l-3.5 -6 h7 z M172 165 l-6 -3.5 v7 z M328 165 l-6 -3.5 v7 z M484 165 l-6 -3.5 v7 z"/>
  <text class="t-dim" x="96" y="115">gallery: resident in VRAM, 32-token pages · probe: the last 128 decoded tokens</text>
  <text class="t-dim" x="16" y="214">each file's best-agreeing token gives it an agreement, read against the gallery's spread</text>
</svg>
</figure>

### 6.3 Scoring: Every Probe Token Votes

The probe is the recent text whose Q vectors do the asking. Each of its tokens votes. At each signed layer, the token finds its best-agreeing token in every candidate, reads those agreements against their distribution over the gallery, and gives each candidate it picks a vote of `z × margin`. A candidate's raw score is the sum of its votes. Three findings set the formula (§9.12, *Ranking, apart from the answers*, measures it):

- **Vote for the best several.** On the 6,854-file gallery of 2026-11-16, one vote per token gave any vote to only 20–67 files, and seven answer files scored exactly zero. Voting for the best eight, each vote square-rooted, raised the answer file's MRR from 0.508 to 0.713. Tool selection keeps one vote: a tool probe has one clean match.
- **Only the strongest tokens count.** Most probe tokens are function words and template. A gate keeps the quarter of them with the largest summed vote.
- **Probes find their own kind.** Every file is stored with calibration questions shaped like the probes that will ask for it. They are scored as a separate competition, because pooled with content they took 96.5% of the vote mass at 2% of the gallery. For tools they were the largest lever: Tool-1 74.5% → 87.9% (§9.10).

### 6.4 Normalization: A Score Read Against the Other Candidates

Some files score on almost every probe: the workspace root, or a crate's `lib.rs`. On a shared scale these hubs crowd out the answer. So every score is read against the other candidates' scores on the same probe, as a robust z among the scoring candidates of its own kind, and placed on one band:

```
z(c | x)          = (x − median) / (1.4826 × MAD)
normalized(c | x) = 1000 × −ln P(Z ≥ z) / ln(1 / 0.01)
```

A score of 1,000 is a full hit: by chance, one candidate in 100 would reach it. A candidate reads the same on its first probe as on its thousandth. Files compete within their own kind, and a kind with fewer than eight scoring candidates is read against all kinds [R4].

**Provenance proposes; the model's attention disposes.** On Flash-Next, a reprojection admits whole conversations (a file's reading, a guide, the dialogue) into a pool several times larger than the attended window. The window is then filled with their rounds, ranked by how often the model's own sparse-attention indexer selected their blocks, or would have, as a shadow scan finds. A round scores `base × (1 + h)`, with hit momentum `h ← 0.8 h + d`. The indexer can therefore bring in what provenance missed and retire what the model never reads [R5 §7]. Momentum across a turn's reprojections lifted held-out R@10 from 0.554 to 0.708 over three turns.

### 6.5 Retrieval During Decode: Reprojection, and the Think Block as a Speculative Probe

**The knowledge base, placed in a reserved range.** What provenance selects is placed in a reserved range at the end of the system prompt. It is never placed as turns of a conversation, which the model read as one confused dialogue (§9.12). A file is placed as sections. Each is sealed behind its repository's root listing and its own folder's, so it is computed as a part of the repository, not as the first thing read.

The range changes as the model works. Every 64 decoded tokens, inside the think block as in the answer, the placed sections are rated by how much attention they draw from the model's trained sparse-attention indexer (QSA). A section the indexer has stopped reading leaves, and one standing ready that it reads strongly enters beside the question, after everything already placed. New candidates come from the reasoning itself: once the decode is 64 tokens in, and every 256 after, its last 64 tokens go through the three phases of §6.7. Tools and dialogue are scanned every 64 tokens, from the last 128 tokens' signatures (§6.3). Nothing placed is reordered [R6].

A bounded working set also avoids a known weakness of long windows: models recall content in the middle of a long context worse than content at its ends [Liu et al., *Lost in the Middle*, 2024; 70], and a working set of selected sections has no long middle. This paper does not measure that effect.

**The attention tree.** Sections sealed apart were never computed together, and the model read them so: it found a section's text and credited it to the file beside it (§9.12). The repair is a header. Each section is sealed under one that says what it is: its file and lines, a paragraph of at most 128 tokens the model writes of the section at ingest, and the names it defines. When a range is laid out, the headers of its sections are computed live, in one run.

Three names describe the result (Figure 6-2). The run is the tree's **stem**. Each stored body is a **branch**, prefilled once and reused untouched. The header is the **knot**: the last thing the stem computes before a branch, and the first thing that branch was sealed behind. A branch never sees another file's branch. A file's later sections are sealed behind its earlier ones, and behind nothing else in the store, so what files share passes through the knots. A section that enters costs its own header, about 200 tokens, read on from where the run stood. A stem only reads on, which is why what enters goes last [R7].

The method is to store the bodies and compute the headers. It has three steps, and trains nothing:

1. **At ingest**, a file is cut into sections. For each section of 256 tokens or more, the model reads it alone and writes a paragraph of at most 128 tokens: what it defines, what it is for, what sets it apart from the files beside it. A shorter section uses its file's opening line. The section is then sealed as one piece, knot then text, so the branch's K/V is computed looking at its knot.
2. **At placement**, a section enters its range as its stored K/V. The stem runs on from where it stood through the new section's knot alone, and the rows it computes replace the knot's stored rows on every KV layer the model reads with. Nothing already placed is computed again.
3. **At decode**, attention reads the range as it stands: the knots computed in one another's presence, the branches as they were sealed.

A knot is computed when its section enters, behind every knot its run has read, and is kept while the section stays. **The knot rule:** a knot read live anchors only a branch sealed behind it. Sealed at the head of its branch, it already helps. Computed live at the foot of the stem as well, it helps most. Computed live above a branch that was sealed without it, it reads no better than no knot at all (§9.12).

<figure class="fig">
<svg viewBox="0 0 640 236" role="img" aria-label="Figure 6-2. The attention tree. A live stem runs from the prompt through the header of each placed section to the question. Each stored section body hangs below its header as a branch. The header is the knot: the last thing the stem computes before a branch and the first thing that branch was sealed behind.">
  <text class="ttl" x="16" y="20">Figure 6-2 · The attention tree</text>
  <text class="ttl-sub" x="16" y="36">a live stem of headers; each stored section hangs from its own, the knot</text>
  <rect class="box" x="16" y="56" width="92" height="44" rx="6"/>
  <text class="t-lbl mid" x="62" y="75">Prompt</text>
  <text class="t-dim mid" x="62" y="90">sealed</text>
  <rect class="box weights" x="128" y="56" width="120" height="44" rx="6"/>
  <text class="t-lbl mid" x="188" y="75">Knot A</text>
  <text class="t-dim mid" x="188" y="90">header, live</text>
  <rect class="box weights" x="268" y="56" width="120" height="44" rx="6"/>
  <text class="t-lbl mid" x="328" y="75">Knot B</text>
  <text class="t-dim mid" x="328" y="90">header, live</text>
  <rect class="box weights" x="408" y="56" width="120" height="44" rx="6"/>
  <text class="t-lbl mid" x="468" y="75">Knot C</text>
  <text class="t-dim mid" x="468" y="90">header, live</text>
  <rect class="box c-warn" x="548" y="56" width="76" height="44" rx="6"/>
  <text class="t-lbl mid" x="586" y="75">Question</text>
  <text class="t-dim mid" x="586" y="90">decode</text>
  <rect class="box c-info" x="128" y="124" width="120" height="64" rx="6"/>
  <text class="t-lbl mid" x="188" y="148">Branch A</text>
  <text class="t-dim mid" x="188" y="164">stored K/V</text>
  <text class="t-dim mid" x="188" y="178">sealed behind knot A</text>
  <rect class="box c-info" x="268" y="124" width="120" height="64" rx="6"/>
  <text class="t-lbl mid" x="328" y="148">Branch B</text>
  <text class="t-dim mid" x="328" y="164">stored K/V</text>
  <text class="t-dim mid" x="328" y="178">sealed behind knot B</text>
  <rect class="box c-info" x="408" y="124" width="120" height="64" rx="6"/>
  <text class="t-lbl mid" x="468" y="148">Branch C</text>
  <text class="t-dim mid" x="468" y="164">stored K/V</text>
  <text class="t-dim mid" x="468" y="178">sealed behind knot C</text>
  <path class="ax" d="M108 78 H128 M248 78 H268 M388 78 H408 M528 78 H548 M188 100 V124 M328 100 V124 M468 100 V124"/>
  <text class="t-dim" x="16" y="212">stem: computed live in one run, about 200 tokens a section, whatever the context's depth</text>
  <text class="t-dim" x="16" y="228">branches: prefilled once at ingest, reused untouched, never computed in one another's presence</text>
</svg>
</figure>

**The model's thoughts fetch the answer's context, then leave no trace.** The think block is a probe that runs ahead of the answer, chooses the answer's context, and never enters memory. Each boundary inside it reprojects from what the model has just reasoned, and the reprojection on `</think>` assembles the answer's working set from the whole thought. When the turn is sealed, the thought's K/V is dropped and the exchange is re-prefilled without it (§5). By the first answer token, everything the model thought has steered the context. The projection records of the 128-question battery show it (§9.12):

**Figure 6-3 · The reasoning brings in the answer's file** — an answer file in the knowledge base at the opening and at the first answer token, per arm (§9.12 defines them). D1, B0 and B1 hold the opening's placement through the reasoning; C0 and C1 reproject.

| Arm | At the opening | At the first answer token |
|---|---:|---:|
| D1 | 61.7% | 61.7% |
| B0 | 61.7% | 61.7% |
| B1 | 61.7% | 61.7% |
| C0 | 60.9% | 78.9% |
| C1 | 61.7% | 83.1% |

Updating the working set often does not change the bound of §11.2. Each update selects at most B tokens, so reprojection changes what the updates aim at, not the bound. Re-selecting during reasoning lets later reasoning be decoded against what the earlier reasoning reached for; §9.12 measures what that is worth.

### 6.6 The Signature and the Resident Gallery

§6.7 describes the production signature, which keeps three layers unfolded. The ranking figures of §9.10–§9.12 were measured on a folded one, `WideQSig`: each token's `sign(Q)` folded by XOR over every attention layer into three groups, 192 bytes a token. Signatures cover content tokens only, never the template's structural tokens, which all look alike, and are saved beside the turn's K/V at its seal.

The first GPU version uploaded the signatures again for every scan, and that was its bottleneck. They now stay **resident in VRAM**, in a paged gallery modelled on the KV cache: 32-token pages, a free-list pool, and a table of resolved pointers the kernel reads in place. Its warm and cold tiers are the substrate's stored signatures.

The scan runs on INT8 tensor cores (`mma.m16n8k32.s8`), from sm_80, over the stored signs and level bits, checked against a CPU reference. In its kernel benchmark on the RTX PRO 5000 it reads a million gallery tokens against 256 probe tokens at three layers in 2.30 ms. Over folded signatures, 1-bit tensor cores (`BMMA.88128.XOR.POPC`, sm_75–sm_89) scan a 591K-token gallery in ~9.5 ms on the RTX 4090 Laptop GPU, **bit-identical** to the INT8 path under an adversarial parity test; Blackwell dropped the 1-bit instruction. On the RTX PRO 5000's 36.1M-token gallery of folded signatures, with sixteen sessions in flight, 1,277 reprojections scanned in a median 83 ms (p90 182 ms; [R8]), every 64 decoded tokens and off the decode's critical path.

### 6.7 Selection in Three Phases: Lock, Cut, Order

A folded signature and summed votes throw useful evidence away, and reading raw Q against the content's own keys showed what [R9], [R10]. First, questions that span files are answered in the middle layers, which the fold had XORed into a group that agreed no better than chance. Second, one bit a dimension loses track of the dimensions that dominate. Third, a true hit is a line and a false hit is a spike. The strongest evidence for a true hit is an ordered run of agreeing tokens, and for a false one a lone peak; counting tokens in any order cannot tell them apart (Figure 6-4).

The signature therefore keeps three single layers unfolded. On the production model these are L15, where cross-file questions are answered, and the top two, where a question finds the one file it is about. For each token it stores every dimension's sign, a magnitude bit per group of dimensions, each head's scale, and the token's identity: 256 bytes in all [R11]. Q and K are both taken before rotation, so a match is by content and never by position. Little is lost in the keeping: with a question's Q rebuilt from its signature alone, attention over every key of a 390-file knowledge base put the answer file first for 13 of 16 held-out questions, against 14 for the raw Q (the best reading of each, on Flash-Next).

The ordered run is a pattern one can see. Figure 6-4 sets one held-out question (*When several prompts wait to be processed in one group, how is the budget divided between them, and why is background file ingestion divided differently from chat?*) against the document that answers it and three picked at random, captured on Flash-Next at layers 15, 43 and 47. The question's tokens meet the answer's in order, on the document's words *why background ingest is divided differently from*, and all three layers lock on the same stroke. The others give texture, and the one beside it a dense patch of agreement in no order.

<figure class="fig">
<svg viewBox="0 0 640 412" role="img" aria-label="Figure 6-4. One question's tokens against four files, one file a tile. In each tile the upper map shows the agreement of every question token with every file token, strongest where the three layers agree together, and the lower map shows the same after a filter that keeps only ordered runs. In the framed tile, the file that answers the question, a solid diagonal stands out; the three files picked at random show only scattered texture, one of them with a dense patch of agreement in no order.">
  <text class="ttl" x="16" y="20">Figure 6-4 · The answer is a diagonal</text>
  <text class="ttl-sub" x="16" y="36">one question against four files · framed: the file that answers it · the rest picked at random</text>
  <image class="for-print" href="/img/papers/phase_lock.png" x="16" y="52" width="608" height="318.8"/>
  <image class="for-screen" href="/img/papers/phase_lock_colour.png" x="16" y="52" width="608" height="318.8"/>
  <rect class="frame" x="323.4" y="216.7" width="304.6" height="158.1"/>
  <text class="t-dim for-print" x="16" y="391">upper map: question tokens (down) × file tokens (across), dark where all three layers agree</text>
  <text class="t-dim for-screen" x="16" y="391">upper map: question × file tokens · red L15, green L43, blue L47 · white where all three agree</text>
  <text class="t-dim" x="16" y="405">lower map: the same, keeping only ordered runs, seven tokens long · one scale for all four</text>
</svg>
</figure>

One filter finds the stroke. Each question token's agreements are read in units of their own spread, so a token that agrees with everything, as a question's framing does, counts for little. Then, at every pair, the seven agreements along the diagonal are summed and the seven along the opposite diagonal are subtracted. A loud row, a loud column or a smooth patch lies on both and cancels; only an ordered run survives.

The idea has a precedent in this system's first version, which scored a run of L consecutive agreeing probe tokens as L², so that sustained agreement outweighed scattered hits [R24 §6.2]. The phase lock makes that exact: the run must hold its order on the section's side as well as the question's.

The knowledge base is selected over these signatures in three phases, each a kernel on the card: lock, cut, order. Phase 1 reads the resident gallery; phases 2 and 3 read only the shortlist's pages, copied in for the launch. The host reads back each phase's raw scores and joins them [R12]:

1. **Phase locks shortlist.** Set the question's tokens against a section's in a matrix, and a lock is a diagonal run: consecutive question tokens agreeing with consecutive section tokens, their filtered seven-pair mean, summed over the three layers, staying two standard deviations above chance. A section scores its largest run, and a file its best section. That score is joined with the file's longest exact match of the question's tokens, each weighted by how rare it is. The signatures carry their token ids, so this needs no other lookup. Each question keeps its 50 best files. Scoring 16 questions against 3.0 million section tokens is one launch of 91 ms on the RTX PRO 5000.
2. **Reverse attention cuts.** Let the content ask the question. Every stored signature of a shortlisted file is a query against the question's keys, which the turn's own prefill has just computed. This is an attention hit, the content's Q as its signature keeps it against the question's K, **without reading any of the content's K/V**. Attention in the usual direction needs the keys of everything it considers: over a pool of 300 files, 3.4 million a question, read from disk [R9 §4]. Turned around, it needs only the question's keys and the 256-byte signature stored for every token. A file is therefore judged by attention while its K/V stays cold, and phase 3 fetches stored keys only for the files that pass. It is the weaker ranker, first on 8 of those 16 questions where forward attention was first on 14, so it cuts and does not order. The score, standardised across the shortlist and joined with phase 1's at half weight, cuts the files below the shortlist's mean; about half survive, 25.5 files a question on the battery.
3. **Forward attention orders.** The question's Q attends to the survivors' stored keys, one layer of them requantized to Q2_K, cached on the host and staged on the card for the launch. One layer at Q2_K placed as many answers as two layers of the stored keys, 14 of 16. The kernel multiplies the 2-bit codes as they lie and never widens a key. In its benchmark, with the keys on the card, 16 questions against 6.6 million section tokens take 3.9 ms on the RTX PRO 5000. The mean of the question's three hardest-attending tokens, joined with the cut score and less the file's size, orders sections into the range's budget in rounds: each file's best section before any file's second.

What raised the hit rate was swept on 102 tuning questions and read on the battery's 128, which no dial was fitted to:

- **The exact match is the lever.** A direct question's phrase naming a function locks with the signature line of any function, a run of ten tokens, while the identifier's own run is three to six. Joined with exact matches the lock puts an answer file among its best five for 60 of the battery's 128 questions against 37, and among its best fifty for 100 against 69.
- **The question is read by its last 64 tokens.** A user half ends with what is asked; what frames it is the same for every question it frames. Read by its head, the battery's own 30-token instruction took the answer file's placement from 39 questions of 128 to 27.
- **The cut reads phase 1's evidence too.** Cutting on reverse attention alone kept an answer for 77 of the 94 the live shortlist held and placed 64 of 128; cutting on both places 74.
- **Breadth before depth.** Filling the range a section a file, rather than a whole file at a time, placed an answer for 85 of the 128 against 80 in a 57,344-token budget, and for 72 against 52 in 16,384.
- **Calibration questions stay out of the lock.** Locked beside each section's content they cost placements at every setting (23 of 128 at production's).
- **The reasoning widens the range.** The first reading fills the range, so a reprojection could only reorder what the question alone found: on the battery of 2026-12-13 the memory placed an answer file for 60.4% of answers at the opening and the same 60.4% at the first answer token. Now the reasoning selects too. Once the decode is 64 tokens in, and every 256 after, its last 64 tokens go through the same three phases, and the best of what they find enters the range beside the question, a new branch on the stem (§6.5).

Selection asks little of the card. The gallery holds the knowledge base once, at about 44% of its tokens, two for each group of near-duplicates in a section; the pages phases 2 and 3 read, signatures and keys alike, are staged for the launch and given back when it returns.

Under the swept formulas a question's first reading places an answer file inside a 57,344-token budget for 85 of the battery's 128 questions, against 40 under the phases' first settings. These counts are from the selection probe, which moves by about three placements from run to run. Production's range now places 180,224 tokens, and what it holds in the battery is Figure 6-3.

---

## 7. Unbounded Three-Tier Paged Context

The context is paged in 32-token blocks across three tiers (Figure 7-1). The blocks line up with turn and system-prompt boundaries, so attention sinks stay inside their own block, a refresh starts on a clean boundary, and promotion moves whole units. Each block's KV heads choose their K and V formats at seal, four sub-bands a head, each with its own format and scale. The choices are recorded in the block's own head record on the device, which the paged attention kernels read in place, one read per tile.

A slot's positions are not its tokens: the unused part of a reserved range is a hole, and both the K/V and the index place what follows past it. Under the attention tree (§6.5) a placed section is two things in the slot. The blocks of its knot are computed on the stem and held hot with the run that made them. The blocks of its branch are stored K/V, promoted and demoted across the tiers as any sealed unit is.

<figure class="fig">
<svg viewBox="0 0 640 214" role="img" aria-label="Figure 7-1. The three tiers. VRAM hot holds the working set, attended at full speed. RAM warm holds recent history in CPU arenas, promoted to hot on demand. Disk cold is the append-only redo log holding every sealed turn's K/V, tokens and signatures. Selected blocks are promoted to hot; hot blocks migrate to warm on the persistence thread; every sealed turn is written to the log. Under full attention every block is read every step; under provenance selection a step reads at most its budget, from any tier.">
  <text class="ttl" x="16" y="20">Figure 7-1 · Three tiers, one budget</text>
  <text class="ttl-sub" x="16" y="36">a step reads at most its budget of blocks, from any tier, however deep the history</text>
  <rect class="box weights c-crit" x="16" y="58" width="184" height="78" rx="6"/>
  <text class="t-lbl mid" x="108" y="80">VRAM · hot</text>
  <text class="t-dim mid" x="108" y="98">the working set</text>
  <text class="t-dim mid" x="108" y="114">attended at full speed</text>
  <rect class="box c-warn" x="228" y="58" width="184" height="78" rx="6"/>
  <text class="t-lbl mid" x="320" y="80">RAM · warm</text>
  <text class="t-dim mid" x="320" y="98">recent history, CPU arenas</text>
  <text class="t-dim mid" x="320" y="114">promoted on demand</text>
  <rect class="box c-info" x="440" y="58" width="184" height="78" rx="6"/>
  <text class="t-lbl mid" x="532" y="80">Disk · cold</text>
  <text class="t-dim mid" x="532" y="98">append-only redo log</text>
  <text class="t-dim mid" x="532" y="114">K/V, tokens, signatures</text>
  <path class="ax" d="M200 90 H228 M412 90 H440 M228 108 H200 M440 108 H412"/>
  <path class="t-dim" d="M228 90 l-6 -3.5 v7 z M440 90 l-6 -3.5 v7 z M200 108 l6 -3.5 v7 z M412 108 l6 -3.5 v7 z"/>
  <text class="t-dim" x="16" y="160">→ hot blocks migrate down on the persistence thread; every sealed turn is logged</text>
  <text class="t-dim" x="16" y="176">← provenance-selected blocks are promoted to hot (elevate_to_hot)</text>
  <text class="t-dim" x="16" y="198">full attention reads every block every step · provenance selection reads at most B</text>
</svg>
</figure>

**Cold blocks are read only when selected.** Under full attention every later token reads the oldest blocks. Under provenance selection a cold block is read only by the steps that select it, and the budget caps how many any step takes. A relevant block can still be selected at any depth, and then contributes its full error, so the quality of cold storage sets part of the theorem's constant. That is why blocks reach cold storage quantized from refreshed, prefill-quality activations.

**The log stores K/V, not tokens.** Under provenance selection, prefilling a turn's tokens again does not reproduce its stored K/V, because the original activations were computed against the working set selected at the time. A store of tokens alone would therefore raise $\varepsilon_{\text{hot}}$. The redo log (segment files under `substrate/`) holds each sealed turn's K/V, its tokens and its signatures; the system prompt's template runs are rebuilt live (§5.1). If a turn's K/V is lost, its tokens still keep the text. Layers that can be ingested again are, and dialogue K/V is not recomputed. A substrate is valid only for the model whose K/V it holds (§9.13).

The warm tier is ordinary pageable CPU memory, because pinned host memory is reserved for the experts. Host threads copy a warm block into a small pinned ring, and it is scattered from there into its VRAM slots. The rate is the lower of the link's and the host copy's: 6.2 GB/s for a whole lift on the RTX PRO 5000 [R13].

---

## 8. Native Quantized Inference Kernels

### 8.1 The OOM Problem That Forced the Solution

Standard matrix-multiply (GEMM) libraries (cuBLAS, CUTLASS default paths) dequantise weight matrices to BF16 before execution. For a 30B model during prefill:

```
Quantized weights:    ~18GB stored  (Q4_K_M)
Dequantized BF16:     ~60GB materialised
```

On 16 GB this runs out of memory at once. The kernels here therefore dequantise inside the multiply itself, in registers, and never build the BF16 copy. The saving holds on every card. Weights stay at their stored size, and the memory a dequantised path would spend is left to the context, which the KV cache's own quantization (§5) then multiplies (§9.6.9).

### 8.2 Greedy Decomposition

With prefill and decode mixed, an expert may receive anywhere from 1 to 500+ tokens in a wave step. Benchmarking found the tensor-core tile faster than GEMV or pipelined GEMM at every count, one and two tokens included. Greedy decomposition therefore covers any count exactly: 32-token tensor-core tiles, one 16-token tile where it fits, and one tile sized at run time for what is left, with no padding (Figure 8-1). Throughput is smooth from 1 to 500 tokens, and a layer's routed experts share one grouped launch at a tile width chosen for its load.

<figure class="fig">
<svg viewBox="0 0 640 120" role="img" aria-label="Figure 8-1. Greedy decomposition of 500 tokens: fifteen 32-token tensor-core tiles, one 16-token tile and a 4-token remainder tile, exactly 500 with no padding.">
  <text class="ttl" x="16" y="20">Figure 8-1 · 500 tokens, tiled exactly</text>
  <text class="ttl-sub" x="16" y="36">every tile on tensor cores · the last sized at run time · no padding</text>
  <rect class="b0" x="16" y="50" width="575" height="30"/>
  <rect class="b1" x="592" y="50" width="18.2" height="30"/>
  <rect class="b2" x="611.2" y="50" width="4.8" height="30"/>
  <text class="tick mid" x="303" y="96">15 × 32</text>
  <text class="tick" x="586" y="96">16 + 4</text>
  <g class="legend">
    <rect class="b0" x="16" y="102" width="10" height="9"/><text x="30" y="110">32-token tiles</text>
    <rect class="b1" x="140" y="102" width="10" height="9"/><text x="154" y="110">16-token tile</text>
    <rect class="b2" x="250" y="102" width="10" height="9"/><text x="264" y="110">remainder tile</text>
  </g>
</svg>
</figure>

### 8.3 Fused Sampling Kernel

Temperature, top-k, top-p, repetition, frequency and presence penalties and DRY all run in one kernel, with one launch for every sequence in the wave. The logits stay where the LM head wrote them and are walked five times instead of eight: four radix-select passes and one collecting pass, each applying the penalties as it reads. Only the top-k candidates enter shared memory, and the sampled index is written back. Templates specialise the common combinations, and a generic path handles the rest.

---

## 9. Experimental Evaluation

### 9.1 Evaluation Strategy

No published engine combines unbounded context, per-block KV quantization, provenance indexing and predicted expert streaming, so no other system runs the same workload to compare with. The evaluation does three things instead. (1) It sets every throughput and compression row against the best published figure for the same model and card class (llama.cpp, vLLM, KTransformers, SGLang), and says where ours is aggregate and theirs single-stream (§9.6). (2) It checks the output of every width and engine row, and reports the row only if every session reproduces its reference (§9.8). (3) It removes parts of the system in turn: the expert cache (§4.3, §9.7), selection at depth (§9.11.2), and, in seven memory arms over the system's own codebase, the memory, the seed files and reprojection (§9.12).

### 9.2 Hardware

Three machines, each measured separately; the engine sizes its VRAM partition from the card it finds.

| | RTX 4090 Laptop GPU | RTX 3090 | RTX PRO 5000 Blackwell |
|--|----|----|----|
| VRAM | 16 GB | 24 GB | 72 GB |
| Architecture | Ada, sm_89, native FP8 | Ampere, sm_86, **no native FP8** | Blackwell, sm_120 |
| Host | Core Ultra 9 185H, **32 GB RAM** | i7-10700K, 64 GB RAM | Ryzen 9 9950X3D, 189 GB RAM |
| Host link | PCIe 4.0, **trained ×8**, ~12 GB/s | **PCIe 3.0 ×16**, ~12 GB/s | PCIe 5.0 ×16 |
| Driver model | WDDM | WDDM (GeForce: no TCC) | WDDM for the 2026-10-10 sweep; TCC from 2026-11 |
| Measured | width ladder, engine probes | width ladder, engine probes | width ladder, engine probes and depth to 128K |

The laptop is the design constraint. The RTX 3090 runs the integer-only path, with no native FP8 and a link no faster than the laptop's. The Blackwell card runs the depth sweeps, and holds every model wholly in VRAM but the 284B and Flash-Next (Flash-Next 20.6–24.6K of its 25,088 experts). Its driver moved from WDDM to TCC between its two sweeps, and §9.6 names the sweep each Blackwell row comes from: past the card's capacity WDDM moves VRAM out to host memory and charges system commit for every allocation, where TCC refuses and charges nothing [R14]. Every row is a test in this repository, run one model per `cargo` process with the card to itself; the commands and source rows are in `README.md` and [R15].

### 9.3 Models

Thirteen models, spanning dense, mixture-of-experts, DeltaNet-hybrid and native-sparse latent attention, from 0.5B to 284B parameters. Each runs inside its checkpoint's own native context window, with no position scaling applied.

| Model | Size | Architecture | Weights |
|------|------|--------|------------|
| DeepSeek-V4-Flash-0731 | 284B / 13B active | native-sparse latent attention, MoE | MXFP4_KO |
| Qwen3.8-Flash-Next | 180B / 6B active: a 125B trunk, a 51B n-gram table, a 4B MTP head | hybrid + QSA + MoE, MTP drafter | Q4_KOEXP (72 GB); Q2_KO experts (16 GB, 24 GB) |
| Qwen4-35B-A3B | 35B / 3B active | Flash-Next's architecture at 40 layers: hybrid + QSA + MoE, MTP drafter | Q8_0: `Qwen4-35B-A3B-Uncensored-Q8_0.gguf` (`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`) with the `output.weight` of `Qwen4-35B-A3B-StyleTune.Q8_0.gguf` (`mradermacher/Qwen4-35B-A3B-StyleTune-GGUF`) |
| Qwen3.5-35B-A3B, Qwen3.6-35B-A3B | 35B / 3B active | DeltaNet hybrid + MoE | Q6_K |
| Qwen3-30B-A3B | 30B / 3B active | MoE, 48 layers × 128 experts, top-8 | Q4_K_M |
| Qwen3.8-27B | 27B dense | hybrid | Q6_K/Q8 |
| Qwen3.5-9B, Qwen3.5-0.8B | 9B, 0.8B dense | DeltaNet hybrid | Q6_K |
| Qwen3-8B, Llama-2-7B, Llama-3.2-3B, Qwen2-0.5B | 0.5–8B dense | full attention | Q6_K, Q4_0, Q4_K_M, Q4_0 |

§9.4–§9.5 and §9.10 were measured on Qwen3-30B-A3B at Q4_K_M. The two Qwen3.6-35B hybrid rows of §9.6.1 are variants of Qwen3.6-35B-A3B, AntiLoop's trunk under StyleTune's head, at the int8 loader's Precision and Performance postures.

### 9.4 Quantized Matmul Kernel Benchmarks

The weight formats (**qmatmul**) and the KV formats share one block structure and dispatch. The KV-only formats are validated by the per-block selector instead, because what matters for KV is the fidelity of attention's output, not reconstruction error. Figure 9.4-1 measures the weight kernels on the RTX 4090 Laptop GPU: 200 Criterion.rs samples a format on a 1024×1024 weight at batch 1, with throughput counted in weight elements and no BF16 weight copy at any point. FP8 data formats ran at ~80.5 GiB/s, level with F16's 82.7. They gained nothing, and their uneven spacing suits block-normalised KV worse than integer formats, so FP8 left the KV ladder.

<figure class="fig">
<svg viewBox="0 0 640 302" role="img" aria-label="Figure 9.4-1. Native quantized matmul bandwidth on the RTX 4090 Laptop GPU, GiB per second. F32 84.5, F16 82.7. Q8_0 59.7, Q8_1 59.4, Q8_K 59.6, Q6_K 57.9, Q5_0 58.9, Q5_1 59.8, Q5_K 59.0, Q4_0 59.9, Q4_1 59.6, Q4_K 59.3. Q3_K 34.0, Q2_K 35.0.">
  <text class="ttl" x="16" y="20">Figure 9.4-1 · Quantized matmul bandwidth, no weight copy</text>
  <text class="ttl-sub" x="16" y="36">RTX 4090 Laptop GPU · GiB/s · three tiers: float, integer ≥4-bit, sub-4-bit packing</text>
  <path class="grid" d="M333.3 48 V276 M466.7 48 V276 M600 48 V276"/>
  <path class="grid base" d="M200 48 V276"/>
  <text class="tick" x="190" y="61" text-anchor="end">F32</text><rect class="b0" x="200" y="52" width="375.5" height="11"/><text class="tick" x="581.5" y="61">84.5</text>
  <text class="tick" x="190" y="77" text-anchor="end">F16</text><rect class="b0" x="200" y="68" width="367.5" height="11"/><text class="tick" x="573.5" y="77">82.7</text>
  <text class="tick" x="190" y="93" text-anchor="end">Q8_0</text><rect class="b1" x="200" y="84" width="265.3" height="11"/><text class="tick" x="471.3" y="93">59.7</text>
  <text class="tick" x="190" y="109" text-anchor="end">Q8_1</text><rect class="b1" x="200" y="100" width="264" height="11"/><text class="tick" x="470" y="109">59.4</text>
  <text class="tick" x="190" y="125" text-anchor="end">Q8_K</text><rect class="b1" x="200" y="116" width="264.9" height="11"/><text class="tick" x="470.9" y="125">59.6</text>
  <text class="tick" x="190" y="141" text-anchor="end">Q6_K</text><rect class="b1" x="200" y="132" width="257.3" height="11"/><text class="tick" x="463.3" y="141">57.9</text>
  <text class="tick" x="190" y="157" text-anchor="end">Q5_0</text><rect class="b1" x="200" y="148" width="261.8" height="11"/><text class="tick" x="467.8" y="157">58.9</text>
  <text class="tick" x="190" y="173" text-anchor="end">Q5_1</text><rect class="b1" x="200" y="164" width="265.8" height="11"/><text class="tick" x="471.8" y="173">59.8</text>
  <text class="tick" x="190" y="189" text-anchor="end">Q5_K</text><rect class="b1" x="200" y="180" width="262.2" height="11"/><text class="tick" x="468.2" y="189">59.0</text>
  <text class="tick" x="190" y="205" text-anchor="end">Q4_0</text><rect class="b1" x="200" y="196" width="266.2" height="11"/><text class="tick" x="472.2" y="205">59.9</text>
  <text class="tick" x="190" y="221" text-anchor="end">Q4_1</text><rect class="b1" x="200" y="212" width="264.9" height="11"/><text class="tick" x="470.9" y="221">59.6</text>
  <text class="tick" x="190" y="237" text-anchor="end">Q4_K</text><rect class="b1" x="200" y="228" width="263.5" height="11"/><text class="tick" x="469.5" y="237">59.3</text>
  <text class="tick" x="190" y="253" text-anchor="end">Q3_K</text><rect class="b2" x="200" y="244" width="151.1" height="11"/><text class="tick" x="357.1" y="253">34.0</text>
  <text class="tick" x="190" y="269" text-anchor="end">Q2_K</text><rect class="b2" x="200" y="260" width="155.6" height="11"/><text class="tick" x="361.6" y="269">35.0</text>
  <text class="tick mid" x="200" y="292">0</text>
  <text class="tick mid" x="333.3" y="292">30</text>
  <text class="tick mid" x="466.7" y="292">60</text>
  <text class="tick mid" x="600" y="292">90 GiB/s</text>
</svg>
</figure>

Q3_K and Q2_K run at 40–41% of peak, the cost of non-power-of-two packing.

### 9.5 Quantized Matmul Kernel Accuracy

Each kernel is compared with a reference on a 2048×2048 matrix, batch 1–128, and every format passes at every batch size. The table gives max relative error at batch 1 and 128, and mean absolute difference at 128:

| Accumulator | Q8_0 | Q4_0 | Q6_K |
|---|---|---|---|
| F32 | 0.0016 / 0.0077 / 0.000168 | 0.0025 / 0.0050 / 0.000143 | 0.0031 / 0.0083 / 0.000202 |
| BF16 | 0.0267 / 0.0642 / 0.001952 | 0.0195 / 0.0447 / 0.001651 | 0.0239 / 0.0573 / 0.001921 |
| F8E4M3 | 0.0625 / 0.0944 / 0.010276 | 0.0596 / 0.0826 / 0.010126 | 0.0743 / 0.0918 / 0.010324 |

Against F32 the mean differences sit at 0.00013–0.00022, inside each format's quantization noise. The larger BF16 and E4M3 figures are those formats' 7- and 3-bit mantissas, not kernel error, and max error grows with batch as rounding accumulates over longer reductions.

### 9.6 Throughput, Depth and Compression Across the Fleet

Every figure here is a test in this repository, of one of three kinds. The width ladder (`test_parallel_batched_forwarding*`) runs a ~700-token prompt at several widths and compression levels. The depth gate (`long_context_gate`) runs 4K–128K. The engine probe (`kv_fragmentation`) runs the full conversation engine under load. Every width and engine row checks each session's rewrite against its reference (§9.8). The depth gate checks only that its output is well-formed; quality at depth is measured on its own, by Flash-Next's rewrite reproduced behind 128,897 tokens (§9.6.2) and by C5/C10 against BF16 teacher-forced to 124K (§9.6.8). Sources are in [R15]. **Prefill** is prompt tokens per second. **Decode** is generated tokens per second, **summed across the batch** where a row has more than one context.

#### 9.6.1 Width: what concurrency buys on one card

On the RTX PRO 5000 Blackwell 72 GB, each cell is the model's best validated row across the card's two full sweeps, with the format and width that produced it. The first sweep is build `21c36efbd` under WDDM (2026-10-10, fourteen width gates, 212 rows); the second, marked †, is `3e51cb8c0` under TCC (2026-11-10, [R16]). Qwen4-35B-A3B, the model the daemons now run, was released after both. It has its own gate, marked ‡, on build `e1cc69931` under TCC (2026-12-25, widths to ×16, [R17]).

| Model | Best prefill t/s | Best decode t/s | Best compression |
|---|---:|---:|---:|
| Qwen2-0.5B | 139,750.4 (F16 ×60) | 6,586.7 (BF16 ×60) | — |
| Qwen3.5-0.8B | 84,235.6 (C10 ×10) | 10,805.3 (C8 ×256) | 4.38× (C10) |
| Llama-3.2-3B | 25,575.1 (C10 ×5) | 1,153.9 (C9 ×10) | 4.43× (C10) |
| Llama-2-7B | 11,676.0 (F16 ×8) | 1,675.0 (BF16 ×48)† | 3.56× (Q4_0) |
| Qwen3.5-9B | 12,348.5 (C9 ×5) | 1,607.7 (C8 ×20) | 5.57× (C10) |
| Qwen3-8B | 11,269.1 (F16 ×2) | 632.9 (C8 ×10)† | 5.82× (C10) |
| Qwen3.8-27B | 3,602.6 (BF16 ×4) | 734.3 (C10 ×40) | 5.09× (C10) |
| Qwen3-30B-A3B | 17,019.5 (C5 ×8) | 997.4 (BF16 ×10)† | 5.45× (C10) |
| Qwen3.5-35B-A3B | 19,092.3 (C8 ×5) | 2,869.9 (C10 ×64) | 7.03× (C10) |
| Qwen3.6-35B-A3B | 18,516.5 (C8 ×5) | 2,761.0 (C10 ×64) | 6.43× (C10) |
| Qwen3.6-35B hybrid, Precision | 18,819.9 (C8 ×5) | 2,829.5 (C10 ×64) | 6.47× (C10) |
| Qwen3.6-35B hybrid, Performance | 19,577.9 (C8 ×5) | 2,892.5 (C10 ×64) | 6.45× (C10) |
| Qwen4-35B-A3B‡ | 13,012.7 (BF16 ×4) | 1,933.3 (BF16 ×16) | 6.67× (C10) |
| Qwen3.8-Flash-Next | 7,164.4 (BF16 ×8)† | 1,819.3 (BF16 ×16)† | 7.14× (C10)† |
| DeepSeek-V4-Flash | 1,177.1 (BF16 ×16) | 114.4 (BF16 ×16) | — |

Prefill saturates early, while aggregate decode keeps climbing with width. From BF16 at one session to C10 at sixty-four, Qwen3.5-35B-A3B goes from 230.2 t/s to **2,869.9 t/s** (12.5×) and Qwen3.6-35B-A3B from 476.6 to **2,761.0** (5.8×). Prefill gains about two thirds (10,582.4 → 17,642.4 t/s on Qwen3.6-35B-A3B). This is §4.4's wave batching, measured: one expert load serves every session routed to it. (Llama-2-7B's width ladder has no C10 rung, so its cell shows Q4_0; its C10, 4.81×, is in §9.6.3.)

#### 9.6.2 Depth: throughput does not fall with context

The depth rows here and in §9.6.3 are the RTX PRO 5000's depth sweep of 2026-09-03 [R15 §3.2–§3.5]. Figure 9.6-1 shows how much of its 32K rate each model keeps at 128K.

<figure class="fig">
<svg viewBox="0 0 640 258" role="img" aria-label="Figure 9.6-1. Share of the 32K rate kept at 128K, one context, BF16, RTX PRO 5000. Qwen3.8-Flash-Next keeps 99 percent of prefill and 111 percent of decode. Qwen3.8-27B 28 and 58. Qwen3.5-9B 30 and 48. Qwen3.6-35B-A3B 26 and 49. Qwen3.5-35B-A3B 26 and 47. Qwen3.5-0.8B 25 and 86.">
  <text class="ttl" x="16" y="20">Figure 9.6-1 · What a 4× deeper context costs</text>
  <text class="ttl-sub" x="16" y="36">share of the 32K rate kept at 128K · upper prefill, lower decode · RTX PRO 5000, BF16, coherence task</text>
  <path class="grid" d="M360 50 V232"/>
  <path class="grid base" d="M200 50 V232"/>
  <path class="parity" d="M520 50 V232"/>
  <text class="cat" x="16" y="66">Qwen3.8-Flash-Next</text>
  <text class="cat-sub" x="16" y="79">sparse-attention indexer</text>
  <rect class="us-soft" x="200" y="56" width="316.8" height="10"/>
  <rect class="us" x="200" y="68" width="355.2" height="10"/>
  <text class="t-dim" x="522.8" y="65">99%</text>
  <text class="v-us" x="561.2" y="78">111%</text>
  <text class="cat" x="16" y="96">Qwen3.8-27B</text>
  <rect class="us-soft" x="200" y="86" width="89.6" height="10"/>
  <rect class="us" x="200" y="98" width="185.6" height="10"/>
  <text class="t-dim" x="295.6" y="95">28%</text>
  <text class="t-dim" x="391.6" y="107">58%</text>
  <text class="cat" x="16" y="126">Qwen3.5-9B</text>
  <rect class="us-soft" x="200" y="116" width="96" height="10"/>
  <rect class="us" x="200" y="128" width="153.6" height="10"/>
  <text class="t-dim" x="302" y="125">30%</text>
  <text class="t-dim" x="359.6" y="137">48%</text>
  <text class="cat" x="16" y="156">Qwen3.6-35B-A3B</text>
  <rect class="us-soft" x="200" y="146" width="83.2" height="10"/>
  <rect class="us" x="200" y="158" width="156.8" height="10"/>
  <text class="t-dim" x="289.2" y="155">26%</text>
  <text class="t-dim" x="362.8" y="167">49%</text>
  <text class="cat" x="16" y="186">Qwen3.5-35B-A3B</text>
  <rect class="us-soft" x="200" y="176" width="83.2" height="10"/>
  <rect class="us" x="200" y="188" width="150.4" height="10"/>
  <text class="t-dim" x="289.2" y="185">26%</text>
  <text class="t-dim" x="356.4" y="197">47%</text>
  <text class="cat" x="16" y="216">Qwen3.5-0.8B</text>
  <rect class="us-soft" x="200" y="206" width="80" height="10"/>
  <rect class="us" x="200" y="218" width="275.2" height="10"/>
  <text class="t-dim" x="286" y="215">25%</text>
  <text class="t-dim" x="481.2" y="227">86%</text>
  <text class="tick mid" x="200" y="248">0%</text>
  <text class="tick mid" x="360" y="248">50%</text>
  <text class="tick mid" x="520" y="248">100%</text>
</svg>
</figure>

On Flash-Next the cost per token does not depend on history (Figure 9.6-1). The engine runs its full-attention layers through their trained sparse-attention indexer (QSA), which caps each token's attended set at 2,051 positions, where the hybrids read the whole prefix. The attention kernel shows the difference. It costs the same at shallow depth on both (0.382 ms at 32K on Flash-Next, 0.394 ms at 8K on Qwen3.5-35B). From there to 128K it stays within 6% on Flash-Next, and grows 3.71× for 4× depth on the 35B. Qwen3.5-0.8B keeps 86% of its decode because work that does not depend on depth dominates its step.

The model's output holds too. Flash-Next's speculative head accepts exactly **4.85 tokens a step at every depth from 8K to 128K**. The story is reproduced from behind 128,897 tokens of padding, and on that rewrite task decode keeps 93% from 32K (57.8 → 53.9 t/s) and prefill 96%. The published llama.cpp run of the same model on an RTX 4090 24 GB keeps 63% of prefill and 65% of decode from 6K to 110K [31], so this engine adds no depth-dependent cost of its own. This is the principle §11.2 rests on, measured: a working set bounded independently of depth costs the same at any depth. Here the bound is the model's own trained sparse attention; provenance selection applies the same principle to what the engine places.

#### 9.6.3 Compression: the top level, inline, validated

Each 32-token block is compressed in the gap after the forward that produced it. The table sets C10 against BF16 at 8K, one context, on the RTX PRO 5000 [R15 §3.4]:

| Model | Prefill BF16 / C10 (t/s) | Decode BF16 / C10 (t/s) | C10 compression |
|---|---|---|---:|
| Qwen3-8B | 3,235.1 / 3,212.7 | 42.8 / 41.8 | 6.31× |
| Qwen3-30B-A3B | 3,444.7 / 3,367.6 | 51.2 / 47.2 | 5.94× |
| Llama-2-7B (4K) | 3,684.7 / 3,851.1 | 47.1 / 44.1 | 4.81× |
| Llama-3.2-3B | 6,195.9 / 5,936.8 | 69.9 / 66.1 | 4.62× |

At 8K the top level costs **2–8% of decode for 4.6–6.3×**. Reading quantized K/V costs more as the number of reads grows. At 32K the 9B and the two 35B hybrids pay 27–31% for 6.3–7.5×. At 128K the cache compresses 4.63–7.63× with every block quantized; Flash-Next pays 19% for 6.97×, and the hybrids of 9B and larger, which read the whole prefix, 35–51% (the 0.8B 3%) [R15 §3.5]. C10 prefill runs within 5% of BF16 at every depth and is marginally *faster* at 128K, with fewer bytes to read.

The published alternatives give less for more. llama.cpp's q8_0 cache gives ~1.9× for 35% of decode at 32K and 45% at 64K, and its q4_0 ~3.56× for 39% and 50% [35]. vLLM's FP8 gives 2× [36], and TurboQuant 2.4–3.4× for 20–27% on Qwen3-30B [37]. At 32K the top level holds **nearly 4× q8_0's compression while slowing decode less**.

#### 9.6.4 Against the published record

Figure 9.6-2 sets our aggregate decode, serving concurrent sessions, against the best published llama.cpp single-stream decode for the same model on the same class of card. The Blackwell rows compare our RTX PRO 5000, each at its best validated row of §9.6.1, with published RTX 5090 figures. Aggregate against single-stream is the comparison the llama.cpp record allows, and it answers how much work one card does.

The published aggregates come from other engines on other cards. vLLM serves Qwen3.6-35B-A3B at 449.0 t/s across five concurrent requests on a 96 GB RTX PRO 6000 [41]; this engine serves it at 2,761.0 across sixty-four on a 72 GB card, 6.1×. Strata serves Flash-Next at 63.1 t/s across four on a 12 GB card [49]; here the 16 GB laptop serves eight at 108.5. The published single-card sweeps of the 35B models measure 5–10 concurrent requests [40, 41]; this engine runs them at 64, and Qwen3.5-0.8B at 256.

<figure class="fig">
<svg viewBox="0 0 640 468" role="img" aria-label="Figure 9.6-2. Our aggregate decode against the best published llama.cpp single-stream decode, same model and card class, on a log scale. RTX 3090: Qwen3.5-35B-A3B 11.1 times, Qwen3.6-35B-A3B 8.5, Llama-2-7B 5.8, Qwen3-8B 3.3, Qwen3.8-27B 5.5, Qwen3-30B-A3B 2.6. 16 GB: Qwen3.6-35B-A3B 1.4 to 1.8, Qwen3-8B 3.0, Flash-Next 3.7. Blackwell: Qwen3.5-35B-A3B 14.8, Qwen3.6-35B-A3B 8.3, Flash-Next 37.9, Llama-2-7B 5.6, Qwen3-30B-A3B 4.4, Qwen3-8B 3.2.">
  <text class="ttl" x="16" y="20">Figure 9.6-2 · One card's aggregate decode, against the published record</text>
  <text class="ttl-sub" x="16" y="36">× the best published llama.cpp single-stream decode, same model and card · log scale</text>
  <path class="grid" d="M313.8 46 V440 M398.1 46 V440 M461.9 46 V440 M525.7 46 V440 M610 46 V440"/>
  <path class="parity" d="M250 46 V440"/>
  <text class="cat" x="16" y="62">Qwen3.5-35B-A3B, C10 ×16</text><text class="cat-sub" x="16" y="74">RTX 3090 · 1,228.8 vs 111.2 [28]</text>
  <path class="line-us g-a" d="M250 64 H471.5"/><circle class="dot-us g-a" cx="471.5" cy="64" r="5"/><text class="v-us g-a" x="481.5" y="69">11.1×</text>
  <text class="cat" x="16" y="88">Qwen3.6-35B-A3B, C10 ×16</text><text class="cat-sub" x="16" y="100">RTX 3090 · 1,346.3 vs 157.66 [33]</text>
  <path class="line-us g-a" d="M250 90 H446.9"/><circle class="dot-us g-a" cx="446.9" cy="90" r="5"/><text class="v-us g-a" x="456.9" y="95">8.5×</text>
  <text class="cat" x="16" y="114">Llama-2-7B, BF16 ×48</text><text class="cat-sub" x="16" y="126">RTX 3090 · 934.9 vs 161.89 [27]</text>
  <path class="line-us g-a" d="M250 116 H411.8"/><circle class="dot-us g-a" cx="411.8" cy="116" r="5"/><text class="v-us g-a" x="421.8" y="121">5.8×</text>
  <text class="cat" x="16" y="140">Qwen3-8B, C8 ×10</text><text class="cat-sub" x="16" y="152">RTX 3090 · 383.8 vs 115.3 [28]</text>
  <path class="line-us g-a" d="M250 142 H359.9"/><circle class="dot-us g-a" cx="359.9" cy="142" r="5"/><text class="v-us g-a" x="369.9" y="147">3.3×</text>
  <text class="cat" x="16" y="166">Qwen3.8-27B, C8 ×20</text><text class="cat-sub" x="16" y="178">RTX 3090 · 358.7 vs 65.28 with MTP [30]</text>
  <path class="line-us g-a" d="M250 168 H406.9"/><circle class="dot-us g-a" cx="406.9" cy="168" r="5"/><text class="v-us g-a" x="416.9" y="173">5.5×</text>
  <text class="cat" x="16" y="192">Qwen3-30B-A3B, BF16 ×10</text><text class="cat-sub" x="16" y="204">RTX 3090 · 400.5 vs 153.6 [28]</text>
  <path class="line-us g-a" d="M250 194 H337.9"/><circle class="dot-us g-a" cx="337.9" cy="194" r="5"/><text class="v-us g-a" x="347.9" y="199">2.6×</text>
  <text class="cat" x="16" y="218">Qwen3.6-35B-A3B, C10 ×16</text><text class="cat-sub" x="16" y="230">16 GB · 336.7 vs 183.3 / 249.3 MTP [38]</text>
  <path class="line-us g-b" d="M250 220 H304.1"/><circle class="dot-us g-b" cx="274.1" cy="220" r="4"/><circle class="dot-us g-b" cx="304.1" cy="220" r="5"/><text class="v-us g-b" x="314.1" y="225">1.4–1.8×</text>
  <text class="cat" x="16" y="244">Qwen3-8B, C8 ×10</text><text class="cat-sub" x="16" y="256">16 GB · 308.4 vs 102.7, RTX 4080 [29]</text>
  <path class="line-us g-b" d="M250 246 H351.1"/><circle class="dot-us g-b" cx="351.1" cy="246" r="5"/><text class="v-us g-b" x="361.1" y="251">3.0×</text>
  <text class="cat" x="16" y="270">Flash-Next, BF16 ×8</text><text class="cat-sub" x="16" y="282">16 GB · 108.5 vs 27.5–29, RTX 5080 [32]</text>
  <path class="line-us g-b" d="M250 272 H370.4"/><circle class="dot-us g-b" cx="370.4" cy="272" r="5"/><text class="v-us g-b" x="380.4" y="277">3.7×</text>
  <text class="cat" x="16" y="296">Qwen3.5-35B-A3B, C10 ×64</text><text class="cat-sub" x="16" y="308">Blackwell · 2,869.9 vs 194.0 [34]</text>
  <path class="line-us g-c" d="M250 298 H498"/><circle class="dot-us g-c" cx="498" cy="298" r="5"/><text class="v-us g-c" x="508" y="303">14.8×</text>
  <text class="cat" x="16" y="322">Qwen3.6-35B-A3B, C10 ×64</text><text class="cat-sub" x="16" y="334">Blackwell · 2,761.0 vs 333.6 MTP [38]</text>
  <path class="line-us g-c" d="M250 324 H444.8"/><circle class="dot-us g-c" cx="444.8" cy="324" r="5"/><text class="v-us g-c" x="454.8" y="329">8.3×</text>
  <text class="cat" x="16" y="348">Flash-Next, BF16 ×16, TCC</text><text class="cat-sub" x="16" y="360">Blackwell · 1,819.3 vs 48.02 [42]</text>
  <path class="line-us g-c" d="M250 350 H584.5"/><circle class="dot-us g-c" cx="584.5" cy="350" r="5"/><text class="v-us g-c" x="574.5" y="344" text-anchor="end">37.9×</text>
  <text class="cat" x="16" y="374">Llama-2-7B, BF16 ×48</text><text class="cat-sub" x="16" y="386">Blackwell · 1,675.0 vs 300.40 [27]</text>
  <path class="line-us g-c" d="M250 376 H408.5"/><circle class="dot-us g-c" cx="408.5" cy="376" r="5"/><text class="v-us g-c" x="418.5" y="381">5.6×</text>
  <text class="cat" x="16" y="400">Qwen3-30B-A3B, BF16 ×10</text><text class="cat-sub" x="16" y="412">Blackwell · 997.4 vs 226.1 [39]</text>
  <path class="line-us g-c" d="M250 402 H386.4"/><circle class="dot-us g-c" cx="386.4" cy="402" r="5"/><text class="v-us g-c" x="396.4" y="407">4.4×</text>
  <text class="cat" x="16" y="426">Qwen3-8B, C8 ×10</text><text class="cat-sub" x="16" y="438">Blackwell · 632.9 vs 200.4 [39]</text>
  <path class="line-us g-c" d="M250 428 H357"/><circle class="dot-us g-c" cx="357" cy="428" r="5"/><text class="v-us g-c" x="367" y="433">3.2×</text>
  <text class="tick mid" x="250" y="458">1×</text>
  <text class="tick mid" x="313.8" y="458">2×</text>
  <text class="tick mid" x="398.1" y="458">5×</text>
  <text class="tick mid" x="461.9" y="458">10×</text>
  <text class="tick mid" x="525.7" y="458">20×</text>
  <text class="tick mid" x="610" y="458">50×</text>
</svg>
</figure>

The 16 GB Qwen3.6-35B row sets our streamed Q6_K experts against a 3-bit quant that fits wholly in VRAM and so decodes one stream faster: 1.4–1.8×. Every Flash-Next figure here decodes with the model's own multi-token prediction (MTP) head, part of its 180B. The llama.cpp build in [42] had not implemented it, and the four n-gram speculation modes it tried instead were each slower than plain decoding. In [32] the RTX 5080 gains 24.7 → 27.5–29 t/s from one of them, `ngram-mod`.

#### 9.6.5 The 16GB laptop

The RTX 4090 Laptop GPU with 32 GB of RAM is the constraint the architecture was designed under.

- **A 180B model.** Qwen3.8-Flash-Next (a 125B trunk of 512 experts, a 51B n-gram table and a 4B MTP head; 6B active) runs from a ~88 GB Q2_KO-expert artifact, streaming VRAM → pinned RAM → NVMe, with every rung validating 8/8. One session prefills at 269.1 t/s and decodes at 34.9. Eight decode at **108.5 t/s aggregate**, and C10 at 5.79–5.82× costs 6.6% of that. Every published single-GPU run that states its host uses 64–128 GB of RAM. An RTX 5090 with 128 GB decodes one stream at 48.02 t/s [42], and an RTX 5080 with 64 GB at 27.5–29 [32], the latter with llama.cpp's `ngram-mod` speculation where ours drafts from the MTP head (§9.6.4).
- **A 30B MoE streaming its experts** prefills at **6,139.1 t/s** (Qwen3-30B-A3B, Q8_0 ×20).
- **A 35B MoE serving sixteen.** Qwen3.5- and Qwen3.6-35B-A3B at Q6_K, ~28 GB of weights, serve ×16 at **330.8 and 336.7 t/s aggregate**, C10 at 7.01× and 6.42×. Published 16 GB runs are single-stream at quants that fit resident [38].
- **A small model at workstation rate.** Qwen3.5-0.8B at C8 ×32 prefills at **46,056.8 t/s**, above the RTX 3090's 42,982.2 on the same rung, and decodes at **3,810.7 t/s aggregate**.

C10 compresses Qwen3.5-35B-A3B to 7.03× on the laptop, on the RTX 3090 and on Blackwell alike (7.01× at the laptop's ×16): the same selector and thresholds make the same decisions on different GPUs and links.

#### 9.6.6 A 284B model on one GPU

DeepSeek-V4-Flash (284B total, 13B active) runs on one RTX PRO 5000 72GB with sixteen concurrent sessions, at **1,177.1 t/s prefill and 114.4 t/s aggregate decode**, build `21c36efbd`. The best published single-GPU prefill for the model is 748.4 t/s (RTX PRO 6000 Max-Q, all experts on the CPU, 8K) [43]. The best published single-GPU decode is 28 t/s (RTX 5090, KTransformers + SGLang, INT4 experts on the CPU) [44]. Every published run holds the routed experts in host RAM, as this one does. The aggregate is 4.1× that decode, and the prefill is above every published single-GPU figure for the model.

#### 9.6.7 Where published engines lead

Single-stream decode on a model that fits wholly in VRAM is llama.cpp's strength. A 3-bit Qwen3.6-35B-A3B resident on a 16 GB card decodes one stream at 183.29 t/s (249.33 with MTP) [38], where our sixteen-session aggregate with Q6_K experts streamed is 336.7: more work in total, less per stream. vLLM prefills Qwen3.6-35B-A3B at 41,105 t/s on an RTX PRO 6000 [41], against 10,582.4 here at one session.

Strata's single-session benchmark on an RTX 5090 [49] is the closest contest. We replayed it through the conversation engine at C5 (`kv_fragmentation::qwen38_flash_next_strata`, median of three). Ours leads prefill at 4K, 5,794.4 t/s against 4,269.8, and trails decode: 168.4 / 159.1 / 125.3 t/s against 179.4 / 175.7 / 165.0 at 4K / 32K / 128K, which is 94%, 91% and 76% of Strata. Both cards sit on PCIe 5.0 ×16. The gap is the cost of checking a draft, not the quality of the drafts: our MTP head commits 2.7–3.2 tokens a step on these prompts against Strata's ~2.7, and a step costs 17.1–19.3 ms here against its ~14–15 [R15 §6.5].

#### 9.6.8 Output fidelity against depth

Throughput shows that compression is cheap. It does not show how far compression moves the output, or whether that grows with how much a step reads. This test does. At each depth, four random codes are spread through filler text and asked back at the end. The prompt is prefilled and sealed at the mode's level, and the answer is read back teacher-forced against BF16 over the same prefix (Figure 9.6-3; `batch_test::fidelity`; [R18]).

<figure class="fig">
<svg viewBox="0 0 640 246" role="img" aria-label="Figure 9.6-3. Mean KL divergence from BF16, in nats, against context depth, RTX PRO 5000. Flash-Next at C10: 5.9e-2 at 4K, 3.0e-2 at 16K, 1.08e-1 at 64K, 1.16e-1 at 124K. Flash-Next at C5: 9.8e-3, 1.1e-2, 2.1e-2, 7.6e-3. Qwen3.5-9B at C10: 6.5e-3, 1.2e-3, 1.7e-3, 3.5e-3. Qwen3.5-9B at C5: 6.6e-3, 1.0e-3, 9.4e-4, 3.6e-3. Qwen3-8B at C10 to 32K: 3.2e-2, 1.1e-2, 3.9e-2.">
  <text class="ttl" x="16" y="20">Figure 9.6-3 · Divergence from BF16 against depth</text>
  <text class="ttl-sub" x="16" y="36">mean KL, nats, teacher-forced needle answer · log scales · each line labelled at its end</text>
  <path class="grid" d="M210 197.5 H600 M210 136 H600 M210 74.5 H600"/>
  <path class="grid base" d="M210 52 V216"/>
  <text class="tick" x="204" y="200.5" text-anchor="end">1e-3</text>
  <text class="tick" x="204" y="139" text-anchor="end">1e-2</text>
  <text class="tick" x="204" y="77.5" text-anchor="end">1e-1</text>
  <path class="line-them" d="M220 88.6 L340 106.7 L460 72.5 L517.2 70.5"/>
  <path class="line-us" d="M220 136.5 L340 133.5 L460 116.2 L517.2 143.3"/>
  <path class="line-us dash" d="M220 147.5 L340 192.6 L460 183.3 L517.2 164"/>
  <path class="line-us" opacity=".45" d="M220 147.1 L340 197.5 L460 199.1 L517.2 163.3"/>
  <path class="line-them dash" d="M220 104.9 L340 133.5 L400 99.7"/>
  <text class="t-them" x="525" y="74.5">Flash-Next C10</text>
  <text class="t-flat" x="525" y="147">Flash-Next C5</text>
  <text class="t-flat" x="525" y="160">Qwen3.5-9B C10</text>
  <text class="t-flat" x="525" y="172" opacity=".6">Qwen3.5-9B C5</text>
  <text class="t-them" x="404" y="110">8B C10, to 32K</text>
  <text class="tick mid" x="220" y="232">4K</text>
  <text class="tick mid" x="340" y="232">16K</text>
  <text class="tick mid" x="400" y="232">32K</text>
  <text class="tick mid" x="460" y="232">64K</text>
  <text class="tick mid" x="517.2" y="232">124K</text>
</svg>
</figure>

Top-1 agreement with BF16 is 95.8–100% in every cell, with run-to-run spread 0 on the 8B and 9B and at most 4.3e-5 on Flash-Next. Where attention reads the whole prefix, divergence does not grow across a 30× range of depth: the exposure §11.2 bounds grows, the output error does not (§11.1). On Flash-Next at C5, the level production seals at, it is no higher at 124K than at 4K (7.6e-3 against 9.8e-3), and within 2.1e-2 between. C10 is the one series that grows, about 2×, the price of its extra compression on a model whose attention selects. At C0 Flash-Next sits below every series drawn: 2.2e-4 nats at 4K, 1.3e-4 at 16K, 4.4e-4 at 64K and 1.4e-4 at 124K.

#### 9.6.9 Memory: what keeps a large context on one card

The native kernels keep weights at their stored size (§8.1), and per-block quantization keeps every sealed block at the format its own error allows (§5). Both leave the card to the context. The table shows Flash-Next at each level in the batched forward gate ([R15 §3.6], RTX PRO 5000, the 2026-11-10 sweep, every row validated):

| Level | Compression | Prefill ×2 (t/s) | Decode ×2 (t/s) |
|---|---:|---:|---:|
| C0 | 2.22× | 5,033.6 | 468.9 |
| C5 | 4.15× | 5,903.2 | 466.8 |
| C8 | 5.52× | 5,942.2 | 436.2 |
| C10 | 7.14× | 5,936.9 | 429.8 |

From C0 to C10 the cache shrinks 3.2× further for 8% of decode; C5, the level everything is sealed at, holds 4.15× the tokens of BF16 at C0's throughput.

**The substrate.** The substrate is the store itself, and the dialogue and every ingest layer in it seal at C5. On 2026-11-23, with Flash-Next serving an earlier run of the battery on the RTX PRO 5000, the redo log held 103 segments, 409 GiB, ≈ 8.0 KB on disk per resident token with every record included, and the galleries held 54.7M signature tokens over 29,747 turns and 7,830 code files.

A census of the K/V (`GET /v1/kv/census`, [R19]) finds 16,006,522 chunks holding 42.1M tokens over Flash-Next's 12 K/V layers. They take 275.3 GiB, where BF16 would take 976.7 GiB: **3.55×**. By lead format 68.7% of chunks are Q4_0, 18.8% Q4_1, 10.5% Q5_0 and 1.3% Q8_0. V compresses furthest: 46% of its sub-bands are Q1_S, Q2_A or Q2_S, while no K sub-band falls below Q4_0.

**The span.** The daemon reserves one contiguous span per card and divides it between persistent tensors, KV regions, a per-wave transient tier and expert weights, with an elastic boundary between the KV side and the experts (§10.2; Figure 9.6-4). Behind it the warm tier holds 14.4 GiB of payload in host RAM.

<figure class="fig">
<svg viewBox="0 0 640 128" role="img" aria-label="Figure 9.6-4. The RTX PRO 5000's 68.1 GiB span at rest with Flash-Next loaded, in span order: dense weights 5.3 GiB, recurrent state 4.9, 6.9 GiB for the KV side, the transient tier and held index pages, then the expert zone, 51.0, across the elastic boundary.">
  <text class="ttl" x="16" y="20">Figure 9.6-4 · The span at rest</text>
  <text class="ttl-sub" x="16" y="36">RTX PRO 5000, 72 GB, Flash-Next · 68.1 GiB · the KV–expert boundary moves under load</text>
  <rect class="b1" x="16" y="50" width="45.7" height="32"/>
  <rect class="b2" x="62.7" y="50" width="42.2" height="32"/>
  <rect class="q2" x="105.9" y="50" width="60.3" height="32"/>
  <rect class="b0" x="167.2" y="50" width="448.8" height="32"/>
  <path class="parity" d="M166.7 44 V88"/>
  <text class="t-lbl t-on" x="176" y="71">Expert zone · 51.0 GiB</text>
  <text class="tick mid" x="38.9" y="100">dense 5.3</text>
  <text class="tick mid" x="83.8" y="114">state 4.9</text>
  <text class="tick mid" x="136" y="100">KV side 6.9</text>
  <text class="t-them" x="172" y="126">← elastic boundary</text>
</svg>
</figure>

**Under load.** We sampled an earlier run of the battery, on Flash-Next, every five seconds while its answers were in flight ([R20], 6,786 loaded samples). VRAM is the newest wave's accounting by tenant, and tokens are counted by format over everything resident in VRAM, at 24.9 KB a token in BF16. The KV figure is the size of the arenas the span holds, which is at least the payload in them, so the compression read against it is a floor.

<figure class="fig">
<svg viewBox="0 0 640 324" role="img" aria-label="Figure 9.6-5. The card's memory by tenant over the battery's 10.2 hours, stacked, in GiB: dense 5.3 GiB on average, 5.3 at peak, experts 36.0 GiB on average, 50.1 at peak, KV 6.2 GiB on average, 11.2 at peak, activations 0.4 GiB on average, 3.7 at peak, state 15.5 GiB on average, 23.1 at peak; with 8.5 answers in flight on average and 16 at most.">
  <defs>
    <pattern id="hatch-0" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="4" height="4" fill="#fff"/><rect width="1.7" height="4" fill="#1c1c1c"/></pattern>
    <pattern id="hatch-2" width="4" height="4" patternUnits="userSpaceOnUse"><rect width="4" height="4" fill="#fff"/><circle cx="2" cy="2" r="1.05" fill="#1c1c1c"/></pattern>
    <pattern id="hatch-3" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)"><rect width="5" height="5" fill="#fff"/><rect width="0.9" height="5" fill="#626262"/></pattern>
  </defs>
  <text class="ttl" x="16" y="20">Figure 9.6-5 · The card under the battery</text>
  <text class="ttl-sub" x="16" y="38">GiB each tenant of the span held, stacked · answers in flight on the right scale</text>
  <path class="grid" d="M56 250.3 H584 M56 220.6 H584 M56 190.9 H584 M56 161.1 H584 M56 131.4 H584 M56 101.7 H584 M56 72 H584"/>
  <text class="tick" x="48" y="283.5" text-anchor="end">0</text>
  <text class="tick" x="48" y="253.8" text-anchor="end">10</text>
  <text class="tick" x="48" y="224.1" text-anchor="end">20</text>
  <text class="tick" x="48" y="194.4" text-anchor="end">30</text>
  <text class="tick" x="48" y="164.6" text-anchor="end">40</text>
  <text class="tick" x="48" y="134.9" text-anchor="end">50</text>
  <text class="tick" x="48" y="105.2" text-anchor="end">60</text>
  <text class="tick" x="48" y="75.5" text-anchor="end">70</text>
  <path class="grid base" d="M56 280 H584"/>
  <path class="grid" d="M56 72 V280 M144 72 V280 M232 72 V280 M320 72 V280 M408 72 V280 M496 72 V280 M584 72 V280"/>
  <text class="tick mid" x="56" y="296">0</text>
  <text class="tick mid" x="144" y="296">2</text>
  <text class="tick mid" x="232" y="296">4</text>
  <text class="tick mid" x="320" y="296">6</text>
  <text class="tick mid" x="408" y="296">8</text>
  <text class="tick mid" x="496" y="296">10</text>
  <text class="tick mid" x="584" y="296">12</text>
  <text class="t-dim mid" x="320" y="314">hours into the battery</text>
  <path class="q4" d="M58 264 503 264 503 280 58 280 Z"/>
  <path class="q1" d="M58 158 63 177 68 179 72 181 100 181 105 175 110 161 114 161 119 163 124 163 129 166 147 166 152 169 157 170 183 170 219 136 222 142 227 143 231 141 236 148 241 149 246 149 250 152 255 151 260 152 264 152 269 150 274 147 278 148 283 156 288 162 292 162 297 164 302 173 306 171 311 171 316 169 320 160 325 154 330 153 334 155 344 157 348 157 353 147 358 146 367 164 372 158 377 144 381 150 386 148 391 152 395 150 400 147 405 142 409 144 414 150 419 143 423 145 428 146 433 145 437 146 442 144 447 144 451 147 456 144 461 145 465 145 470 146 475 148 479 149 484 145 489 145 493 146 498 149 503 149 503 264 58 264 Z"/>
  <path class="h0" d="M58 139 63 152 68 156 72 158 77 159 82 159 86 154 91 155 96 157 100 159 105 156 110 144 114 145 119 147 124 146 129 144 133 148 138 148 143 150 147 148 152 148 157 151 171 151 175 153 180 150 183 155 219 123 222 126 227 128 231 125 236 129 241 131 246 132 250 132 255 131 260 134 264 135 269 133 274 130 278 130 283 139 288 146 292 145 297 147 302 156 306 152 311 151 316 147 320 142 325 138 330 136 334 137 339 136 344 140 348 139 353 129 358 129 362 136 367 146 372 144 377 127 381 131 386 132 391 135 395 131 400 129 405 126 409 127 414 130 419 126 423 128 428 127 433 127 437 128 442 127 447 128 461 128 465 127 470 128 475 130 479 130 489 126 493 128 498 130 503 131 503 149 498 149 493 146 489 145 484 145 479 149 475 148 470 146 465 145 461 145 456 144 451 147 447 144 442 144 437 146 433 145 428 146 423 145 419 143 414 150 409 144 405 142 400 147 395 150 391 152 386 148 381 150 377 144 372 158 367 164 358 146 353 147 348 157 344 157 334 155 330 153 325 154 320 160 316 169 311 171 306 171 302 173 297 164 292 162 288 162 283 156 278 148 274 147 269 150 264 152 260 152 255 151 250 152 246 149 241 149 236 148 231 141 227 143 222 142 219 136 183 170 157 170 152 169 147 166 129 166 124 163 119 163 114 161 110 161 105 175 100 181 72 181 68 179 63 177 58 158 Z"/>
  <path class="q2" d="M58 137 63 150 68 153 72 155 77 155 82 157 86 153 96 153 100 156 105 153 110 142 114 143 119 144 129 142 133 144 138 147 143 148 147 146 152 146 157 148 161 149 166 149 171 148 175 151 180 149 183 153 219 122 222 125 227 127 231 125 241 131 255 131 260 134 264 134 269 133 274 130 278 129 283 138 288 144 292 144 297 146 302 154 306 151 311 150 316 146 325 137 330 135 334 136 339 135 344 139 348 138 353 129 358 129 362 135 367 145 372 143 377 126 381 130 386 132 391 133 395 130 405 126 409 126 414 130 419 126 423 127 433 127 437 128 442 127 447 128 451 127 456 127 461 128 465 126 475 130 479 129 484 127 489 126 493 127 498 129 503 130 503 131 498 130 493 128 489 126 479 130 475 130 470 128 465 127 461 128 447 128 442 127 437 128 433 127 428 127 423 128 419 126 414 130 409 127 405 126 400 129 395 131 391 135 386 132 381 131 377 127 372 144 367 146 362 136 358 129 353 129 348 139 344 140 339 136 334 137 330 136 325 138 320 142 316 147 311 151 306 152 302 156 297 147 292 145 288 146 283 139 278 130 274 130 269 133 264 135 260 134 255 131 250 132 246 132 241 131 236 129 231 125 227 128 222 126 219 123 183 155 180 150 175 153 171 151 157 151 152 148 147 148 143 150 138 148 133 148 129 144 124 146 119 147 114 145 110 144 105 156 100 159 96 157 91 155 86 154 82 159 77 159 72 158 68 156 63 152 58 139 Z"/>
  <path class="h3" d="M58 87 63 92 68 92 72 94 77 94 82 102 86 104 91 104 96 97 100 103 105 101 110 93 119 93 124 92 129 90 133 90 138 95 143 97 147 94 152 90 157 92 161 94 166 96 171 95 175 97 180 97 183 101 219 85 222 86 227 88 231 86 246 89 250 89 255 88 260 93 264 94 269 93 274 90 278 87 283 88 288 93 292 92 297 90 302 95 306 97 311 102 316 102 320 98 325 94 330 91 339 91 344 90 348 91 353 88 358 88 362 87 367 94 372 91 377 87 381 90 386 88 391 88 395 90 400 89 405 87 409 87 414 89 419 87 428 87 433 88 437 89 442 88 451 88 456 87 461 88 465 87 470 88 475 90 479 89 484 89 489 87 493 88 498 89 503 88 503 130 498 129 493 127 489 126 484 127 479 129 475 130 465 126 461 128 456 127 451 127 447 128 442 127 437 128 433 127 423 127 419 126 414 130 409 126 405 126 395 130 391 133 386 132 381 130 377 126 372 143 367 145 362 135 358 129 353 129 348 138 344 139 339 135 334 136 330 135 325 137 316 146 311 150 306 151 302 154 297 146 292 144 288 144 283 138 278 129 274 130 269 133 264 134 260 134 255 131 241 131 231 125 227 127 222 125 219 122 183 153 180 149 175 151 171 148 166 149 161 149 157 148 152 146 147 146 143 148 138 147 133 144 129 142 119 144 114 143 110 142 105 153 100 156 96 153 86 153 82 157 77 155 72 155 68 153 63 150 58 137 Z"/>
  <text class="tick t-them" x="592" y="283.5">0</text>
  <text class="tick t-them" x="592" y="231.5">4</text>
  <text class="tick t-them" x="592" y="179.5">8</text>
  <text class="tick t-them" x="592" y="127.5">12</text>
  <text class="tick t-them" x="592" y="75.5">16</text>
  <path class="line-them" d="M58 72 77 72 82 104 86 176 498 176 503 180"/>
  <rect class="hatch" x="184" y="72" width="34" height="208"/>
  <text class="t-dim mid" x="201" y="276">new build</text>
  <text class="tick" x="48" y="60" text-anchor="end">GiB</text>
  <text class="tick t-them" x="572" y="60">in flight</text>
  <g class="legend">
  <rect class="q4" x="56" y="50" width="10" height="10"/>
  <text x="74" y="58">dense</text>
  <rect class="q1" x="121" y="50" width="10" height="10"/>
  <text x="139" y="58">experts</text>
  <rect class="h0" x="198.4" y="50" width="10" height="10"/>
  <text x="216.4" y="58">KV</text>
  <rect class="q2" x="244.8" y="50" width="10" height="10"/>
  <text x="262.8" y="58">activations</text>
  <rect class="h3" x="347" y="50" width="10" height="10"/>
  <text x="365" y="58">state</text>
  <path class="line-them" d="M412 55 H426"/>
  <text x="430" y="58">answers in flight</text>
  </g>
</svg>
</figure>

<figure class="fig">
<svg viewBox="0 0 640 324" role="img" aria-label="Figure 9.6-6. The share of the resident K/V tokens each format held over the battery, stacked to 100%; over the whole run: Q1_S 14.0%, Q3_0 13.3%, Q4_0 22.2%, Q4_1 8.4%, Q5_0 10.5%, Q8_0 11.4%, other 20.3%.">
  <defs>
    <pattern id="hatch-0" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="4" height="4" fill="#fff"/><rect width="1.7" height="4" fill="#1c1c1c"/></pattern>
    <pattern id="hatch-2" width="4" height="4" patternUnits="userSpaceOnUse"><rect width="4" height="4" fill="#fff"/><circle cx="2" cy="2" r="1.05" fill="#1c1c1c"/></pattern>
    <pattern id="hatch-3" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)"><rect width="5" height="5" fill="#fff"/><rect width="0.9" height="5" fill="#626262"/></pattern>
  </defs>
  <text class="ttl" x="16" y="20">Figure 9.6-6 · The format mix does not move with load</text>
  <text class="ttl-sub" x="16" y="38">share of the resident tokens held in each K/V format, per 32-token block</text>
  <path class="grid" d="M56 228 H584 M56 176 H584 M56 124 H584 M56 72 H584"/>
  <text class="tick" x="48" y="283.5" text-anchor="end">0%</text>
  <text class="tick" x="48" y="231.5" text-anchor="end">25%</text>
  <text class="tick" x="48" y="179.5" text-anchor="end">50%</text>
  <text class="tick" x="48" y="127.5" text-anchor="end">75%</text>
  <text class="tick" x="48" y="75.5" text-anchor="end">100%</text>
  <path class="grid base" d="M56 280 H584"/>
  <path class="grid" d="M56 72 V280 M144 72 V280 M232 72 V280 M320 72 V280 M408 72 V280 M496 72 V280 M584 72 V280"/>
  <text class="tick mid" x="56" y="296">0</text>
  <text class="tick mid" x="144" y="296">2</text>
  <text class="tick mid" x="232" y="296">4</text>
  <text class="tick mid" x="320" y="296">6</text>
  <text class="tick mid" x="408" y="296">8</text>
  <text class="tick mid" x="496" y="296">10</text>
  <text class="tick mid" x="584" y="296">12</text>
  <text class="t-dim mid" x="320" y="314">hours into the battery</text>
  <path class="q4" d="M58 251 63 250 68 250 72 253 77 252 82 247 86 249 91 253 96 255 100 252 105 250 110 252 114 249 119 248 129 248 133 249 138 251 143 252 147 250 152 251 161 251 166 247 171 247 175 250 180 252 183 254 219 252 222 252 227 251 231 253 236 248 241 252 246 252 250 254 255 252 260 252 264 253 269 250 274 251 278 252 283 252 288 249 292 251 297 251 302 254 306 255 311 252 316 252 320 251 325 255 330 250 334 252 339 255 344 251 348 247 353 246 358 248 362 249 367 248 372 251 377 251 381 252 386 251 391 252 395 252 400 251 405 249 409 251 414 253 419 250 423 251 428 250 433 254 437 253 442 249 447 252 451 251 456 255 461 253 465 251 470 250 475 251 479 251 484 252 489 250 493 252 498 248 503 251 503 280 58 280 Z"/>
  <path class="q3" d="M58 223 63 222 68 222 72 225 77 224 82 220 86 221 91 225 96 226 100 224 105 223 110 224 114 221 129 221 133 222 143 224 147 223 152 224 157 223 161 223 166 220 171 220 175 223 180 224 183 226 219 224 222 224 227 223 231 225 236 221 241 224 246 224 250 226 255 224 260 224 264 225 269 222 274 223 278 224 283 224 288 222 292 223 297 223 302 226 306 227 311 224 316 224 320 223 325 226 330 223 334 224 339 226 344 224 348 220 353 219 358 221 367 221 372 223 377 223 381 224 386 223 391 224 395 224 405 222 409 223 414 225 419 222 423 223 428 223 433 226 437 224 442 221 447 224 451 223 456 226 461 225 465 223 470 222 475 224 479 223 484 224 489 223 493 224 498 221 503 223 503 251 498 248 493 252 489 250 484 252 479 251 475 251 470 250 465 251 461 253 456 255 451 251 447 252 442 249 437 253 433 254 428 250 423 251 419 250 414 253 409 251 405 249 400 251 395 252 391 252 386 251 381 252 377 251 372 251 367 248 362 249 358 248 353 246 348 247 344 251 339 255 334 252 330 250 325 255 320 251 316 252 311 252 306 255 302 254 297 251 292 251 288 249 283 252 278 252 274 251 269 250 264 253 260 252 255 252 250 254 246 252 241 252 236 248 231 253 227 251 222 252 219 252 183 254 180 252 175 250 171 247 166 247 161 251 152 251 147 250 143 252 138 251 133 249 129 248 119 248 114 249 110 252 105 250 100 252 96 255 91 253 86 249 82 247 77 252 72 253 68 250 63 250 58 251 Z"/>
  <path class="h0" d="M58 177 63 175 68 175 72 180 77 178 82 171 86 174 91 180 96 182 100 178 105 176 110 178 114 174 124 172 129 173 133 175 143 179 147 176 152 178 157 177 161 177 166 172 171 171 175 176 180 178 183 182 219 179 222 179 227 177 231 180 236 173 241 179 246 178 250 182 255 178 260 178 264 179 269 175 274 177 278 178 283 179 288 175 292 176 297 177 302 181 306 183 311 179 316 179 320 177 325 182 330 176 334 178 339 182 344 178 348 171 353 171 358 174 362 174 367 173 372 177 377 177 381 179 386 177 391 178 395 178 400 177 405 175 409 177 414 180 419 175 423 177 428 176 433 181 437 179 442 173 447 178 451 177 456 182 461 180 465 177 470 175 475 177 479 177 484 178 489 177 493 178 498 173 503 177 503 223 498 221 493 224 489 223 484 224 479 223 475 224 470 222 465 223 461 225 456 226 451 223 447 224 442 221 437 224 433 226 428 223 423 223 419 222 414 225 409 223 405 222 395 224 391 224 386 223 381 224 377 223 372 223 367 221 358 221 353 219 348 220 344 224 339 226 334 224 330 223 325 226 320 223 316 224 311 224 306 227 302 226 297 223 292 223 288 222 283 224 278 224 274 223 269 222 264 225 260 224 255 224 250 226 246 224 241 224 236 221 231 225 227 223 222 224 219 224 183 226 180 224 175 223 171 220 166 220 161 223 157 223 152 224 147 223 143 224 133 222 129 221 114 221 110 224 105 223 100 224 96 226 91 225 86 221 82 220 77 224 72 225 68 222 63 222 58 223 Z"/>
  <path class="q1" d="M58 159 63 158 68 158 72 163 77 161 82 154 86 157 91 162 96 165 100 161 105 158 110 160 114 156 119 155 129 155 133 157 138 160 143 161 147 159 152 161 157 160 161 159 166 155 171 154 175 159 180 161 183 164 219 161 222 161 227 159 231 162 236 155 241 161 246 161 250 164 255 161 260 161 264 162 269 158 274 159 278 161 283 161 288 158 292 159 297 159 302 164 306 165 311 161 316 161 320 160 325 165 330 159 334 161 339 165 344 161 348 154 353 153 358 156 367 156 372 160 377 160 381 161 386 159 391 161 395 160 400 160 405 157 409 160 414 162 419 158 423 159 428 159 433 163 437 162 442 156 447 160 451 159 456 164 461 162 465 159 470 158 475 160 479 159 484 161 489 159 493 161 498 156 503 159 503 177 498 173 493 178 489 177 484 178 479 177 475 177 470 175 465 177 461 180 456 182 451 177 447 178 442 173 437 179 433 181 428 176 423 177 419 175 414 180 409 177 405 175 400 177 395 178 391 178 386 177 381 179 377 177 372 177 367 173 362 174 358 174 353 171 348 171 344 178 339 182 334 178 330 176 325 182 320 177 316 179 311 179 306 183 302 181 297 177 292 176 288 175 283 179 278 178 274 177 269 175 264 179 260 178 255 178 250 182 246 178 241 179 236 173 231 180 227 177 222 179 219 179 183 182 180 178 175 176 171 171 166 172 161 177 157 177 152 178 147 176 143 179 133 175 129 173 124 172 114 174 110 178 105 176 100 178 96 182 91 180 86 174 82 171 77 178 72 180 68 175 63 175 58 177 Z"/>
  <path class="h2" d="M58 138 63 137 68 137 72 139 77 138 82 136 86 137 91 139 96 140 100 138 105 137 110 138 114 136 129 136 133 137 138 138 147 138 152 139 157 138 161 138 166 136 171 136 175 138 180 138 183 139 219 138 227 138 231 139 236 136 241 138 246 138 250 139 255 138 260 138 264 139 269 137 274 138 283 138 288 137 292 138 297 138 302 139 306 140 311 138 320 138 325 140 330 138 334 138 339 140 344 138 348 136 353 136 358 137 367 137 372 138 400 138 405 137 409 138 414 139 419 137 423 138 428 137 433 139 437 138 442 136 447 138 451 138 456 139 461 139 465 138 470 137 475 138 484 138 489 137 493 138 498 136 503 137 503 159 498 156 493 161 489 159 484 161 479 159 475 160 470 158 465 159 461 162 456 164 451 159 447 160 442 156 437 162 433 163 428 159 423 159 419 158 414 162 409 160 405 157 400 160 395 160 391 161 386 159 381 161 377 160 372 160 367 156 358 156 353 153 348 154 344 161 339 165 334 161 330 159 325 165 320 160 316 161 311 161 306 165 302 164 297 159 292 159 288 158 283 161 278 161 274 159 269 158 264 162 260 161 255 161 250 164 246 161 241 161 236 155 231 162 227 159 222 161 219 161 183 164 180 161 175 159 171 154 166 155 161 159 157 160 152 161 147 159 143 161 138 160 133 157 129 155 119 155 114 156 110 160 105 158 100 161 96 165 91 162 86 157 82 154 77 161 72 163 68 158 63 158 58 159 Z"/>
  <path class="q2" d="M58 114 68 114 72 115 77 114 82 112 86 113 91 115 96 116 100 114 110 114 114 113 133 113 143 115 147 114 152 115 157 114 161 114 171 112 175 114 180 114 183 115 219 115 222 114 227 114 231 115 236 113 241 115 246 114 250 116 255 114 260 115 264 115 269 114 278 114 283 115 288 114 297 114 302 115 306 116 311 115 316 115 320 114 325 116 330 114 334 115 339 116 344 114 348 113 353 112 358 113 367 113 372 114 377 114 381 115 386 114 391 115 395 114 400 114 405 113 409 114 414 115 419 114 428 114 433 115 437 115 442 113 447 114 451 114 456 116 461 115 465 114 493 114 498 113 503 114 503 137 498 136 493 138 489 137 484 138 475 138 470 137 465 138 461 139 456 139 451 138 447 138 442 136 437 138 433 139 428 137 423 138 419 137 414 139 409 138 405 137 400 138 372 138 367 137 358 137 353 136 348 136 344 138 339 140 334 138 330 138 325 140 320 138 311 138 306 140 302 139 297 138 292 138 288 137 283 138 274 138 269 137 264 139 260 138 255 138 250 139 246 138 241 138 236 136 231 139 227 138 219 138 183 139 180 138 175 138 171 136 166 136 161 138 157 138 152 139 147 138 138 138 133 137 129 136 114 136 110 138 105 137 100 138 96 140 91 139 86 137 82 136 77 138 72 139 68 137 63 137 58 138 Z"/>
  <path class="h3" d="M58 72 503 72 503 114 498 113 493 114 465 114 461 115 456 116 451 114 447 114 442 113 437 115 433 115 428 114 419 114 414 115 409 114 405 113 400 114 395 114 391 115 386 114 381 115 377 114 372 114 367 113 358 113 353 112 348 113 344 114 339 116 334 115 330 114 325 116 320 114 316 115 311 115 306 116 302 115 297 114 288 114 283 115 278 114 269 114 264 115 260 115 255 114 250 116 246 114 241 115 236 113 231 115 227 114 222 114 219 115 183 115 180 114 175 114 171 112 161 114 157 114 152 115 147 114 143 115 133 113 114 113 110 114 100 114 96 116 91 115 86 113 82 112 77 114 72 115 68 114 58 114 Z"/>
  <g class="legend">
  <rect class="q4" x="56" y="50" width="10" height="10"/>
  <text x="74" y="58">Q1_S</text>
  <rect class="q3" x="114.8" y="50" width="10" height="10"/>
  <text x="132.8" y="58">Q3_0</text>
  <rect class="h0" x="173.6" y="50" width="10" height="10"/>
  <text x="191.6" y="58">Q4_0</text>
  <rect class="q1" x="232.4" y="50" width="10" height="10"/>
  <text x="250.4" y="58">Q4_1</text>
  <rect class="h2" x="291.2" y="50" width="10" height="10"/>
  <text x="309.2" y="58">Q5_0</text>
  <rect class="q2" x="350" y="50" width="10" height="10"/>
  <text x="368" y="58">Q8_0</text>
  <rect class="h3" x="408.8" y="50" width="10" height="10"/>
  <text x="426.8" y="58">other</text>
  </g>
</svg>
</figure>

<figure class="fig">
<svg viewBox="0 0 640 324" role="img" aria-label="Figure 9.6-7. Over the battery, the resident tokens would take 13.2 GiB at BF16 on average and 21.9 at peak; the KV arenas the span held for them took 6.2 GiB on average and 11.2 at peak, 2.16 times smaller, out of 10.7 GiB of KV ground on average.">
  <text class="ttl" x="16" y="20">Figure 9.6-7 · The context against its BF16 size</text>
  <text class="ttl-sub" x="16" y="38">GiB, 96 bucket means · resident tokens at BF16, 24,916 B each, against the KV arenas</text>
  <path class="grid" d="M56 228 H584 M56 176 H584 M56 124 H584 M56 72 H584"/>
  <text class="tick" x="48" y="283.5" text-anchor="end">0</text>
  <text class="tick" x="48" y="231.5" text-anchor="end">5</text>
  <text class="tick" x="48" y="179.5" text-anchor="end">10</text>
  <text class="tick" x="48" y="127.5" text-anchor="end">15</text>
  <text class="tick" x="48" y="75.5" text-anchor="end">20</text>
  <path class="grid base" d="M56 280 H584"/>
  <path class="grid" d="M56 72 V280 M144 72 V280 M232 72 V280 M320 72 V280 M408 72 V280 M496 72 V280 M584 72 V280"/>
  <text class="tick mid" x="56" y="296">0</text>
  <text class="tick mid" x="144" y="296">2</text>
  <text class="tick mid" x="232" y="296">4</text>
  <text class="tick mid" x="320" y="296">6</text>
  <text class="tick mid" x="408" y="296">8</text>
  <text class="tick mid" x="496" y="296">10</text>
  <text class="tick mid" x="584" y="296">12</text>
  <text class="t-dim mid" x="320" y="314">hours into the battery</text>
  <path class="area-us" d="M58 214 63 193 68 199 72 201 77 204 82 205 86 187 91 189 96 197 100 204 105 213 110 223 114 225 119 224 124 219 129 203 133 216 138 218 143 224 147 218 152 208 157 211 161 213 166 212 171 214 175 221 180 211 183 226 219 236 222 223 227 225 231 224 236 215 241 219 246 221 250 212 255 213 260 219 264 221 269 220 274 222 278 217 283 220 288 222 292 220 297 220 302 219 306 212 311 208 316 205 320 217 325 223 330 221 334 214 339 210 344 220 348 218 353 218 358 222 362 218 367 219 372 228 377 221 381 215 386 224 391 223 395 214 400 215 405 225 409 218 414 210 419 222 423 217 428 214 433 217 437 218 447 224 451 214 456 221 461 220 465 216 475 216 479 213 484 219 489 214 493 216 498 212 503 216 503 280 58 280 Z"/>
  <path class="line-us dash" d="M58 183 63 144 68 149 72 144 77 147 82 120 86 95 91 97 96 130 100 115 105 133 110 171 114 174 119 171 124 171 129 159 133 175 138 159 143 159 147 161 152 165 161 156 166 148 171 153 175 153 180 144 183 147 219 211 222 193 227 191 231 195 236 183 246 181 250 173 255 178 260 166 264 163 269 167 274 181 278 184 283 183 288 170 292 170 297 177 302 158 306 144 311 122 316 119 320 147 325 167 330 174 334 167 339 163 344 179 348 171 353 183 358 186 362 187 367 164 372 182 377 189 381 171 386 190 391 187 395 173 400 177 405 195 409 188 414 173 419 191 423 185 428 181 433 183 437 180 442 186 447 187 451 179 456 189 461 184 465 185 470 182 475 174 479 174 484 181 489 183 493 181 498 175 503 179"/>
  <path class="line-them" d="M58 128 63 80 68 98 72 107 77 120 82 155 86 145 91 143 96 128 100 154 105 157 110 152 114 163 119 158 124 141 129 123 133 145 138 145 143 165 147 144 152 126 157 136 161 133 166 148 171 143 175 150 180 134 183 168 219 180 222 154 227 158 231 154 236 127 241 145 246 152 250 129 255 127 260 145 264 153 269 145 274 149 278 140 283 147 288 151 292 145 297 155 302 149 306 130 311 140 316 136 320 139 325 152 330 147 334 130 339 130 344 147 348 140 353 142 358 149 362 138 367 157 372 164 377 151 381 131 386 155 391 154 395 141 400 135 405 156 409 139 414 143 419 145 423 138 428 129 433 143 437 144 442 155 447 158 451 139 456 153 461 152 465 137 470 139 475 151 479 135 484 148 489 129 493 139 498 128 503 138"/>
  <path class="line-us" d="M58 214 63 193 68 199 72 201 77 204 82 205 86 187 91 189 96 197 100 204 105 213 110 223 114 225 119 224 124 219 129 203 133 216 138 218 143 224 147 218 152 208 157 211 161 213 166 212 171 214 175 221 180 211 183 226 219 236 222 223 227 225 231 224 236 215 241 219 246 221 250 212 255 213 260 219 264 221 269 220 274 222 278 217 283 220 288 222 292 220 297 220 302 219 306 212 311 208 316 205 320 217 325 223 330 221 334 214 339 210 344 220 348 218 353 218 358 222 362 218 367 219 372 228 377 221 381 215 386 224 391 223 395 214 400 215 405 225 409 218 414 210 419 222 423 217 428 214 433 217 437 218 447 224 451 214 456 221 461 220 465 216 475 216 479 213 484 219 489 214 493 216 498 212 503 216"/>
  <g class="legend">
  <path class="line-them" d="M56 55 H70"/>
  <text x="74" y="58">tokens at BF16</text>
  <path class="line-us" d="M176.8 55 H190.8"/>
  <text x="194.8" y="58">KV arenas held</text>
  <path class="line-us dash" d="M297.6 55 H311.6"/>
  <text x="315.6" y="58">KV ground</text>
  </g>
</svg>
</figure>

| Under the battery's load | Mean | Peak |
|---|---:|---:|
| Sessions in flight | 8.5 | 16 |
| KV arenas held (GiB) | 6.19 | 11.17 |
| Tokens resident | 570,909 | 945,212 |
| The same tokens at BF16 (GiB) | 13.25 | 21.93 |
| Effective compression (BF16 / arenas held) | 2.16× | 2.70× |
| Expert zone (GiB) | 36.0 | 50.1 |

The card holds 571 thousand tokens of context on average and 945 thousand at its peak, 13.2 and 21.9 GiB at BF16, in 6.2 and 11.2 GiB of KV arenas (Figure 9.6-7). The expert zone gives up ground for them, from 51.0 GiB at rest to 36.0 on average, and takes it back as sessions finish. The larger tenant under load is not the KV but the recurrent state of Flash-Next's DeltaNet layers, one per session and fork: 15.5 GiB on average and 23.1 at peak, against 4.9 at rest.

**The format mix does not move with load** (Figure 9.6-6). With eight answers in flight and with sixteen, 22% of resident tokens are Q4_0, 14% Q1_S and 11% Q8_0, to within a point [R21]. (This counts tokens by format; the census above counts chunks by their lead format.) Pressure on the card never chooses a format: a block's format is set as it is sealed, by its level and its own error. Compression against the arenas is 2.16× at eight answers and 2.20× at sixteen, below the stored K/V's 3.55×. The difference is ground the span holds beyond the payload, at a load far from the card's limit.

### 9.7 Ablation: Expert Prediction and Eviction Policy

Figure 4-1 shows the effect of the three-tier cache (+12% to +88% prefill). A cleaner ablation came when the live, device-side MoE dispatch replaced the old one. The dense models in the same sweep do not use it, and served as the control: they moved −1.2% to +0.5% on prefill and −1.6% to +0.2% on decode. The four Qwen3.5- and Qwen3.6-35B rows gained 24–36% of best prefill and 11–23% of best decode (Qwen3.5-35B-A3B 25% and 12%, Qwen3.6-35B-A3B 24% and 23%). Qwen3-30B-A3B's single-session decode went from 45.8 to 54.9 t/s (+20%) on the same card and artifact [R22].

**The predictor and eviction, isolated.** We captured a Qwen3-30B-A3B routing trace of 21 prompts (code, prose, facts, maths, lists) and scored it by 21-fold leave-one-out: each prompt is predicted by a model trained on the other twenty, which goes on learning as it decodes [R23]. Coverage is the share of *cold* experts that a prefetch of k candidates would have staged.

| Promotion predictor (held out) | Top-1 precision | Cold coverage, k = 1 | k = 2 | k = 4 |
|---|---:|---:|---:|---:|
| Popularity | 21.8% | 2.9% | 5.2% | 9.0% |
| Raw co-occurrence counts | 67.5% | 9.0% | 16.7% | 29.4% |
| PMI(0.5) | 80.4% | 10.7% | 19.9% | 34.9% |
| PMI(0.5), cross-prompt prior + live session matrix | **91.1%** | **12.1%** | **23.4%** | **42.7%** |

At eight candidates a layer the best model stages 67.7% of cold experts. Per-layer-pair tables beat every coarser sharing (one shared table: 15.2% at k = 4), and weighting by router mass collapses coverage to 23.6%: what predicts is how often a transition occurs, not how heavily it is routed.

| Eviction policy (held out) | Miss rate, budget ½ of working set | Budget 0.7 |
|---|---:|---:|
| LRU | 22.9% | 21.0% |
| LFU | 28.4% | 13.0% |
| Learned recurrence model | 39.5% | 29.1% |
| **Frequency-weighted recency** (`last_used + ln(1 + freq) · 16 · cohort`) | **14.7%** | **12.7%** |

At 60% residency and eight candidates a layer, ≈82% of accesses hit, ≈5% become overlapped loads by prediction and ≈13% stall. Tuning for the cost of stalls instead (a stall weighed at ten converted loads) cuts the stalling share from the four-candidate setting's 16.6% to 7.8%, and the stall cost by 52%. In the batched wave, prediction pays in a middle range: once the working set no longer fits, and before the link saturates. Past about 256 concurrent decodes, simply prefetching every missing expert of the next layer comes within 1–4% of the tuned optimum. Live precision in production is 66–85%, typically 74%.

### 9.8 Quality Evaluation: Multi-Session Identity Discrimination

Up to 256 sessions run in one batch. Each is assigned a distinct character (a name and gender, from a list that repeats every 99 sessions) and asked to rewrite a passage with it. A session passes if its name appears, its pronouns match, and no other session's name appears. This stresses the signal that tells sessions apart, which aggressive K quantization degrades first. Every width and engine row of §9.6 passes with every session correct (193 rows on the RTX 3090, 192 on the laptop, 212 on Blackwell), apart from the two exceptions below. C10 passes on every model that compresses at 4.35–7.6×, just inside the edge where the test fails.

Two exceptions are on record and reported as failures. Flash-Next's C10 ×8 under the TCC build validated 7 of 8 sessions; the WDDM build's 885.8 t/s is the validated figure for that rung. Qwen3.6-35B-A3B's C10 at ×32 and ×64 validated 31 of 32 and 61 of 64 sessions on one sweep and every session on the next. Past the edge, Llama-3.2-3B degrades through three regimes: clean, soft drift, then identity collapse. Small errors move the text; large ones move which session the model attends.

### 9.9 Cross-Architecture Transfer: Held-Out Model Validation

The selector was derived from two reference models, Qwen3-30B-A3B (MoE) and Llama-3.2-3B (dense). Deployed unchanged on Qwen3-8B, a model held out from that work, it compressed *more* than on either: **6.31×** against 5.94× and 4.62× on the 8K gates (§9.6.3). Overfitting would have produced the opposite. It now runs on eleven of the fleet's thirteen models, dense, MoE and DeltaNet-hybrid, 0.8B to 180B, and reaches 4.35–7.6× at the top level on each, with no calibration corpus. (The other two: Qwen2-0.5B's ladder has no compressed rung, and DeepSeek-V4-Flash runs its latent K/V at BF16.) A model carries at most a scale on its thresholds (`*_KV_FACTORS`), set by stepping C10 to the edge of the story gate, the test of §9.8. Unlike GPTQ [68], AWQ [69] or KVQuant's sensitivity profiles, the kernel responds to each block's distribution at inference time.

Qwen4-35B-A3B is the latest case. With its own threshold row every rung of its ladder validates, 4.07× at C5 [R17] and 6.67× at C10 (§9.6.1). The signature, the selection and the memory moved to it with no change of design, and the memory of §9.12 is the one it writes.

### 9.10 Attentional Provenance Indexing: The Signal, and Tool Selection

The calibration harness, 48 probes over 8 tools [R24 §9.10], settled which signal to use. Only sign signatures folded across several heads found the right tool on every probe; single heads, band averages and every Q→K strategy failed on some. Even so, the right item's scores and the rest overlapped in their lower tails, so no fixed threshold separated them. That is why production reads every score against the other candidates' (§6.4).

Tool selection first failed outright, because its corpus held decode signatures while the probe was a prefilled request. Over 8 tools the prefill produced one discriminative token, and the decode that followed sixteen, all on the right tool. Hence the calibration questions, shaped like the probe, beside every tool and file (§6.3).

The production tool selector [R25 §23–§26] runs at every reprojection. It scores the last 128 decoded tokens' signatures against a gallery of tagged tool turns, votes by `z × margin` with the strongest quarter kept, carries belief across the turn, and settles on one to three tools. We tested it leave-one-out, with a question as the probe, over 766 tool turns and 93 tools (chance ≈ 1.1%). The calibration questions were the lever (Figure 9.10-1):

<figure class="fig">
<svg viewBox="0 0 640 176" role="img" aria-label="Figure 9.10-1. Tool selection over 93 tools, leave-one-out. 766 tool turns: Tool-1 74.5 percent, Tool-3 92.7, recall in scope 77.8, MRR 0.833. Adding 8 calibration questions a tool: 85.1, 96.5, 87.1, MRR 0.907. Adding 24 a tool: 87.9, 97.5, 89.0, MRR 0.925.">
  <text class="ttl" x="16" y="20">Figure 9.10-1 · The corpus, not the scorer, lifted tool selection</text>
  <text class="ttl-sub" x="16" y="36">93 tools, leave-one-out · upper Tool-3 · lower Tool-1 · chance ≈ 1.1%</text>
  <path class="grid" d="M300 48 V150 M400 48 V150 M500 48 V150"/>
  <path class="grid base" d="M200 48 V150"/>
  <text class="cat" x="16" y="66">766 tool turns</text>
  <text class="cat-sub" x="16" y="79">MRR 0.833 · in scope 77.8%</text>
  <rect class="us-soft" x="200" y="56" width="370.8" height="10"/>
  <rect class="us" x="200" y="68" width="298" height="10"/>
  <text class="t-dim" x="576.8" y="65">92.7%</text>
  <text class="v-us" x="504" y="78">74.5%</text>
  <text class="cat" x="16" y="100">+ 8 questions a tool</text>
  <text class="cat-sub" x="16" y="113">MRR 0.907 · in scope 87.1%</text>
  <rect class="us-soft" x="200" y="90" width="386" height="10"/>
  <rect class="us" x="200" y="102" width="340.4" height="10"/>
  <text class="t-dim" x="592" y="99">96.5%</text>
  <text class="v-us" x="546.4" y="112">85.1%</text>
  <text class="cat" x="16" y="134">+ 24 questions a tool</text>
  <text class="cat-sub" x="16" y="147">MRR 0.925 · in scope 89.0%</text>
  <rect class="us-soft" x="200" y="124" width="390" height="10"/>
  <rect class="us" x="200" y="136" width="351.6" height="10"/>
  <text class="t-dim" x="596" y="133">97.5%</text>
  <text class="v-us" x="557.6" y="146">87.9%</text>
  <text class="tick mid" x="200" y="166">0%</text>
  <text class="tick mid" x="300" y="166">25%</text>
  <text class="tick mid" x="400" y="166">50%</text>
  <text class="tick mid" x="500" y="166">75%</text>
</svg>
</figure>

Scoring a whole stored turn instead overstates the rate (97.4–97.8% Top-1), because the call inside it names its own tool. The code-corpus equivalent is §9.12's file retrieval.

### 9.11 Concurrent Persistent-Memory Session Result

The width ladder never builds the conversation engine. The **engine probe** [R26] does, with admission, per-turn projection, sealing, compaction and tier migration all live, and it checks every session's story. On each card (laptop `bf291341c`, RTX 3090 `c375834c8`, RTX PRO 5000 `21c36efbd`) every story is correct: Flash-Next 8/8 on all three cards, Qwen3-30B-A3B 20/20 and Qwen3.6-35B-A3B 16/16 on both desktops, with no non-finite layer in any log. Flash-Next is the stronger test, because it carries recurrent state outside the paged K/V, an MTP drafter and QSA together.

#### 9.11.1 Retrieval on the live gallery

Every retrieval figure here is measured over HTTP on the running daemon's resident gallery (`POST /v1/substrate/zend/scan`). The probes are held out: a question never in the gallery, plus the thinking it starts:

- **Tools:** first on 87.9% over 93 tools, top three on 97.5% (§9.10).
- **Code:** an answer file first of 7,943 on 49% of the battery's 121 ranked questions, top five on 69%, with the folded signature (§9.12).
- **Momentum:** R@10 0.554 → 0.708 over three turns on a file, at the cost of slower topic switches — a new file leads in 70% of dialogues after three turns [R27].
- **A real conversation:** replayed on the paper conversation itself, the scorer finds 91% of the files it should place and puts all 14 of its tool calls' tools in the top ten [R28].

#### 9.11.2 Selection past the working set

Does selection still deliver the right working set when the history is many times larger than it [R29], [R18]? Flash-Next runs with its slot capped at 32,768 tokens. A conversation is built from the repository's source, one file a turn, to 30K, 131K and 393K tokens. Four turns together at 45% of its depth state vault codes, the needles; neither an oldest-first nor a newest-first fill reaches them. The last turn asks for the codes. Each cell is a fresh conversation:

| Needle turns selected · in the final working set · codes recalled | 30K (19 turns) | 131K (64 turns) | 393K (195 turns) |
|---|---|---|---|
| Provenance with reprojection, C10 | 4 · 4 · **4/4** | 4 · 4 · 0/4 | 4 · 3 · 0/4 |
| Provenance with reprojection, C0 | 4 · 4 · **4/4** | 4 · 4 · 1/4 | 4 · 2 · 0/4 |
| One-shot projection, C10 | 3 · 3 · 3/4 | 0 · 0 · 0/4 | 0 · 0 · 0/4 |
| Rolling window (no provenance) | 3 · 3 · 3/4 | 0 · 0 · 0/4 | 0 · 0 · 0/4 |

**Selection holds at depth.** Mid-decode reprojection selected every needle turn at 131K and 393K, choosing 15–18 turns from 64 and 195, out of a history twelve times the slot, at C10 and C0 alike. The final working set held all four at 131K, and three (C10) and two (C0) at 393K. The arms without it both filled from the oldest turns, and selected no needle past 30K. Compression did not change what was selected.

**Reading a selected turn needs its sealing context.** Past 30K the model holds the needle turns and still answers that no codes were given. The same test isolates why, by elimination. The turns are being attended: QSA reads the needle pieces at rank 0 on 77–85% of queries. The method of attention and the placement are not at fault: dense attention, fresh placement and moving the needles beside the question all fail the same way. The text is not at fault: the failing projection's own 17 turns, re-prefilled into a fresh slot at the same positions and the same C10, recall every code they hold.

What differs is the context the K/V was computed in. Moving the needles through the history shows a cliff: 4/4 with up to 18K tokens of conversation behind them at their seal, 1/4 at 31K, 0/4 from 44K. Crossing sealing context with reading context in a 2×2 recalls 4/4 exactly where the two match, in either direction. A sealed turn carries its context with it, and its K/V reads correctly only in that context.

This is the cross-context reuse problem of position-independent KV caching (§B.6). The attention tree (§6.5, §9.12) makes a small part of the two contexts match on purpose: the header a section is sealed under is the text its reader computes live.

**A memory can be built so the contexts match.** One way is to make every ingested file its own conversation, sealed behind the system prompt alone, and to open every dialogue on a fixed priming chain, some 32K tokens of opening context, that no file is sealed behind. Measured directly, four turns sealed behind the 32K chain recall 4/4 when read with the chain ahead and 0/4 without it. Sealed alone and read behind the chain, which is this arrangement, they recall 4/4 (`recall_with_and_without_the_priming_prefix`). An earlier run of the 128-question battery, on Flash-Next, measured the arrangement end to end: an answer decoded with its answer file placed recalled **51.4%**, without it 13.7% [R30]. The needle test fails on the one arrangement this avoids, turns sealed 60–100K tokens deep inside one long conversation and read out of it. In production a file is sections of the knowledge base (§6.5), and what a section sealed apart still lacks beside other sections is §9.12's *Reading sections together*.

### 9.12 Unbounded Context: Codebase Dependency Analysis

This battery tests retrieval over the system's own Candle fork, held in a memory of four repositories: 13,974 files and 48.7 million tokens. The question is whether the memory places the files an answer is read from, with each decode step's Q vectors retrieving the next file of a dependency chain. It is not how much reasoning the model can do over them once they are placed.

The memory is the one production builds. The daemon's model, Qwen4-35B-A3B, prefills the repository file by file as sections of its knowledge base (§6.5), each under the header it writes for it, the knot of its branch. It seals their K/V and signatures, with calibration questions beside each section. No external model wrote any of it. It persists as the substrate does (§7), valid for the model that wrote it.

**The claim.** *Provenance projection supplies the memory the answers come from, and re-selecting the working set while the model reasons brings in the files a question does not name.* The battery isolates four things, holding all else equal: the memory, the seed files a conversation opens on, reprojection during reasoning, and continuous reprojection against a single retrieval. It also sets the memory beside reading the same repository with tools.

**Questions.** There are 128 [R31]: 43 direct, 43 transitive, 42 architectural. Each lists the items a correct answer must name, its answer files, and whether it names its answer's file. All of this was taken from the source and committed, with the analysis, before the first run, and no question spells an item it expects. Each question asks one thing. Its items are two to four identifiers or file names written in its answer files, never a value, a formula or a reason to work out, so a question is answered by reading what the memory placed (a test holds every item to its files, [R32]). The battery and its results are never ingested: an ignore list has kept them out of the memory since 2026-11-16, a week before the first run, and out of its text search. The questions, their expected items and the five contrasts were fixed in advance. The system itself was developed against earlier runs of this battery, and the run reported here is the latest.

The direct questions are generated mechanically, so their selection carries no judgement ([R33]; a public function defined once and called from one to three other non-test files, picked by a seeded hash). The rest are the 24-question pilot's 16 transitive and architectural questions and 69 more, written by hand against the lines they cite. A *direct* question asks where `tier_fits` is defined and what calls it. A *transitive* one asks how MoE routing reaches the expert kernels with no host readback. An *architectural* one asks about the elastic boundary between KV and experts and the check that refuses a tier crossing it.

**Arms.** An arm is one configuration of the system, asked every question. Three dials on the request define the memory arms. `projection` is *Full* or *Minimal* (the tool catalog alone, and so nothing with tools off). `seed`, the fixed files every conversation opens on, is on or off. Reprojection runs through the think block, is held in it, or happens at the opening only:

| Arm | Seed | Projection | Reprojection | What it isolates |
|--|--|---|--------|----------|
| A0 | off | Minimal | — | the model alone |
| A1 | on | Minimal | — | the seed files alone |
| D1 | on | Full | at the opening; none in thinking or at `</think>` | retrieve once, before reasoning |
| B0 | off | Full | held in thinking | — |
| B1 | on | Full | held in thinking | reasoning-time reprojection removed |
| C0 | off | Full | full | — |
| C1 | on | Full | full | the production system |
| TS | off | Minimal | — | text search: BM25's top files as text, up to 24,000 tokens |
| T1 | off | Minimal | — | reading the repository with tools, for reference |

**T1** projects no memory: it may call the workspace's read and search tools, and answers once it has read what it needs.

**Running.** The battery runs on the RTX PRO 5000 through the daemon's chat API (`dependency_battery run`), started only once the machine reported its memory settled, with every file ingested, calibrated and normalized. Each question gets a fresh conversation with its arm's dials on the request, deleted once its answer and projection points (`GET /v1/conversations/{id}/placements`) are read. The memory arms A0 to C1 run with no tools and ask the question alone, with no instruction ahead of it. The order mixes the arms throughout, so any drift falls on every arm alike. The memory the questions are asked of holds four repositories, read as 13,974 files and 48.7 million tokens: candle, 7,951 files and 38.7 million tokens; battle-cities, 2,211 and 7.6 million; journals, 3,402 and 1.5 million; yenbot, 410 and 0.9 million. Build 6739 (`7088f363e`), sixteen conversations in flight, one run of 128 questions in every one of eight arms, and three runs in all of A1, C1 and T1: 1,792 answers, none failed. The text search arm (TS) was run by itself afterwards, on the same build: two runs, 253 answers, with 3 more discarded by the runner's own check that no memory was placed.

**Scoring.** Recall is the share of a question's expected items that the answer names, in any spelling and either case. A question's score in an arm is its mean over the arm's runs. Intervals are 95% bootstrap intervals over questions (10,000 resamples, paired for differences). Contrasts are Wilcoxon signed-rank tests on per-question differences, Holm-corrected across the five that were pre-registered; the contrast against the tools stands outside that family. Every figure's data and `summary.md` are in [R34], beside the earlier run's on Flash-Next [R30].

<figure class="fig">
<svg viewBox="0 0 640 306" role="img" aria-label="Figure 9.12-1. Mean recall by arm over 128 questions, each with its 95% bootstrap interval: A0 1.2% (0.0% to 3.1%); A1 1.6% (0.6% to 2.8%); D1 49.9% (43.2% to 56.8%); B0 46.1% (39.2% to 52.8%); B1 48.3% (41.3% to 55.3%); C0 49.5% (42.8% to 56.1%); C1 53.0% (47.4% to 58.5%); T1 99.3% (98.7% to 99.8%). T1 recalls the most.">
  <text class="ttl" x="16" y="20">Figure 9.12-1 · Recall by arm</text>
  <text class="ttl-sub" x="16" y="38">mean recall over 128 questions · bar: 95% bootstrap interval · small dots: each run's mean</text>
  <path class="grid" d="M70 231.2 H624 M70 212.4 H624 M70 193.6 H624 M70 174.8 H624 M70 156 H624 M70 137.2 H624 M70 118.4 H624 M70 99.6 H624 M70 80.8 H624 M70 62 H624"/>
  <text class="tick" x="62" y="253.5" text-anchor="end">0%</text>
  <text class="tick" x="62" y="234.7" text-anchor="end">10%</text>
  <text class="tick" x="62" y="215.9" text-anchor="end">20%</text>
  <text class="tick" x="62" y="197.1" text-anchor="end">30%</text>
  <text class="tick" x="62" y="178.3" text-anchor="end">40%</text>
  <text class="tick" x="62" y="159.5" text-anchor="end">50%</text>
  <text class="tick" x="62" y="140.7" text-anchor="end">60%</text>
  <text class="tick" x="62" y="121.9" text-anchor="end">70%</text>
  <text class="tick" x="62" y="103.1" text-anchor="end">80%</text>
  <text class="tick" x="62" y="84.3" text-anchor="end">90%</text>
  <text class="tick" x="62" y="65.5" text-anchor="end">100%</text>
  <path class="grid base" d="M70 250 H624"/>
  <rect class="them" opacity="0.35" x="97.6" y="244.1" width="14" height="5.9"/>
  <circle class="q1" cx="120.6" cy="247.8" r="2.5"/>
  <circle class="dot-them" cx="104.6" cy="247.8" r="6"/>
  <text class="v-them mid" x="104.6" y="236.1">1.2%</text>
  <text class="cat mid" x="104.6" y="268">A0</text>
  <text class="cat-sub mid" x="104.6" y="282">none</text>
  <text class="cat-sub mid" x="104.6" y="295">no seed</text>
  <rect class="them" opacity="0.35" x="166.9" y="244.7" width="14" height="4.2"/>
  <circle class="q1" cx="189.9" cy="246.8" r="2.5"/>
  <circle class="q1" cx="189.9" cy="245.8" r="2.5"/>
  <circle class="q1" cx="189.9" cy="248.3" r="2.5"/>
  <circle class="dot-them" cx="173.9" cy="247" r="6"/>
  <text class="v-them mid" x="173.9" y="236.7">1.6%</text>
  <text class="cat mid" x="173.9" y="268">A1</text>
  <text class="cat-sub mid" x="173.9" y="282">none</text>
  <text class="cat-sub mid" x="173.9" y="295">seed</text>
  <rect class="them" opacity="0.35" x="236.1" y="143.3" width="14" height="25.6"/>
  <circle class="q1" cx="259.1" cy="156.1" r="2.5"/>
  <circle class="dot-them" cx="243.1" cy="156.1" r="6"/>
  <text class="v-them mid" x="243.1" y="135.3">49.9%</text>
  <text class="cat mid" x="243.1" y="268">D1</text>
  <text class="cat-sub mid" x="243.1" y="282">once</text>
  <text class="cat-sub mid" x="243.1" y="295">seed</text>
  <rect class="them" opacity="0.35" x="305.4" y="150.7" width="14" height="25.6"/>
  <circle class="q1" cx="328.4" cy="163.3" r="2.5"/>
  <circle class="dot-them" cx="312.4" cy="163.3" r="6"/>
  <text class="v-them mid" x="312.4" y="142.7">46.1%</text>
  <text class="cat mid" x="312.4" y="268">B0</text>
  <text class="cat-sub mid" x="312.4" y="282">held</text>
  <text class="cat-sub mid" x="312.4" y="295">no seed</text>
  <rect class="them" opacity="0.35" x="374.6" y="146" width="14" height="26.4"/>
  <circle class="q1" cx="397.6" cy="159.2" r="2.5"/>
  <circle class="dot-them" cx="381.6" cy="159.2" r="6"/>
  <text class="v-them mid" x="381.6" y="138">48.3%</text>
  <text class="cat mid" x="381.6" y="268">B1</text>
  <text class="cat-sub mid" x="381.6" y="282">held</text>
  <text class="cat-sub mid" x="381.6" y="295">seed</text>
  <rect class="us-soft" x="443.9" y="144.5" width="14" height="25"/>
  <circle class="q1" cx="466.9" cy="157" r="2.5"/>
  <circle class="dot-us" cx="450.9" cy="157" r="6"/>
  <text class="v-us mid" x="450.9" y="136.5">49.5%</text>
  <text class="cat mid" x="450.9" y="268">C0</text>
  <text class="cat-sub mid" x="450.9" y="282">full</text>
  <text class="cat-sub mid" x="450.9" y="295">no seed</text>
  <rect class="us-soft" x="513.1" y="140.1" width="14" height="20.8"/>
  <circle class="q1" cx="536.1" cy="152" r="2.5"/>
  <circle class="q1" cx="536.1" cy="149.8" r="2.5"/>
  <circle class="q1" cx="536.1" cy="149.1" r="2.5"/>
  <circle class="dot-us" cx="520.1" cy="150.3" r="6"/>
  <text class="v-us mid" x="520.1" y="132.1">53.0%</text>
  <text class="cat mid" x="520.1" y="268">C1</text>
  <text class="cat-sub mid" x="520.1" y="282">full</text>
  <text class="cat-sub mid" x="520.1" y="295">seed</text>
  <rect class="them" opacity="0.35" x="582.4" y="62.4" width="14" height="2"/>
  <circle class="q1" cx="605.4" cy="64.2" r="2.5"/>
  <circle class="q1" cx="605.4" cy="62.9" r="2.5"/>
  <circle class="q1" cx="605.4" cy="62.7" r="2.5"/>
  <circle class="dot-them" cx="589.4" cy="63.3" r="6"/>
  <text class="v-them mid" x="589.4" y="54.4">99.3%</text>
  <text class="cat mid" x="589.4" y="268">T1</text>
  <text class="cat-sub mid" x="589.4" y="282">tools</text>
  <text class="cat-sub mid" x="589.4" y="295">no seed</text>
</svg>
</figure>

Recall by arm, and full marks in every run (Figure 9.12-1): the model alone recalls 1.2% and the seed files alone 1.6%; the memory recalls **53.0%** (C1), with every item named on 20 of 128 questions; the repository read with tools, 99.3% (T1), 122 of 128. Because the direct questions are drawn mechanically, they include call sites no document describes, which makes the 128 harder than the pilot's 24.

<figure class="fig">
<svg viewBox="0 0 640 294" role="img" aria-label="Figure 9.12-2. The effect of each contrast on mean recall over 128 paired questions, with its 95% bootstrap interval and Holm-corrected Wilcoxon p-value: The memory (C1 − A1 · Holm p = 5.2e-19), +51.4 points (+45.8 to +56.9); Reasoning-time reprojection (C1 − B1 · Holm p = 0.184), +4.7 points (+0.5 to +9.1); Continuous against retrieve-once (C1 − D1 · Holm p = 0.596), +3.1 points (−1.4 to +7.6); Reasoning-time reprojection without the seed (C0 − B0 · Holm p = 0.596), +3.4 points (−2.5 to +9.1); The seed files (C1 − C0 · Holm p = 0.429), +3.6 points (−1.2 to +8.3).">
  <text class="ttl" x="16" y="20">Figure 9.12-2 · What each part of the memory buys</text>
  <text class="ttl-sub" x="16" y="38">paired difference in mean recall, points · 128 questions · 95% interval · faded: Holm p ≥ 0.05</text>
  <path class="grid" d="M372 66 V270 M405.1 66 V270 M438.3 66 V270 M471.4 66 V270 M504.6 66 V270 M537.7 66 V270 M570.9 66 V270 M604 66 V270"/>
  <text class="tick mid" x="372" y="284">−10</text>
  <text class="tick mid" x="405.1" y="284">0</text>
  <text class="tick mid" x="438.3" y="284">+10</text>
  <text class="tick mid" x="471.4" y="284">+20</text>
  <text class="tick mid" x="504.6" y="284">+30</text>
  <text class="tick mid" x="537.7" y="284">+40</text>
  <text class="tick mid" x="570.9" y="284">+50</text>
  <text class="tick mid" x="604" y="284">+60</text>
  <path class="parity" d="M405.1 66 V270"/>
  <text class="cat" x="16" y="82">The memory</text>
  <text class="cat-sub" x="16" y="96">C1 − A1 · Holm p = 5.2e-19</text>
  <path class="line-us" d="M557 84 H593.7"/>
  <circle class="dot-us" cx="575.6" cy="84" r="6"/>
  <text class="v-us mid" x="575.6" y="74">+51.4</text>
  <text class="cat" x="16" y="122">Reasoning-time reprojection</text>
  <text class="cat-sub" x="16" y="136">C1 − B1 · Holm p = 0.184</text>
  <path class="line-us" opacity="0.45" d="M406.7 124 H435.4"/>
  <circle class="dot-us" opacity="0.45" cx="420.8" cy="124" r="6"/>
  <text class="v-them mid" x="420.8" y="114">+4.7</text>
  <text class="cat" x="16" y="162">Continuous against retrieve-once</text>
  <text class="cat-sub" x="16" y="176">C1 − D1 · Holm p = 0.596</text>
  <path class="line-us" opacity="0.45" d="M400.5 164 H430.5"/>
  <circle class="dot-us" opacity="0.45" cx="415.4" cy="164" r="6"/>
  <text class="v-them mid" x="415.4" y="154">+3.1</text>
  <text class="cat" x="16" y="202">Reasoning-time reprojection without the seed</text>
  <text class="cat-sub" x="16" y="216">C0 − B0 · Holm p = 0.596</text>
  <path class="line-us" opacity="0.45" d="M396.7 204 H435.4"/>
  <circle class="dot-us" opacity="0.45" cx="416.4" cy="204" r="6"/>
  <text class="v-them mid" x="416.4" y="194">+3.4</text>
  <text class="cat" x="16" y="242">The seed files</text>
  <text class="cat-sub" x="16" y="256">C1 − C0 · Holm p = 0.429</text>
  <path class="line-us" opacity="0.45" d="M401.3 244 H432.7"/>
  <circle class="dot-us" opacity="0.45" cx="416.9" cy="244" r="6"/>
  <text class="v-them mid" x="416.9" y="234">+3.6</text>
</svg>
</figure>

| Contrast | Arms | Effect | 95% interval | p (Holm) |
|---|---|---:|---:|---:|
| The memory | C1 − A1 | +51.4 | +45.8 to +56.9 | 5.2×10⁻¹⁹ |
| Reasoning-time reprojection | C1 − B1 | +4.7 | +0.5 to +9.1 | 0.18 |
| Continuous against retrieve-once | C1 − D1 | +3.1 | −1.4 to +7.6 | 0.60 |
| Reasoning-time reprojection without the seed | C0 − B0 | +3.4 | −2.5 to +9.1 | 0.60 |
| The seed files | C1 − C0 | +3.6 | −1.2 to +8.3 | 0.43 |

The memory is nearly all of what the model knows here (Figure 9.12-2). The four finer contrasts are all positive. Reasoning-time reprojection's interval is clear of zero (+4.7 points, +0.5 to +9.1), though not after Holm correction, and the other three are not resolved at this size. For reprojection, the projection records say why. The opening now places an answer file on 62% of questions before a token of reasoning is decoded, and where it does, reprojecting has nothing left to find: C1 recalls 66% of those answers' items and B1, held, 64%. Where the opening missed and the reasoning brought the file in (83 of 384 answers), C1 recalls 51% and B1 32% on the same questions. The split was read after the run and is not one of the five tests.

An earlier, longer battery did resolve these contrasts, on Flash-Next, with 128 questions and three to seven runs an arm [R30]: reasoning-time reprojection +5.3 points (+3.2 to +7.4; Holm p = 2.8×10⁻⁶), continuous against retrieve-once +6.9 (+3.6 to +10.1; 1.7×10⁻⁴), and reprojection without the seed +4.9 (+1.7 to +8.2; 0.0069). On the production model the same three contrasts are +4.7, +3.1 and +3.4, none of them resolved after Holm correction: its opening already places an answer file on most questions, which leaves reprojection less to find.

<figure class="fig">
<svg viewBox="0 0 640 384" role="img" aria-label="Figure 9.12-3. Each of the 128 questions' mean recall under reprojection during the reasoning (C1) against the held projection (B1): 41 questions lie above the diagonal, where C1 recalls more, 28 below it, where B1 does, and 59 on it.">
  <text class="ttl" x="16" y="20">Figure 9.12-3 · Question by question</text>
  <text class="ttl-sub" x="16" y="38">each question's mean recall over its runs · 41 above the diagonal, 28 below, 59 on it</text>
  <path class="grid" d="M70 270 H350 M70 200 H350 M70 130 H350 M70 60 H350"/>
  <text class="tick" x="62" y="343.5" text-anchor="end">0%</text>
  <text class="tick" x="62" y="273.5" text-anchor="end">25%</text>
  <text class="tick" x="62" y="203.5" text-anchor="end">50%</text>
  <text class="tick" x="62" y="133.5" text-anchor="end">75%</text>
  <text class="tick" x="62" y="63.5" text-anchor="end">100%</text>
  <path class="grid base" d="M70 340 H350"/>
  <path class="grid" d="M70 60 V340 M140 60 V340 M210 60 V340 M280 60 V340 M350 60 V340"/>
  <text class="tick mid" x="70" y="356">0%</text>
  <text class="tick mid" x="140" y="356">25%</text>
  <text class="tick mid" x="210" y="356">50%</text>
  <text class="tick mid" x="280" y="356">75%</text>
  <text class="tick mid" x="350" y="356">100%</text>
  <path class="parity" d="M70 340 L350 60"/>
  <circle class="us" opacity="0.3" cx="210" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="246.7" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="106.7" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="184.4" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="106.7" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="293.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="293.3" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="246.7" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="256.7" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="215.6" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="106.7" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="163.3" cy="215.6" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="106.7" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="246.7" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="106.7" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="163.3" cy="184.4" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="293.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="106.7" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="277.8" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="256.7" cy="184.4" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="293.3" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="140" cy="293.3" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="246.7" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="256.7" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="106.7" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="106.7" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="106.7" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="308.9" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="280" cy="176.7" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="256.7" cy="184.4" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="270" r="4"/>
  <circle class="us" opacity="0.3" cx="280" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="184.4" r="4"/>
  <circle class="us" opacity="0.3" cx="280" cy="106.7" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="122.2" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="215.6" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="277.8" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="106.7" r="4"/>
  <circle class="us" opacity="0.3" cx="163.3" cy="184.4" r="4"/>
  <circle class="us" opacity="0.3" cx="256.7" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="163.3" cy="246.7" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="184.4" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="184.4" r="4"/>
  <circle class="us" opacity="0.3" cx="163.3" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="122.2" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="293.3" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="246.7" r="4"/>
  <circle class="us" opacity="0.3" cx="163.3" cy="277.8" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="163.3" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="106.7" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="293.3" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="340" r="4"/>
  <circle class="us" opacity="0.3" cx="210" cy="200" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="308.9" r="4"/>
  <circle class="us" opacity="0.3" cx="70" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <circle class="us" opacity="0.3" cx="256.7" cy="153.3" r="4"/>
  <circle class="us" opacity="0.3" cx="350" cy="60" r="4"/>
  <text class="t-dim" x="82" y="76">C1 higher</text>
  <text class="t-dim" x="338" y="330" text-anchor="end">B1 higher</text>
  <text class="t-dim mid" x="210" y="372">B1 recall · projection held</text>
  <text class="t-dim" x="70" y="52">C1 recall · reprojecting</text>
  <text class="v-us" x="396" y="110">41</text>
  <text class="cat-sub" x="396" y="126">above the diagonal: C1 recalls more</text>
  <text class="v-them" x="396" y="166">28</text>
  <text class="cat-sub" x="396" y="182">below it: B1 recalls more</text>
  <text class="v-them" x="396" y="222">59</text>
  <text class="cat-sub" x="396" y="238">on it: the same recall</text>
</svg>
</figure>

Questions above, below and on the diagonal (Figure 9.12-3): 41 above, 28 below, 59 on it.

<figure class="fig">
<svg viewBox="0 0 640 174" role="img" aria-label="Figure 9.12-4. The gain in mean recall of reprojecting during the reasoning (C1) over the held projection (B1), split by whether the question names its answer file, with 95% bootstrap intervals: Names its file (n=16), −1.2 points (−13.0 to +10.8); Does not (n=112), +5.6 points (+1.2 to +10.3).">
  <text class="ttl" x="16" y="20">Figure 9.12-4 · Where the gain falls</text>
  <text class="ttl-sub" x="16" y="38">C1 − B1 in mean recall, points · 95% bootstrap interval over questions</text>
  <path class="grid" d="M372 66 V150 M410.7 66 V150 M449.3 66 V150 M488 66 V150 M526.7 66 V150 M565.3 66 V150 M604 66 V150"/>
  <text class="tick mid" x="372" y="164">−15</text>
  <text class="tick mid" x="410.7" y="164">−10</text>
  <text class="tick mid" x="449.3" y="164">−5</text>
  <text class="tick mid" x="488" y="164">0</text>
  <text class="tick mid" x="526.7" y="164">+5</text>
  <text class="tick mid" x="565.3" y="164">+10</text>
  <text class="tick mid" x="604" y="164">+15</text>
  <path class="parity" d="M488 66 V150"/>
  <text class="cat" x="16" y="82">Names its file (n=16)</text>
  <text class="cat-sub" x="16" y="96">the question names its answer file</text>
  <path class="line-us" opacity="0.45" d="M387.3 84 H571.2"/>
  <circle class="dot-us" opacity="0.45" cx="478.6" cy="84" r="6"/>
  <text class="v-them mid" x="478.6" y="74">−1.2</text>
  <text class="cat" x="16" y="122">Does not (n=112)</text>
  <text class="cat-sub" x="16" y="136">the question leaves its answer file unnamed</text>
  <path class="line-us" d="M497.2 124 H567.6"/>
  <circle class="dot-us" cx="531.2" cy="124" r="6"/>
  <text class="v-us mid" x="531.2" y="114">+5.6</text>
</svg>
</figure>

The gain on the 112 questions that do not name their answer's file, and on the 16 that do — a split fixed before any run (Figure 9.12-4): +5.6 points (+1.2 to +10.3) on the 112 and −1.2 (−13.0 to +10.8) on the 16. It falls on the side predicted: where a question does not name its file the gain is clear of zero, and where it does there is none to resolve.

<figure class="fig">
<svg viewBox="0 0 640 324" role="img" aria-label="Figure 9.12-5. The share of answers whose projection held an answer file, by decoded token, reasoning included, with 95% bootstrap bands: C1 from 61.7% at the first token to 84.9% at token 4,096; B1 from 61.7% at the first token to 71.1% at token 4,096; D1 from 61.7% at the first token to 61.7% at token 4,096.">
  <text class="ttl" x="16" y="20">Figure 9.12-5 · When the answer file is in view</text>
  <text class="ttl-sub" x="16" y="38">answers with an answer file placed, by decoded token · band: 95% bootstrap interval</text>
  <path class="grid" d="M62 238 H616 M62 196 H616 M62 154 H616 M62 112 H616 M62 70 H616"/>
  <text class="tick" x="54" y="283.5" text-anchor="end">50%</text>
  <text class="tick" x="54" y="241.5" text-anchor="end">60%</text>
  <text class="tick" x="54" y="199.5" text-anchor="end">70%</text>
  <text class="tick" x="54" y="157.5" text-anchor="end">80%</text>
  <text class="tick" x="54" y="115.5" text-anchor="end">90%</text>
  <text class="tick" x="54" y="73.5" text-anchor="end">100%</text>
  <path class="grid base" d="M62 280 H616"/>
  <path class="grid" d="M62 70 V280 M200.5 70 V280 M339 70 V280 M477.5 70 V280 M616 70 V280"/>
  <text class="tick mid" x="62" y="296">0</text>
  <text class="tick mid" x="200.5" y="296">1,024</text>
  <text class="tick mid" x="339" y="296">2,048</text>
  <text class="tick mid" x="477.5" y="296">3,072</text>
  <text class="tick mid" x="616" y="296">4,096</text>
  <text class="t-dim mid" x="339" y="314">decoded token of the turn</text>
  <path class="area-us" d="M62 194.7 70.7 194.7 79.3 184.8 88 164.1 96.6 155.3 105.3 150.9 113.9 144.4 122.6 135.6 131.3 133.4 139.9 132.3 148.6 132.3 157.2 130.2 165.9 125.8 174.5 122.5 183.2 121.4 217.8 121.4 226.5 119.2 235.1 118.1 243.8 117 261.1 117 269.8 115.9 287.1 115.9 295.7 113.7 304.4 112.7 373.6 112.7 382.3 111.6 390.9 110.5 460.2 110.5 468.8 109.4 494.8 109.4 503.5 111.5 616 111.5 616 158.6 503.5 158.6 494.8 157.5 468.8 157.5 460.2 158.6 390.9 158.6 382.3 160.8 304.4 160.8 295.7 161.9 287.1 164.1 269.8 164.1 261.1 167.3 243.8 167.3 235.1 168.4 226.5 169.5 217.8 172.8 183.2 172.8 174.5 173.9 165.9 178.3 157.2 183.8 148.6 184.8 139.9 184.8 131.3 187 122.6 190.3 113.9 202.3 105.3 208.9 96.6 213.3 88 226.4 79.3 251.6 70.7 266.9 62 266.9 Z"/>
  <path class="area-them" opacity="0.12" d="M62 194.7 113.9 194.7 122.6 191.4 148.6 191.4 157.2 188.1 165.9 188.1 174.5 181.6 261.1 181.6 269.8 178.3 278.4 178.3 287.1 175 304.4 175 313 171.7 321.7 168.4 330.3 168.4 339 165.2 486.2 165.2 494.8 161.9 598.7 161.9 607.3 158.6 616 158.6 616 224.2 607.3 224.2 598.7 227.5 494.8 227.5 486.2 230.8 339 230.8 330.3 234.1 321.7 234.1 313 240.6 304.4 243.9 287.1 243.9 278.4 247.2 269.8 247.2 261.1 250.5 174.5 250.5 165.9 257 157.2 257 148.6 263.6 122.6 263.6 113.9 266.9 62 266.9 Z"/>
  <path class="line-them dash" d="M62 230.8 616 230.8"/>
  <path class="line-them" d="M62 230.8 113.9 230.8 122.6 227.5 148.6 227.5 157.2 220.9 165.9 220.9 174.5 214.4 261.1 214.4 269.8 211.1 278.4 211.1 287.1 207.8 304.4 207.8 313 204.5 321.7 201.3 330.3 201.3 339 198 486.2 198 494.8 194.7 598.7 194.7 607.3 191.4 616 191.4"/>
  <path class="line-us" d="M62 230.8 70.7 230.8 79.3 217.7 88 194.7 96.6 183.8 105.3 179.4 113.9 172.8 122.6 161.9 131.3 159.7 139.9 157.5 148.6 157.5 157.2 156.4 165.9 150.9 174.5 146.6 183.2 145.5 217.8 145.5 226.5 143.3 235.1 142.2 243.8 141.1 261.1 141.1 269.8 138.9 287.1 138.9 295.7 136.7 304.4 135.6 373.6 135.6 382.3 134.5 390.9 133.4 460.2 133.4 468.8 132.3 494.8 132.3 503.5 133.4 616 133.4"/>
  <g class="legend">
  <path class="line-us" d="M330 53 H344"/>
  <text x="348" y="56">C1 full</text>
  <path class="line-them" d="M407.4 53 H421.4"/>
  <text x="425.4" y="56">B1 held</text>
  <path class="line-them dash" d="M484.8 53 H498.8"/>
  <text x="502.8" y="56">D1 once</text>
  </g>
</svg>
</figure>

The share of answers with an answer file in the knowledge base, by decoded token, per arm (Figure 9.12-5): C1 opens with one on 61.7% of answers and holds one on 83.1% when the answer begins; B1, held through its reasoning, is still at 61.7% there. What it brings in is most of what the opening missed. An answer that ended before a position is read at its last token.

<figure class="fig">
<svg viewBox="0 0 640 188" role="img" aria-label="Figure 9.12-6. Mean recall of the answers by whether their projection held an answer file for the first answer token, with 95% bootstrap intervals over questions: answer file placed (657 answers): 62.9% (58.0% to 67.7%); not placed (239 answers): 16.2% (9.0% to 24.5%).">
  <text class="ttl" x="16" y="20">Figure 9.12-6 · Recall when the answer file is in view</text>
  <text class="ttl-sub" x="16" y="38">mean recall by whether an answer file was placed for the first answer token · 95% interval</text>
  <path class="grid" d="M250 66 V162 M300 66 V162 M350 66 V162 M400 66 V162 M450 66 V162 M500 66 V162 M550 66 V162 M600 66 V162"/>
  <text class="tick mid" x="250" y="176">0%</text>
  <text class="tick mid" x="300" y="176">10%</text>
  <text class="tick mid" x="350" y="176">20%</text>
  <text class="tick mid" x="400" y="176">30%</text>
  <text class="tick mid" x="450" y="176">40%</text>
  <text class="tick mid" x="500" y="176">50%</text>
  <text class="tick mid" x="550" y="176">60%</text>
  <text class="tick mid" x="600" y="176">70%</text>
  <text class="cat" x="16" y="84">Answer file placed</text>
  <text class="cat-sub" x="16" y="98">657 answers</text>
  <rect class="us" x="250" y="75" width="314.3" height="22"/>
  <path class="grid base" d="M539.9 80 V92 M539.9 86 H588.5 M588.5 80 V92"/>
  <text class="v-us" x="596.5" y="90">62.9%</text>
  <text class="cat" x="16" y="130">Not placed</text>
  <text class="cat-sub" x="16" y="144">239 answers</text>
  <rect class="us-soft" x="250" y="121" width="81.1" height="22"/>
  <path class="grid base" d="M294.8 126 V138 M294.8 132 H372.3 M372.3 126 V138"/>
  <text class="v-us" x="380.3" y="136">16.2%</text>
</svg>
</figure>

Recall with and without the answer file placed for the first answer token (Figure 9.12-6): 62.9% over the 657 answers that held one and 16.2% over the 239 that did not.

**Against text search.** Handed the files a BM25 text search ranks best for the question, as plain text, the model recalls **51.7%** (44.8 to 58.5), level with the memory's 53.0% (C1 − TS +1.3 points, −5.9 to +8.8). The two are level in sum and unlike in kind. The memory leads where a question does not name what it is after: on architectural questions 65.1% against 54.2%, and on transitive ones 59.1% against 53.8%. Text search leads on direct questions, which name an identifier to match: 47.3% against 35.2%. The memory reaches that recall with no file handed over as text: what it places is stored K/V.

**Against reading with tools.** The contrast with reading the source with tools stands outside the five, which are corrected without it (Figure 9.12-2b):

<figure class="fig">
<svg viewBox="0 0 640 134" role="img" aria-label="Figure 9.12-2b. The effect of each contrast on mean recall over 128 paired questions, with its 95% bootstrap interval and Holm-corrected Wilcoxon p-value: Provenance memory against tool use (C1 − T1 · Holm p = 1.5e-19), −46.3 points (−52.0 to −40.8).">
  <text class="ttl" x="16" y="20">Figure 9.12-2b · The memory against the baselines</text>
  <text class="ttl-sub" x="16" y="38">paired difference in mean recall, points · 128 questions · 95% interval · faded: Holm p ≥ 0.05</text>
  <path class="grid" d="M372 66 V110 M410.7 66 V110 M449.3 66 V110 M488 66 V110 M526.7 66 V110 M565.3 66 V110 M604 66 V110"/>
  <text class="tick mid" x="372" y="124">−60</text>
  <text class="tick mid" x="410.7" y="124">−50</text>
  <text class="tick mid" x="449.3" y="124">−40</text>
  <text class="tick mid" x="488" y="124">−30</text>
  <text class="tick mid" x="526.7" y="124">−20</text>
  <text class="tick mid" x="565.3" y="124">−10</text>
  <text class="tick mid" x="604" y="124">0</text>
  <path class="parity" d="M604 66 V110"/>
  <text class="cat" x="16" y="82">Provenance memory against tool use</text>
  <text class="cat-sub" x="16" y="96">C1 − T1 · Holm p = 1.5e-19</text>
  <path class="line-us" d="M403.1 84 H446.2"/>
  <circle class="dot-us" cx="425" cy="84" r="6"/>
  <text class="v-us mid" x="425" y="74">−46.3</text>
</svg>
</figure>

How much of the answer was in front of the model, and how much of that did it use? For each expected item we look in the text the model held as its answer began, the sections then placed, by the same spellings recall matches [R35]:

| Arm | Items | In an answer file's text | Named, when there | Named, when not | Anywhere in view | Named, when anywhere |
|---|---:|---:|---:|---:|---:|---:|
| D1 (placed once, at the opening) | 309 | 45.0% | 87.8% | 18.8% | 60.5% | 80.7% |
| C1 (the memory) | 927 | 68.4% | 70.5% | 14.3% | 78.5% | 66.3% |

Reprojection puts more of the answer in front of the model, 68.4% of the expected items in an answer file's text against 45.0%, and the model names a smaller share of what it then holds, 70.5% against 87.8%. The two shares are not of the same items, since the files the reasoning finds belong to questions the opening missed. Recall is still to be won here, in how much the model names from a file it finds late. The bottleneck has moved from finding to reading: an answer file is in the working set for 83% of questions as the answer begins, and recall is 53.0%.

**What an answer costs.** The memory exists so that a question about known work does not begin with reading it again. Its measure is therefore recall and time together. Two arms are asked in one shuffled queue, under the same load. The memory alone (C1) shows what can be answered without reading. The tools alone (T1) show what reading costs when nothing is remembered.

| Arm | Answers from | Recall | Median seconds an answer | Mean tool calls |
|---|---|---:|---:|---:|
| C1 | memory | 53.0% | 176 | 0 |
| T1 | tools | 99.3% | 357 | 11.5 |

Seconds run from the request to the answer's last token. A question's time is the mean over its answers, and differences are paired by question (Figure 9.12-8).

<figure class="fig">
<svg viewBox="0 0 640 200" role="img" aria-label="Figure 9.12-8. Mean recall and median seconds an answer over 128 questions: Memory 53.0% in 176 seconds with 0.0 tool calls; Tools 99.3% in 357 seconds with 11.5 tool calls.">
  <text class="ttl" x="16" y="20">Figure 9.12-8 · What an answer is worth, and what it costs</text>
  <text class="ttl-sub" x="16" y="38">128 questions · left: mean recall · right: median seconds an answer</text>
  <path class="grid" d="M150 68 V166 M250 68 V166 M350 68 V166"/>
  <text class="tick mid" x="150" y="182">0%</text>
  <text class="tick mid" x="250" y="182">50%</text>
  <text class="tick mid" x="350" y="182">100%</text>
  <path class="grid" d="M410 68 V166 M455.5 68 V166 M501 68 V166 M546.5 68 V166 M592 68 V166"/>
  <text class="tick mid" x="410" y="182">0 s</text>
  <text class="tick mid" x="455.5" y="182">100 s</text>
  <text class="tick mid" x="501" y="182">200 s</text>
  <text class="tick mid" x="546.5" y="182">300 s</text>
  <text class="tick mid" x="592" y="182">400 s</text>
  <text class="cat" x="16" y="95">Memory</text>
  <text class="cat-sub" x="16" y="109">0.0 tool calls</text>
  <rect class="us" x="150" y="87" width="106.1" height="20"/>
  <text class="v-us" x="261.1" y="101">53.0%</text>
  <rect class="us" x="410" y="87" width="80" height="20"/>
  <text class="v-us" x="495" y="101">176 s</text>
  <text class="cat" x="16" y="141">Tools</text>
  <text class="cat-sub" x="16" y="155">11.5 tool calls</text>
  <rect class="them" x="150" y="133" width="198.7" height="20"/>
  <text class="v-them" x="353.7" y="147">99.3%</text>
  <rect class="them" x="410" y="133" width="162.4" height="20"/>
  <text class="v-them" x="577.4" y="147">357 s</text>
</svg>
</figure>

From memory alone an answer takes on average 172 seconds less than with the tools (−198 to −145) and makes no call at all, and it names about half of what the tools' answers name: about half the answers, in under half the time, without opening a file.

**Retrieved is not read.** Finding the right file and having the model use it are separate problems. Three times the answer file was in place and the model still failed to read it, each time for a different reason with its own repair: where the file was placed, what its bottom layers carried, and what stood beside it.

**Reading what is placed.** Where the memory's files are placed decides how well they are read. On Flash-Next we first placed them as sealed turns of the conversation. The model named 69.9% of the expected items such a turn carried, and 96.0% given the same selection as text [R30]. The gap was in how the model read the placement, not in what provenance selected. On seven questions the model held the answer files whole and named nothing from them: it read the slot as one confused dialogue, crediting a file's content to its neighbour. Re-prefilling every piece fresh changed nothing, so the presentation, not the K/V, was at fault. The same selection placed at the end of the system prompt, in the model's own knowledge format, named 16 of 16 in-view items where the turns named 0 [R36]; the memory is placed there (§6.5).

One failure survives the move. When two files of one shape, such as two repositories' `Cargo.toml`, are sealed apart, the model tells them apart only by which sits nearer the question, though a fresh prefill of the same prompt tells them apart wherever they sit. Models keep track of entities by an ordering, *the first, the second*, and a section computed separately cannot take part in it [Feng & Steinhardt, ICLR 2024; Dai et al., EMNLP 2024]. So each section is sealed behind its *bearings*, its repository's root listing and its folder's, and every collection behind a record of its own kind that is never placed. T1, reading the source with tools, is the reference for what the questions allow: 99.3%.

**Reading what is sealed.** Placed and given its bearings, a file was still doubted. A question about `ground_lens.rs` (`crates/sim/src/ascii_map/ground_lens.rs` in the workspace's `battle-cities` repository) would open "the knowledge base shows the file at …? Actually …", and once the model took another file's content for the asked one's. We asked 16 held-out questions through production's own sealed turn. In 6 the model read its file cleanly, taking it from the knowledge base without doubting its path or reaching for a tool to read it. A fresh prefill of the same prompt read all 16.

Swapping parts between the two shows where the loss is: in the sealed K/V, not in the reader's recurrent state or the selection. Fresh K/V under production's recurrence reads 16, and the sealed K/V reads 10 under either recurrence. Most of it sits in one layer's keys, KV layer 0, which has three Gated DeltaNet blocks below it and no attention at all. So the fault lies in the recurrence the seal carried into the section (§11.2, *What the recurrence carries into a sealed section*). The K/V of the bottom layers still carries the listings the section was sealed behind, the very lines that name the file and its siblings. It carries them along every key direction the section never overwrites, which for a path or an identifier is most of them. When the reader's query asks for the path, rows of other files answer to it.

The fix is to make the bottom of each section its own. At its seal, each section is prefilled a second time, alone, from an empty state through the model's first eight layers. Its first two KV layers, K and V, then replace the ones its first prefill wrote. Every layer above keeps the bearings it was sealed behind. The two layers depend on the section's tokens alone, so they are the same wherever it lands. They cost a fifth of a seal's prefill, once, and nothing at read:

| First KV layers of each placed section | Clean reads, seed 1 | Seed 2 |
|---|---:|---:|
| as sealed behind its bearings | 6 / 16 | 9 / 29 |
| recomputed in place, as a fresh prefill computes them | 9 / 16 | 12 / 29 |
| layer 0 recomputed, its state started empty at each section | 12 / 16 | 12 / 29 |
| **layers 0–1 prefilled from the section alone, K and V** | **14 / 16** | **19 / 29** |
| layers 0–2 from the section alone | — | 20 / 29 |
| every layer from the section alone | ~2 / 16 | — |
| a fresh prefill of the whole prompt | 16 / 16 | — |

Seed 1's rows from the section alone carry the flat dimensions of K only, seed 2's every dimension; the flat arm read 17 of 29 on seed 2. Two results stand out. First, a layer recomputed exactly as a fresh prefill would compute it reads worse than one restarted at every section. In a sealed slot the upper layers were computed behind each section's own bearings, so an exact bottom brings in a second foreign context rather than the right one. Second, a section with no prefix at all reads best at the bottom and worst everywhere, so the bearings are needed above and harmful below.

Both layers are needed, and both of K and V: layer 0 alone, or V alone, reads as the restart does. Stored at the seal's own formats, Q8_0 or Q4_0, they lose nothing the draws can tell [R37 §12.3–§13], [R38 §7]. The battery's memory is sealed this way.

**Reading sections together.** With bearings above and its own layers below, a section still met the fault of §9.11.2 in another form. Alone with the prompt, the model read its file every time. Beside three or more other files it named the right file in 1 case of 9, where a fresh prefill of the same prompt named it in 8. The failures took a function found in one file for a neighbour's. Precision was not the cause, since it failed at Q8 as at C5, and neither was the reader's own recurrent state, under which a fresh K/V read correctly. Nothing stored was wrong. But nothing stored had been computed in the presence of anything beside it.

Recomputing the first 1,024 tokens of every placed section in one continuous run repaired it: 11 of 11 hard cases, and 47.2% against 40.8% on a lighter, 120-question form of the battery. The price was eleven seconds an opening and a third of every section re-read, so that much of the content was no longer the store's.

What the repair needed was not the tokens but the run. So each section is sealed under a header written for it, its knot (§6.5), and only the knots are computed live, on one stem; the branches stay the store's. We tested this on direct questions of the battery that the memory had answered wrongly or in part with an answer file placed: thirteen questions for the rows of 26 cases, eleven for the row of 22, seven for the rows of 14. Each question makes two cases. Both lay out the answer files and ten of the other files that run had placed, one with the answer files beside the question and one with them farthest from it. The score is the share of its answer files a reply names [R7 §4]:

| Each section stored | Computed live | Cases | Answer files named | Wait before the first token |
|----------|-------|--:|----:|---:|
| as it stands | nothing | 26 | 41% | 4.1 s |
| as it stands | its first 128 tokens | 26 | 47% | 5.5 s |
| under a header of its file's opening comment and its parts' scopes | nothing | 26 | 52% | 4.5 s |
| **under its header** | **its first 128 tokens, the header first** | 26 | **64%** | **4.9 s** |
| as it stands | its first 1,024 tokens | 26 | 63% | 15.9 s |
| as it stands, a header computed live above it | the header | 22 | 36% (38% with none) | |
| under a 48-token line the model writes | the header's 160 tokens | 14 | 50% (38% as it stands) | 5.9 s |
| **under a 128-token paragraph the model writes** | **its first 256 tokens, which hold the header** | 14 | **69%** (38% as it stands) | 4.9 s |

The table shows three things. First, the knot rule (§6.5). Computed live above a body that was sealed without it, the header does nothing (36% against 38%). Sealed with the body and never recomputed, it lifts 41% to 52%. Sealed with the body and computed live, it reaches 64%: paired by case against the sections as stored, +23 points (standard error 9), better on 11 cases and worse on 4. The gain falls where reading was worst. With the answer files farthest from the question the stored sections read 33% and the tree 75%; beside the question they read 50% and 53%. Second, what the header says matters, because the bodies see one another through nothing else. A paragraph that names what the section calls and is called by reads far better than a line that only says what it is: under the paragraph, replies name 69% of the answer files against 38% (+31 points, standard error 13; better on 7 of the 14 cases, worse on 1), and 67% against 17% counting only the finished answer and not the reasoning [R7 §4.3]. That trial stopped at 14 cases, when the build that seals every section this way replaced the one under test. Third, the live cost is only the headers', about 200 tokens a section, whatever the sections' size and the depth of the context.

We also tried sealing each file behind its neighbours' headers, with gaps where their bodies would stand. That reads 70% on the 26 cases against the header's 64%, a difference inside their noise, so the ingest keeps its simpler seal [R7 §4.4]. Sections under 256 tokens say their file's opening line in place of a summary. The battery runs on a memory sealed under these headers, and recalls 53.0% from it.

**Ranking, apart from the answers.** How well does the scan rank files, whatever the model then does with them? A scoring lab (`provenance_gates lab`) probes each question once through the daemon, prefilled and decoded through its thinking, and scans its votes against every ingested file on the resident gallery. It then re-ranks on the host under formulas read from a file, so every variant scores the same votes. The limit it found was the number of votes per token (§6.3); every non-linear alternative tried scored below summed `z × margin` [R39]. On the gallery of 2026-11-24 (7,943 files, 36.1M tokens, every probe fresh [R40]), 121 of the battery's questions can be ranked (Figure 9.12-7); the other seven name only files since split away:

| Probe | Questions | hit@1 | hit@5 | hit@10 | hit@100 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| Question and decoded thinking, 128-question battery | 121 | 0.49 | 0.69 | 0.74 | 0.88 | 0.578 |
| Same, the pilot's 23 file-answered questions (2026-11-20) | 23 | 0.65 | 0.83 | 0.87 | | 0.713 |
| The pilot's 23, decoded thinking alone | 23 | 0.61 | 0.83 | 0.83 | | 0.676 |
| The pilot's 23, the question alone | 23 | 0.43 | 0.78 | 0.78 | | 0.573 |
| A random ranking of 7,943 files | | 0.00032 | 0.0016 | 0.0032 | 0.032 | |

<figure class="fig">
<svg viewBox="0 0 640 334" role="img" aria-label="Figure 9.12-7. The share of the 121 questions whose best-ranked answer file lies within the top k of the gallery's 7,943 files, with a 95% bootstrap band over questions: 49% at k = 1, 69% at k = 5, 74% at k = 10, 88% at k = 100; a random ranking of the gallery would reach 3% at k = 100.">
  <text class="ttl" x="16" y="20">Figure 9.12-7 · The needle in the haystack</text>
  <text class="ttl-sub" x="16" y="38">share of 121 questions with an answer file in the top k of 7,943 files · band: 95% bootstrap</text>
  <path class="grid" d="M62 235 H616 M62 180 H616 M62 125 H616 M62 70 H616"/>
  <text class="tick" x="54" y="293.5" text-anchor="end">0%</text>
  <text class="tick" x="54" y="238.5" text-anchor="end">25%</text>
  <text class="tick" x="54" y="183.5" text-anchor="end">50%</text>
  <text class="tick" x="54" y="128.5" text-anchor="end">75%</text>
  <text class="tick" x="54" y="73.5" text-anchor="end">100%</text>
  <path class="grid base" d="M62 290 H616"/>
  <path class="grid" d="M62 70 V290 M145.4 70 V290 M255.6 70 V290 M339 70 V290 M422.4 70 V290 M532.6 70 V290 M616 70 V290"/>
  <text class="tick mid" x="62" y="306">1</text>
  <text class="tick mid" x="145.4" y="306">2</text>
  <text class="tick mid" x="255.6" y="306">5</text>
  <text class="tick mid" x="339" y="306">10</text>
  <text class="tick mid" x="422.4" y="306">20</text>
  <text class="tick mid" x="532.6" y="306">50</text>
  <text class="tick mid" x="616" y="306">100</text>
  <text class="t-dim mid" x="339" y="324">k, the rank cut-off (log scale)</text>
  <path class="area-us" d="M62 162.7 L145.4 142.7 L194.2 137.3 L228.8 120.9 L255.6 119.1 L277.5 117.3 L296.1 117.3 L312.2 113.6 L326.3 110 L339 110 L350.5 110 L360.9 108.2 L370.6 102.7 L379.5 100.9 L387.8 99.1 L395.5 99.1 L402.8 95.5 L409.7 93.6 L416.2 93.6 L422.4 93.6 L428.3 93.6 L433.9 93.6 L439.2 93.6 L444.3 93.6 L449.2 91.8 L453.9 91.8 L458.5 91.8 L462.9 91.8 L467.1 91.8 L471.2 91.8 L475.1 91.8 L478.9 91.8 L482.6 91.8 L486.2 91.8 L489.7 91.8 L493.1 91.8 L496.4 91.8 L499.6 91.8 L502.7 91.8 L505.8 90 L508.7 90 L511.6 90 L514.5 90 L517.2 90 L519.9 90 L522.6 90 L525.2 90 L527.7 90 L530.2 90 L532.6 90 L535 90 L537.3 90 L539.6 90 L541.9 90 L544.1 90 L546.2 90 L548.4 90 L550.5 90 L552.5 90 L554.5 90 L556.5 90 L558.5 88.2 L560.4 88.2 L562.3 88.2 L564.2 88.2 L566 88.2 L567.8 88.2 L569.6 88.2 L571.4 88.2 L573.1 88.2 L574.8 88.2 L576.5 88.2 L578.1 88.2 L579.8 88.2 L581.4 86.4 L583 86.4 L584.6 86.4 L586.1 86.4 L587.6 86.4 L589.2 86.4 L590.7 86.4 L592.1 86.4 L593.6 86.4 L595 86.4 L596.4 84.5 L597.9 84.5 L599.2 84.5 L600.6 84.5 L602 84.5 L603.3 84.5 L604.7 84.5 L606 84.5 L607.3 84.5 L608.6 84.5 L609.8 84.5 L611.1 84.5 L612.3 84.5 L613.6 84.5 L614.8 84.5 L616 84.5 L616 108.2 L614.8 108.2 L613.6 108.2 L612.3 108.2 L611.1 108.2 L609.8 108.2 L608.6 108.2 L607.3 111.8 L606 111.8 L604.7 111.8 L603.3 111.8 L602 111.8 L600.6 111.8 L599.2 111.8 L597.9 111.8 L596.4 111.8 L595 113.6 L593.6 113.6 L592.1 113.6 L590.7 113.6 L589.2 113.6 L587.6 113.6 L586.1 113.6 L584.6 113.6 L583 113.6 L581.4 113.6 L579.8 115.5 L578.1 115.5 L576.5 115.5 L574.8 115.5 L573.1 115.5 L571.4 115.5 L569.6 115.5 L567.8 115.5 L566 115.5 L564.2 115.5 L562.3 115.5 L560.4 115.5 L558.5 115.5 L556.5 117.3 L554.5 117.3 L552.5 117.3 L550.5 117.3 L548.4 117.3 L546.2 117.3 L544.1 117.3 L541.9 117.3 L539.6 117.3 L537.3 117.3 L535 117.3 L532.6 117.3 L530.2 117.3 L527.7 117.3 L525.2 117.3 L522.6 117.3 L519.9 117.3 L517.2 117.3 L514.5 117.3 L511.6 117.3 L508.7 117.3 L505.8 117.3 L502.7 119.1 L499.6 120.9 L496.4 120.9 L493.1 120.9 L489.7 120.9 L486.2 120.9 L482.6 120.9 L478.9 120.9 L475.1 120.9 L471.2 120.9 L467.1 120.9 L462.9 120.9 L458.5 120.9 L453.9 120.9 L449.2 120.9 L444.3 124.5 L439.2 124.5 L433.9 124.5 L428.3 124.5 L422.4 124.5 L416.2 124.5 L409.7 124.5 L402.8 126.4 L395.5 130 L387.8 130 L379.5 131.8 L370.6 135.5 L360.9 140.9 L350.5 142.7 L339 142.7 L326.3 142.7 L312.2 146.4 L296.1 151.8 L277.5 151.8 L255.6 155.5 L228.8 157.3 L194.2 173.6 L145.4 180.9 L62 202.7 Z"/>
  <path class="line-them dash" d="M62 289.9 L145.4 289.9 L194.2 289.8 L228.8 289.7 L255.6 289.6 L277.5 289.6 L296.1 289.5 L312.2 289.4 L326.3 289.4 L339 289.3 L350.5 289.2 L360.9 289.2 L370.6 289.1 L379.5 289 L387.8 288.9 L395.5 288.9 L402.8 288.8 L409.7 288.7 L416.2 288.7 L422.4 288.6 L428.3 288.5 L433.9 288.4 L439.2 288.4 L444.3 288.3 L449.2 288.2 L453.9 288.2 L458.5 288.1 L462.9 288 L467.1 288 L471.2 287.9 L475.1 287.8 L478.9 287.7 L482.6 287.7 L486.2 287.6 L489.7 287.5 L493.1 287.5 L496.4 287.4 L499.6 287.3 L502.7 287.3 L505.8 287.2 L508.7 287.1 L511.6 287 L514.5 287 L517.2 286.9 L519.9 286.8 L522.6 286.8 L525.2 286.7 L527.7 286.6 L530.2 286.5 L532.6 286.5 L535 286.4 L537.3 286.3 L539.6 286.3 L541.9 286.2 L544.1 286.1 L546.2 286.1 L548.4 286 L550.5 285.9 L552.5 285.8 L554.5 285.8 L556.5 285.7 L558.5 285.6 L560.4 285.6 L562.3 285.5 L564.2 285.4 L566 285.3 L567.8 285.3 L569.6 285.2 L571.4 285.1 L573.1 285.1 L574.8 285 L576.5 284.9 L578.1 284.9 L579.8 284.8 L581.4 284.7 L583 284.6 L584.6 284.6 L586.1 284.5 L587.6 284.4 L589.2 284.4 L590.7 284.3 L592.1 284.2 L593.6 284.1 L595 284.1 L596.4 284 L597.9 283.9 L599.2 283.9 L600.6 283.8 L602 283.7 L603.3 283.7 L604.7 283.6 L606 283.5 L607.3 283.4 L608.6 283.4 L609.8 283.3 L611.1 283.2 L612.3 283.2 L613.6 283.1 L614.8 283 L616 282.9"/>
  <path class="line-us" d="M62 182.7 L145.4 162.7 L194.2 155.5 L228.8 139.1 L255.6 137.3 L277.5 133.6 L296.1 133.6 L312.2 130 L326.3 126.4 L339 126.4 L350.5 126.4 L360.9 124.5 L370.6 119.1 L379.5 115.5 L387.8 113.6 L395.5 113.6 L402.8 110 L409.7 108.2 L416.2 108.2 L422.4 108.2 L428.3 108.2 L433.9 108.2 L439.2 108.2 L444.3 108.2 L449.2 106.4 L453.9 106.4 L458.5 106.4 L462.9 106.4 L467.1 106.4 L471.2 106.4 L475.1 106.4 L478.9 106.4 L482.6 106.4 L486.2 106.4 L489.7 106.4 L493.1 106.4 L496.4 106.4 L499.6 106.4 L502.7 104.5 L505.8 102.7 L508.7 102.7 L511.6 102.7 L514.5 102.7 L517.2 102.7 L519.9 102.7 L522.6 102.7 L525.2 102.7 L527.7 102.7 L530.2 102.7 L532.6 102.7 L535 102.7 L537.3 102.7 L539.6 102.7 L541.9 102.7 L544.1 102.7 L546.2 102.7 L548.4 102.7 L550.5 102.7 L552.5 102.7 L554.5 102.7 L556.5 102.7 L558.5 100.9 L560.4 100.9 L562.3 100.9 L564.2 100.9 L566 100.9 L567.8 100.9 L569.6 100.9 L571.4 100.9 L573.1 100.9 L574.8 100.9 L576.5 100.9 L578.1 100.9 L579.8 100.9 L581.4 99.1 L583 99.1 L584.6 99.1 L586.1 99.1 L587.6 99.1 L589.2 99.1 L590.7 99.1 L592.1 99.1 L593.6 99.1 L595 99.1 L596.4 97.3 L597.9 97.3 L599.2 97.3 L600.6 97.3 L602 97.3 L603.3 97.3 L604.7 97.3 L606 97.3 L607.3 97.3 L608.6 95.5 L609.8 95.5 L611.1 95.5 L612.3 95.5 L613.6 95.5 L614.8 95.5 L616 95.5"/>
  <circle class="dot-us" cx="62" cy="182.7" r="5.5"/>
  <text class="v-us" x="72" y="174.7">49% at 1</text>
  <circle class="dot-us" cx="255.6" cy="137.3" r="5.5"/>
  <text class="v-us" x="265.6" y="129.3">69% at 5</text>
  <g class="legend">
  <path class="line-us" d="M330 53 H344"/>
  <text x="348" y="56">best answer-file rank</text>
  <path class="line-them dash" d="M494.2 53 H508.2"/>
  <text x="512.2" y="56">random ranking</text>
  </g>
</svg>
</figure>

An answer file is first of 7,943 on 49% of questions and in the top five on 69%, about 1,500 and 430 times a random ranking. This is by sign agreement alone, with no text index and no embedding model. The figures are for the folded signature and vote scoring, as measured on that gallery; the three-phase selection over unfolded layers is measured by what it places (§6.7). By kind, an answer file is first on 43% of direct, 52% of transitive and 50% of architectural questions. Most misses lose their top places to the same few files, which score on every question (`tests_grid.rs`, `file_grep.yaml`, `tasks.rs`, `AGENTS.md`).

**The pilot.** A 24-question pilot, run on production (then Flash-Next) from 2026-11-10 as retrieval changed (57.6% → 62.2% by 2026-11-20; [R41]), first measured reasoning-time reprojection. A daemon-wide switch, `reproject_in_thinking: false`, skips every boundary inside the think block and keeps the rest: the opening, the answer's boundaries, and one reprojection on `</think>`. Over three runs per arm at one build [R42], reprojecting averaged **57.3%** and holding **38.8%**. Every held run scored below every reprojecting run (p = 0.05, one-sided permutation), and per question reprojection won 14 to 4 (sign test, p = 0.031). The 128-question battery, on a memory whose opening finds far more than the pilot's did, measures the same contrast at +4.7 points (+0.5 to +9.1).

**What the answers show.** The memory holds documentation and module structure better than it holds the call graph. Answers cite their sources, such as a design document's section or a module header. When the model had not read the source it said so, and declined rather than invent. The errors we found on reading are near-misses, not invented names: a constant placed in the header beside the one that defines it, an out-of-date caller.

**What is public.** The source, the raw measurement rows, the battery with its ground truth and analysis [R43], [R34], the pilot's results and the scoring lab with its formulas [R44] are in the repository (Appendix A). The live system is open to signed-in users; the ingested conversation is not released.

### 9.13 The System as Its Own Workload

The system is also in use, and use tests what no benchmark can: memory that outlives the process that wrote it, written by one model and read by another. The journal store has one master journal per group, with `people/`, `conversations/`, `topics/`, `threads/` and `bots/`. It holds minute-stamped records written by whichever agent is speaking, each naming its author and account. The memory is therefore in no model's weights, and changing the model does not orphan it.

The retrieval numbers of §9.11.1 and §9.12 come from this live gallery, scanned over HTTP while it is written to. What this buys is sessions that survive restarts, a model swap that costs a re-ingest, and an attributable record across agents and months. That is operating experience, not a measured result, and is reported as such.

#### 9.13.1 This paper's revision, as a workload

The system revised much of an earlier version of this paper: a Flash-Next session on the production daemon ran 85 tool rounds over ~320K tokens and made thirty-one edits [R45]. It decoded one token for every 2.9 prefilled (82,963 against 238,619), each token prefilled once, where a client re-sending its history would have sent on the order of eighty times as much. Decode held at ~102 t/s at 48K–130K tokens, ~110 at 162K–237K and ~106 at 309K–321K, because the working set does not grow with the history.

OpenRouter's picture of agent traffic is ~87% cached prompt, 12% novel prompt and 1% output, because "an agent re-sends its whole context on every step" [OpenRouter, *Cache is Crucial*, October 2026; 47]; on SWE-bench Verified under OpenHands, input tokens are 97–99% of what agentic coding consumes [Bai et al., arXiv:2604.22750; 48]. Against genuinely new input, this session wrote about four times as much per token read (Figure 9.13-1). OpenRouter does not say what its novel prompt holds, so this is a comparison, not a result. The architecture does not make re-reading a long session cheaper; it makes it unnecessary.

<figure class="fig">
<svg viewBox="0 0 640 128" role="img" aria-label="Figure 9.13-1. Tokens written per token of new input. The revision session decoded one token for every 2.9 prefilled, 0.348. OpenRouter's agentic mix, output against novel prompt, about one in twelve, 0.083.">
  <text class="ttl" x="16" y="20">Figure 9.13-1 · Written per token newly read</text>
  <text class="ttl-sub" x="16" y="36">decoded or output tokens ÷ new input tokens · this session against published agent traffic</text>
  <path class="grid base" d="M200 48 V104"/>
  <text class="cat" x="16" y="64">The revision session</text>
  <text class="cat-sub" x="16" y="77">82,963 ÷ 238,619</text>
  <rect class="us" x="200" y="54" width="310.3" height="16"/>
  <text class="v-us" x="516.3" y="67">1 : 2.9</text>
  <text class="cat" x="16" y="94">OpenRouter, agents</text>
  <text class="cat-sub" x="16" y="107">1% output ÷ 12% novel</text>
  <rect class="them" x="200" y="84" width="75" height="16"/>
  <text class="v-them" x="281" y="97">≈ 1 : 12</text>
</svg>
</figure>

---

## 10. Analysis

### 10.1 Why Coherence Produces Disproportionate Results

Most of the components have precedents; their combination does not, and the parts support one another. More concurrent requests share more expert work, which shrinks the hot set the Markov prefetch must cover. Refreshed activations let the selector's thresholds measure real quality, and take decode drift out of $\varepsilon_{\text{hot}}$. Above all, provenance selection bounds the working set independently of N, and the refresh keeps the hot floor at the seal's threshold. Together they give §11.2's bound, which no KV quantization system states, because none separates depth from the working set.

### 10.2 The VRAM Budget

The engine has no fixed shares. Each card has one span of memory, sized before the weights load and divided between `| persistent tensors | KV regions | per-wave transient tier | expert weights |`. One elastic boundary separates the KV side from the experts, and each side re-checks it before crossing. Concurrent sessions take ground from the expert zone, which then streams more experts through the three-tier cache, and an idle card gives it back (Figures 9.6-4 and 9.6-5). The working set per session is each step's quality ceiling, so the operator can spend more VRAM on concurrency or on working set. Compression multiplies either: at C5 a GiB of KV holds 4.15× the tokens of BF16.

---

## 11. Discussion

### 11.1 The Baseline Problem: Error Growth in Full-Attention Systems

KIVI, KVQuant, TurboQuant and GEAR all work under full attention, where two mechanisms tie stored error to depth. The first is *sequential*: each decoded token's K/V is computed over compressed predecessors, so error enters the residual stream and is inherited [GEAR, Kang et al., 2024]. The second is *exposure*: all N cached tokens enter every step, so both the stored error a step reads and the number of perturbed scores competing for attention grow with N. Neither is specific to compression; F16 rounding is stored error too.

Exposure is not output error. Attention's output is a weighted average of values, so value errors are averaged, not summed, and whether full-attention output error grows with N depends on how attention is spread. Measured, it does not grow within the windows we reach (§9.6.8, Figure 9.6-3): C10's divergence from BF16 on Qwen3.5-9B is 6.5e-3 nats at 4K and 3.5e-3 at 124K, and every whole-prefix model of §9.6 passes its depth gate at C10 at every depth run.

What the literature lacks is a bound on exposure that does not depend on depth. More VRAM delays the threshold, but a context that persists for months is 100 million tokens, which no card holds at F16, and summarization and eviction discard the verbatim detail. §11.2 shows that separating the working set from depth is sufficient. No full-attention system has that property, because its working set is the whole context.

### 11.2 Theorem: Asymptotic Numerical Stability Under Provenance-Selected Attention

Some terms first. A token's *exact* K/V is what the forward that sealed it computed; its stored K/V is what the cache returns. ε(t) denotes the **stored numerical error** of token t: the distance between the two, whatever the format. The results compare a step that reads the stored K/V of its working set with the same step reading the exact K/V of the same set. Lemma 1 bounds the sum of ε(t) over the tokens entering a step, that step's exposure. The theorem bounds what each attention head outputs from them. Neither uses anything specific to compression.

<figure class="fig">
<svg viewBox="0 0 640 224" role="img" aria-label="Figure 11-1. The bound. Under full attention a step's exposure, the summed stored error of the tokens it reads, grows linearly with context depth N; more VRAM only moves the point where tokens must be compressed or evicted. Under provenance-selected attention it is bounded by epsilon hot plus the retrieval budget times epsilon ret, at any depth.">
  <text class="ttl" x="16" y="20">Figure 11-1 · What a step is exposed to, as the context grows</text>
  <text class="ttl-sub" x="16" y="36">summed stored error of the tokens a step reads · schematic</text>
  <path class="ax" d="M70 190 H610 M70 190 V52"/>
  <path class="ax thin" d="M210 56 V190 M330 56 V190"/>
  <path class="c-rise" d="M70 186 L600 58"/>
  <path class="c-flat" d="M70 178 C110 156 140 150 180 148 H600"/>
  <text class="t-rise" x="420" y="118">full attention: Θ(N · ε̄)</text>
  <text class="t-flat" x="300" y="168">provenance: ε_hot + W_warm_max · ε_ret</text>
  <text class="t-dim mid" x="210" y="204">16 GB fills</text>
  <text class="t-dim mid" x="330" y="204">80 GB fills</text>
  <text class="t-dim" x="580" y="206">depth N →</text>
  <text class="t-dim" x="76" y="64">Σ ε(t)</text>
</svg>
</figure>

---

**Lemma 1 (Bounded exposure).** *Let N denote context depth, B the fixed provenance selection token budget (a system constant), W_hot_max the hot tier capacity, W_warm_max = B − W_hot_max the retrieval budget — the tokens selected per step from outside the hot tier, whether they reside in the warm or the cold tier — and ε(t) the stored numerical error of token t under any finite-precision format. Let ε_h, ε_warm and ε_cold bound the per-token error of a hot-, warm- and cold-tier token, ε_hot = W_hot_max · ε_h the hot tier's summed error, and ε_ret = max(ε_warm, ε_cold). Under attentional provenance selection, the stored error every generation step is exposed to is bounded by a constant independent of N:*

$$\sum_{t \in \mathcal{W}} \varepsilon(t) \leq \varepsilon_{\text{hot}} + W_{\text{warm\_max}} \cdot \varepsilon_{\text{ret}} = O(1)$$

*Under full attention the same sum is Θ(N · ε̄), with ε̄ the mean per-token error over the context, and grows without limit while ε̄ stays above zero. The bound's independence of N holds at any hardware scale and in any precision format; the format sets the constant, through ε_hot and ε_ret.*

---

**Proof of Lemma 1.** Partition the context into three tiers as N grows.

*Hot tier* (H): tokens always present in the working set. |H| ≤ W_hot_max is bounded by a system constant independent of N. Tokens in H are sealed from a prefill refresh, or belong to the live turn, whose length the budget counts and whose tail is held at F16: each block's stored error is bounded by the selection kernel's threshold, so each token carries at most ε_h and together at most ε_hot = W_hot_max · ε_h, a small constant independent of N.

*Warm tier* (W_warm): tokens eligible for retrieval but not permanently resident. The provenance selection mechanism operates under the fixed budget B — at most W_warm_max tokens from outside the hot tier can be selected per generation step, from the warm and cold tiers together, regardless of how large either grows with N. This bound is structural: the selection kernel enforces it by construction. Let k_warm and k_cold be the numbers of warm- and cold-tier tokens a step selects; the budget enforces k_warm + k_cold ≤ W_warm_max. The warm tier's aggregate error contribution per step is therefore at most:

$$\sum_{t \in W_{\text{warm}} \cap \mathcal{W}} \varepsilon(t) \leq k_{\text{warm}} \cdot \varepsilon_{\text{warm}} \leq W_{\text{warm\_max}} \cdot \varepsilon_{\text{warm}} = O(1)$$

a constant independent of N.

*Cold tier* (C): all remaining tokens. As N → ∞, |C| → ∞ while the retrieval budget W_warm_max stays fixed. A cold token is read only when a step selects it, and then within the budget, so the cold tier's contribution per step is at most:

$$\sum_{t \in C \cap \mathcal{W}} \varepsilon(t) \leq k_{\text{cold}} \cdot \varepsilon_{\text{cold}}$$

Boundary tokens fall under the same per-token bound: on the attention-only models their K/V is constructed against the current assembly (§5.1), and on the recurrent lineage they are sealed like interior ones (§5.1).

Summing across tiers, with k_warm + k_cold ≤ W_warm_max at every step — the budget is enforced per step, not on average, so the bound holds for each step and not only in expectation:

$$\sum_{t \in \mathcal{W}} \varepsilon(t) \leq \varepsilon_{\text{hot}} + k_{\text{warm}} \cdot \varepsilon_{\text{warm}} + k_{\text{cold}} \cdot \varepsilon_{\text{cold}} \leq \varepsilon_{\text{hot}} + W_{\text{warm\_max}} \cdot \varepsilon_{\text{ret}} = O(1)$$

□

---

**Theorem (Asymptotic Numerical Stability).** *Take one attention head of one layer at one step: query q, scale 1/√d, an attended set 𝒲 of n tokens, logits s_t = q · k_t / √d and weights p = softmax(s). Let each attended token's stored key and value differ from their exact values by δk_t and δv_t, with ‖δv_t‖ ≤ ε_V and a logit perturbation |q · δk_t| / √d ≤ η for every t ∈ 𝒲, and let R_V = max_t ‖v_t − c‖ be the radius of the exact values about any centre c.*

*(a) Bounded perturbation. The head's output o = Σ_t p_t v_t moves by at most*

$$‖\tilde{o} - o‖ \leq \varepsilon_V + \left(e^{2\eta} - 1\right) R_V \approx \varepsilon_V + 2\eta R_V$$

*(b) Bounded dilution. Let r ∈ 𝒲 be a token the step needs, its logit ahead of every other attended token's by a margin of at least Δ > 2η. Its weight, read from the stored K/V, keeps*

$$\tilde{p}_r \geq \frac{1}{1 + (n - 1)\, e^{-(\Delta - 2\eta)}}$$

*and if every other attended token's logit lies within Δ_max of r's, its exact weight is at most* $1 / (1 + (n - 1) e^{-\Delta_{max}})$.

*(c) Under provenance selection, n ≤ B at any depth and every sealed token attended was sealed at the selector's threshold (Corollary 1): the perturbation of (a) is bounded by a constant and, for a token selection holds with margin Δ, its weight is bounded below by a constant, so the ratio of the signal a step needs to the perturbation it carries, measured against R_V, is bounded below independently of N. Under full attention n = N: the perturbation bound of (a) is the same, but among distractors within Δ_max of it the needed token's weight falls as Θ(1/N), so the signal the perturbation is measured against vanishes with depth.*

**Proof.** Write s̃_t = s_t + δ_t, with |δ_t| ≤ η. For (a), for each t,

$$\frac{\tilde p_t}{p_t} \;=\; e^{\delta_t}\,\frac{\sum_u e^{s_u}}{\sum_u e^{s_u + \delta_u}} \;\in\; \left[e^{-2\eta},\, e^{2\eta}\right],$$

so $|\tilde{p}_t - p_t| \leq p_t (e^{2\eta} - 1)$, and summing, $‖\tilde{p} - p‖_1 \leq e^{2\eta} - 1$. The output changes by

$$\tilde o - o \;=\; \sum_t \tilde p_t\, \delta v_t \;+\; \sum_t (\tilde p_t - p_t)\, v_t .$$

The first term is a convex combination of the δv_t, so its norm is at most ε_V. In the second, Σ_t (p̃_t − p_t) = 0, so each v_t may be replaced by v_t − c, and its norm is at most $‖\tilde{p} - p‖_1 R_V \leq (e^{2\eta} - 1) R_V$.

For (b), $\tilde{p}_r = 1 / (1 + \sum_{t \neq r} e^{\tilde{s}_t - \tilde{s}_r})$, and s̃_r − s̃_t ≥ Δ − 2η for each of the n − 1 other tokens, so each term of the sum is at most $e^{-(\Delta - 2\eta)}$. The upper bound on the exact weight is the same sum with each term at least $e^{-\Delta_{max}}$.

Part (c) is (a) and (b) with n ≤ B under selection and n = N under full attention: under selection the ratio of the needed token's weight to the relative perturbation $‖\tilde{o} - o‖ / R_V$ is at least $1 / [(1 + (B - 1) e^{-(\Delta - 2\eta)}) (\varepsilon_V / R_V + e^{2\eta} - 1)]$, a constant of B, the margin and the thresholds. □

**Averaging does not rescue full attention.** If the value errors are independent and zero-mean with spread σ, the value term Σ_t p̃_t δv_t is smaller than (a)'s worst case: its size is about σ‖p̃‖₂, which for weight spread over N comparable tokens is σ/√N. But the needed token's weight in that regime is Θ(1/N), so the ratio of signal to perturbation still falls as Θ(1/√N) with depth. Under selection both are set by B and the thresholds, at any N.

**Recurrent layers.** On the DeltaNet-hybrid models — Flash-Next is 36 Gated DeltaNet layers and 12 attention layers — the recurrent layers store no per-token K/V and read no working set: each holds one fixed-size state per sequence, `[h_v, d_v, d_k]`, kept in F32 and never quantized by the ladder, so what a step reads from them is the same size at any N. Each update is non-expansive — S ← e^g · S, g ≤ 0, then S ← S + β(v − Sk)kᵀ with k l2-normed and β ∈ (0, 1), so S(I − βkkᵀ) has operator norm at most ‖S‖ — and adds one F32 rounding [R46]. An error already in the state is therefore never amplified and decays wherever the gate is below one; the arithmetic is the reference model's own, and the bound neither adds to it nor relies on it: the theorem covers the attention layers, and the recurrent state is shown non-expansive and measured. Measured with all 36 recurrent layers in the path, Flash-Next's divergence from BF16 is flat from 4K to 124K at C0 (2.2e-4 → 1.4e-4 nats) and no higher at 124K than at 4K at C5 (9.8e-3 → 7.6e-3, within 2.1e-2 between) (§9.6.8).

**What the recurrence carries into a sealed section.** Non-expansive is not the same as forgetful. Split a section's first DeltaNet layer exactly: row t's output is $o_t = U_{\le t}\, q_t + S_{in}\, \Phi_{\le t}\, q_t$, the section's own term and a carry-in from the state it was entered with, where $\Phi_{\le t} = \prod_{j \le t} \alpha_j (I - \beta_j \hat k_j \hat k_j^\top)$. With keys l2-normed, each factor contracts only along the key its token writes, so along any direction u the section has not written, $\Phi_{\le t} u = (\prod_j \alpha_j)\, u$: only the gates wear it down. Write the incoming state as its associations, $S_{in} = \sum_i c_i v_i \hat k_i^\top$. The carry-in is then $\sum_i c_i v_i (\hat k_i^\top \Phi_{\le t} q_t)$ — the prefix's values, retrieved by the row's own query along the key directions the section never overwrites. Frequent directions are rewritten within a few rows. A rare one, a path component or an identifier, survives until the gates fade it, which on Qwen4 is thousands of rows. So a section sealed behind a listing carries, in its bottom layers, the listing's answer to its own file's name, and the reader's query for that name finds it there. Nothing above the first attention layer cleans it, because nothing below it attends. The damage is another file's content in the state, not the state itself: restarting each section from the prompt's state, which every placed section shares, reads word for word as restarting it from an empty one. Made from the section alone, its first two KV layers depend on its tokens and nothing else: K is stored un-rotated, the rotary pairs score relative position, and the state below starts empty. They are the same wherever the section is placed and beside whatever else is placed, so they are computed once, at the section's seal, and stand for every placement after it (§9.12, [R38 §7]). The attention tree divides the same carry on purpose. A branch keeps the state it was sealed with, its own knot's and its file's; a knot is computed on the stem, in the state every knot before it left, so what one placed section can know of another is carried there and nowhere else.

**Cost is not error.** The bound is on what a step attends to; the work of choosing it is separate. Exact attention reads at most B tokens a step at any depth. The sign-signature scan that selects them reads every signature in the gallery, so its cost is linear in N, once per reprojection: every 64 decoded tokens, off the decode's critical path (§6.6). Its result is a selection, which the bound covers through the budget whatever the scan's size. The attention tree's stem is also a cost. It computes a knot's tokens for each branch that enters the working set, at most B/h knots for a budget of B tokens and branches of at least h, independent of N, and nothing at a step that places nothing.

---

**Corollary 1 (The threshold bounds every attended token).** *In this system's design, warm- and cold-tier blocks alike originate from prefill-refreshed hot-tier blocks — they were quantized from clean activations and assigned a format by the adaptive per-block selection kernel at threshold θ, θ being the loosest threshold any block was sealed under. Measure ε(t) in the selector's own per-block metric — Q-projected relative error for K, normalised L2 for V — so that θ bounds it directly. Then ε_h ≤ θ and ε_ret ≤ θ, and since W_hot_max + W_warm_max = B:*

$$\sum_{t \in \mathcal{W}} \varepsilon(t) \leq B \cdot \theta, \qquad \text{every attended token's error} \leq \theta$$

*Every token a step attends carries at most the selection kernel's quality threshold, at any depth. The K metric is the error as the query sees it and the V metric the value's, so, for reading queries distributed as the sealing queries were, the thresholds bound the theorem's η and ε_V, relative to each block's scale: each attention head's output moves by a constant the thresholds set. Empirically, at C0 the always-attended blocks reach K_SNR 58.6 dB and V_SNR 58.8 dB (per-block ideal), and Flash-Next's output stays within 4.4e-4 nats of BF16 at C0 and 2.1e-2 at C5, production's sealing level, from 4K to 124K (§9.6.8).*

**Corollary 2 (Hardware independence).** *The bounds contain no term for VRAM: B and θ are settings of the system, not properties of the card. Lemma 1 and the theorem therefore hold unchanged on any hardware. More VRAM raises the depth at which a full-attention system must compress or evict, and does not remove it.*

---

**The contrast is between bounds** (Figure 11-1). Both architectures bound how far stored error moves a head's output; what depth changes is the signal that perturbation competes with. Under provenance selection the attended set is at most B tokens, so a needed token's weight, and with it the signal-to-perturbation ratio, is bounded below at any depth. Under full attention the attended set is the whole context: a needed token's weight falls as Θ(1/N) among comparable distractors, the summed exposure of Lemma 1 grows as Θ(N · ε̄), and in fixed memory M each token's share falls as M/N, so past the depth at which the threshold's format no longer fits, ε_V and η grow with N as well. Neither bound names VRAM: a larger card moves the depth at which full attention must compress or evict, and does not remove it, while B and the thresholds are the same on every card.

**Empirical status.** The premises — a fixed budget, a fixed hot tier, a per-block threshold on everything sealed — hold by construction. Where the attended set is bounded, as on Flash-Next, throughput is flat in depth from 32K to 128K (§9.6.2), and the live session of §9.13.1 keeps decode flat from 48K to 321K. The direct test of the premise is §9.11.2: with the slot capped at 32K and a history twelve times that, reprojection selected every planted turn at C10 and C0 alike, where one-shot and rolling-window arms selected none. The theorem holds each stored token to what its own seal computed; reading together what was sealed apart is the attention tree's work, measured in §9.12.

**Compression moves the constant, never the bound.** A selected cold block contributes its full error at any depth, so aggressive levels on cold K and on V raise ε_cold — a capacity trade bounded by the threshold each block was sealed under. The binding constraints are ε_hot, which the refresh clears of decode drift, and the retrieval threshold θ. The bound holds over whatever selection attends, and is lost only if selection grows the working set with N, which recovers the full-attention regime. Part (b) speaks of a needed token the selection holds; whether selection holds it is retrieval, which §9.12 measures (Figure 9.12-6).

### 11.3 Compression Architecture vs. Compression Primitive

KIVI, KVQuant and TurboQuant optimise the compression *primitive*: given that every block gets a format, which format is best. This paper optimises the *architecture*: when to quantize, what quality to guarantee per block, how to separate error sources, and how error scales with depth. Per-block selection absorbs a primitive's failures, because a block Q4_0 cannot represent gets Q8_0. That is why the adaptive system holds quality at ratios where a single rotation is matched or beaten by plain q4_0 (§B.2). The selector's sink protection covers KVQuant's insight about outliers: a detected sink tightens its block's V threshold and cannot stretch the head's scale. At the two near-lossless levels the `_KS` sub-block format covers it as well. On Llama-3.2-3B, adaptive C5 at 3.27× passes the multi-session identity test (§9.8) where uniform Q4_0 at 3.17× fails, and the query-aware K metric removed the cross-session contamination an isotropic metric produced at C8–C9.

### 11.4 Attention Was Always Retrieval

Attention is retrieval: Q queries K, scores select, V is aggregated by relevance. Standard attention is flat retrieval over N at every step. This system retrieves in two stages. Approximate low-bit attention over the whole unbounded context selects the working set (§6.6), and exact attention then reads what it selected. The exact stage costs the same at every step, and the scan's linear low-bit work runs every 64 tokens, off the decode's critical path.

Selecting is not enough; what is retrieved must also be read as retrieved, and three conditions make it so (§9.12). It is placed as knowledge, not as a turn of the conversation or the only thing of its kind. It is computed with its bearings, behind the listing of the repository and folder it belongs to, while its bottom layers carry nothing but itself. And what is retrieved together is read together only through something computed together: the knots of the attention tree, each sealed with its branch and recomputed on one live stem. The store keeps the content; the coherence is computed, and kept thin.

It is not RAG, and the difference is structural in three ways. *The signal: retrieve before the words form.* RAG retrieves from text, so iterative RAG (FLARE, Self-RAG) must wait for the model to write a query. Q vectors carry what the model is reaching for before any text exists. *Causal continuity.* RAG injects text into a fresh context. This system promotes stored K/V computed in its original causal context, with K stored un-rotated and positioned on read. *Leading the answer.* Reprojection inside the think block, whose K/V is dropped at seal, steers the answer's context by everything the model thought (§6.5). A RAG system given Q→Q matching, causal K/V continuity and retrieval from Q during generation would no longer be RAG; it would be this architecture. §9.12 shows it working: the answer file found among 7,943 by sign agreement alone, and recall of 51% against 32% on the questions whose answer file the opening missed and the reasoning brought in (a split read after the run).

### 11.5 Constraint-Driven Innovation as a Methodology

The system was designed bottom-up from two constraints accepted together: the hardest form of persistent memory, and a hardware ceiling that could not be exceeded. Each thing that would not fit became a design, and each design proved useful beyond the constraint:

- **Native quantized kernels.** Dequantising to BF16 OOMed at 16 GB; inline dequantisation never materialises the copy, and saves its traffic on every card (§8.1).
- **Provenance-selected attention.** The full context could not be held hot; selecting a bounded working set turned out to be the property the theorem uses.
- **Two-phase quantization.** Materialising turns at F16 across hundreds of sessions OOMed; sealing per block and refreshing per turn separates two error mechanisms the literature conflates.
- **Online expert prediction.** At 44% residency prediction was required; learning online from live routing, with a cross-prompt prior, covers 4.7× the cold experts popularity does, with no calibration (§9.7).
- **Live structural segments.** Rotating system-prompt sections made stored template K/V silently wrong; storing only portable content and prefilling the template against the live prefix closes the error on attention-only models (§5.1).
- **The attention tree.** Sections sealed apart were read as one another's. Recomputing a third of every placed section in one run repaired it, but took eleven seconds an opening, and what was read was no longer the store's. A knot per section, sealed with its branch and computed live on one stem, reads as well for a second (§6.5, §9.12).

In each case the replacement is more efficient in the dimension the constraint bounds, and the gain carried over because the constraint had exposed an avoidable cost. It is a pattern from one system, not a law, and its counterexample is in the list: the live structural segments had to be set aside for the recurrent production model, and came back as the attention tree's stem, a live run a recurrence can carry.

---

## 12. Conclusion

The six contributions — online Markov expert prediction with wave-batched GEMM, per-block adaptive KV quantization with two-phase refresh, attentional provenance indexing, the attention tree its selections are read through, an unbounded three-tier context, and the native quantized kernels that support them — had not been integrated. Most have precedents individually. The attention tree shares ingredients with earlier work, and to our knowledge no prior system combines them: stored sections each sealed behind a header of its own in words, and only those headers computed live, together, with no training.

Together they run a 180B MoE model for eight sessions on a 16 GB laptop GPU, above every published llama.cpp run of it, on hosts with two to four times the memory. They keep Flash-Next's throughput flat from 32K to 128K. They compress the KV cache up to 7.6× inline, nearly 4× llama.cpp's q8_0 for less decode at 32K, with every session of each width row quoted here reproducing its reference. And they serve concurrent sessions at 1.4–37.9× the best published single-stream rate for the same model and card class, up to 2,869.9 t/s across 64 sessions, with a 284B model at sixteen sessions on one GPU at an aggregate 4.1× the best published single-GPU decode. The most comparable published study found llama.cpp's per-request throughput drops steeply beyond two concurrent users on an RTX 5090 [Khalil et al., arXiv:2512.23029].

The context can grow without bound; what a step reads cannot. The Asymptotic Numerical Stability theorem bounds a step's signal-to-perturbation ratio below, and its lemma the summed stored error entering a step above, independently of depth, where under full attention a needed token's weight falls as 1/N among comparable distractors and the exposure grows linearly. This changes the question the KV quantization literature asks. It is no longer how small each token's error can be made under full attention, but whether full attention can be left behind. Provenance selection leaves it behind, and §9.11.2 shows the premise holds: every planted turn selected from a history twelve times the working set, at the top compression level as at near-lossless. Selecting them did not yet mean recalling them at that depth, and that reading problem is what the attention tree was built for.

On the system's own codebase, retrieval ranks an answer file first among 7,943 on 49% of 121 questions by sign agreement alone (the folded signature, on Flash-Next). On the production model, answering 128 questions from memory with tools forbidden, the memory is worth **51.4** points of recall, 53.0% against 1.6%, in 49% of the median time of reading the source with tools: about half the answers, in under half the time, without opening a file. Re-selection during reasoning added 5.3 points on Flash-Next and continuous re-selection 6.9 over a single retrieval, each clear of zero after Holm correction; on the production model, whose opening already places most answer files, the battery does not resolve them (+4.7 and +3.1). But retrieved is not read, and the bottleneck has moved from finding to reading. The attention tree is the repair: store the bodies, compute the headers, one knot for each stored branch, sealed with it and computed live in one run. On 7 questions the memory had failed with the answer files placed (14 cases), replies name two in three of those files, where the stored sections alone gave two in five; counting only the finished answer, two in three against one in six. Attention is retrieval. This system runs it in two stages, approximate over the unbounded context and exact over what it selects. That keeps the mechanism RAG replaces, and removes the scaling constraint on exact attention. The deeper lesson is about method. Constraints accepted as design requirements forced decisions that are more efficient in the dimension they bound, measured here on three cards from 16 GB to 72 GB, with a bound that carries to any card.

---

## References

[1] Liu, Z., Yuan, J., Jin, H., et al. (2024). **KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.** ICML 2024. https://arxiv.org/abs/2402.02750

[2] Hooper, C., Kim, S., Mohammadzadeh, H., et al. (2024). **KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization.** NeurIPS 2024. https://arxiv.org/abs/2401.18079

[3] Su, Y., Zhou, Y., Qiu, Q., et al. (2025). **Accurate KV Cache Quantization with Outlier Tokens Tracing.** ACL 2025. https://aclanthology.org/2025.acl-long.631/

[4] Zandieh, A., Daliri, M., Hadian, M., Mirrokni, V. (2026). **TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate.** ICLR 2026. https://arxiv.org/abs/2504.19874

[5] kth8 et al. (2026). **TurboQuant - Extreme KV Cache Quantization.** llama.cpp discussion #20969. https://github.com/ggml-org/llama.cpp/discussions/20969

[6] Kang, H., et al. (2024). **GEAR: An Efficient KV Cache Compression Recipe for Near-Lossless Generative Inference of LLM.** arXiv:2403.05527. https://arxiv.org/abs/2403.05527

[7] Xu, F., Goyal, T., Choi, E. (2025). **RefreshKV: Updating Small KV Cache During Long-form Generation.** ACL 2025. https://aclanthology.org/2025.acl-long.1211/

[8] Geng, Y., Gao, Y., Wu, W., Liu, G., & Liu, J. (2026). **RelayCaching: Accelerating LLM Collaboration via Decoding KV Cache Reuse.** ICML 2026, PMLR 306. https://arxiv.org/abs/2603.13289

[9] Xiao, G., Tian, Y., Chen, B., Han, S., Lewis, M. (2024). **Efficient Streaming Language Models with Attention Sinks.** ICLR 2024. https://arxiv.org/abs/2309.17453

[10] Li, X., Xing, Z., Li, Y., Qu, L., Zhen, H.-L., Liu, W., Yao, Y., Pan, S. J., Yuan, M. (2025). **KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference.** ICML 2025. https://arxiv.org/abs/2502.04420

[11] Xia, H., et al. (2025). **Kitty: Accurate and Efficient 2-bit KV Cache Quantization with Dynamic Channel-wise Precision Boost.** arXiv:2511.18643. https://arxiv.org/abs/2511.18643

[12] Tao, Q., Yu, W., Zhou, J. (2025). **AsymKV: Enabling 1-Bit Quantization of KV Cache with Layer-Wise Asymmetric Quantization Configurations.** COLING 2025, pp. 2316–2328. https://arxiv.org/abs/2410.13212

[13] Liu, D., et al. (2025). **RetrievalAttention: Accelerating Long-Context LLM Inference via Vector Retrieval.** NeurIPS 2025. https://arxiv.org/abs/2409.10516

[14] Kamahori, K., Tang, T., Gu, Y., Zhu, K., & Kasikci, B. (2025). **Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models.** ICLR 2025. https://arxiv.org/abs/2402.07033

[15] Zhang, Y., Aggarwal, S., Mitra, T. (2025). **DAOP: Data-Aware Offloading and Predictive Pre-Calculation for Efficient MoE Inference.** DATE 2025. https://arxiv.org/abs/2501.10375

[16] Chen, H., et al. (2025). **KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models.** SOSP 2025. https://doi.org/10.1145/3731569.3764843

[17] NVIDIA Technical Blog. (2025). **Optimizing Inference for Long Context and Large Batch Sizes with NVFP4 KV Cache.** https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/

[18] Su, Z., Yuan, K. (2025). **KVSink: Understanding and Enhancing the Preservation of Attention Sinks in KV Cache Quantization for LLMs.** COLM 2025. https://arxiv.org/abs/2508.04257

[19] Arai, Y., Ichikawa, Y. (2025). **Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization.** NeurIPS 2025. https://arxiv.org/abs/2504.09629

[20] Kamradt, G. (2023). **LLM Test: Needle In A Haystack.** https://github.com/gkamradt/LLMTest_NeedleInAHaystack

[21] Kuratov, Y., et al. (2024). **BABILong: Testing the Limits of LLMs with Long Context Reasoning-in-a-Haystack.** NeurIPS 2024. https://arxiv.org/abs/2406.10149

[22] hardware-corner.net. (2025). **The Definitive GPU Ranking for LLMs: Token Generation & Prompt Processing Performance.** https://www.hardware-corner.net/gpu-ranking-local-llm/

[23] ToolHalla. (2026). **RTX 4090 Local LLM Fit Guide: What Fits in 24GB (2026).** https://toolhalla.ai/blog/best-local-llms-rtx-4090-2026

[24] Khalil, A., Heilles, G., Parraga, M., Heilles, S. (2025). **Viability and Performance of a Private LLM Server for SMBs: A Benchmark Analysis of Qwen3-30B on Consumer-Grade Hardware.** arXiv:2512.23029. https://arxiv.org/abs/2512.23029

[25] Jiang, Z., Xu, F. F., Gao, L., et al. (2023). **Active Retrieval Augmented Generation** (FLARE). EMNLP 2023. https://arxiv.org/abs/2305.06983

[26] Asai, A., et al. (2024). **Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.** ICLR 2024. https://arxiv.org/abs/2310.11511

*Published throughput figures compared against in §9.6. Each is recorded with its card, quantization, context length and engine in [R15 §6].*

[27] llama.cpp Discussion #15013. **Performance of llama.cpp on Nvidia CUDA** (Llama-2-7B Q4_0). https://github.com/ggml-org/llama.cpp/discussions/15013

[28] Hardware Corner. (2026). **RTX 3090 LLM benchmarks.** https://www.hardware-corner.net/gpu-llm-benchmarks/rtx-3090/

[29] Hardware Corner. (2026). **RTX 4080 LLM benchmarks.** https://www.hardware-corner.net/gpu-llm-benchmarks/rtx-4080/

[30] jonidimo. (2026). **Qwen3.8-27B on one RTX 3090.** https://jonidimo.github.io/qwen38-3090-benchmark/benchmark.html

[31] ryan4yin. (2026). **Strata v0.1.42 now: 5.2K t/s prefill @16K, 164 t/s decode on RTX 4090 (Qwen3.8-Flash-Next IQ3_S).** Gist `Qwen3.8-Flash-Next.md`, its llama.cpp configuration table. https://gist.github.com/ryan4yin/48617bbddacc7067f10799770b7cc33f

[32] unsloth/Qwen3.8-Flash-Next-GGUF discussion #3. (2026). **Share your model speed here.** https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/discussions/3

[33] InsiderLLM. (2026). **Best Way to Run Qwen 3.6 35B MoE Locally.** https://insiderllm.com/guides/best-way-run-qwen-3-6-35b-moe-locally/

[34] llama.cpp Discussion #19890. (2026). **RTX 5090 (CUDA) vs Radeon AI PRO R9700 (Vulkan) — Qwen3.5-35B-A3B.** https://github.com/ggml-org/llama.cpp/discussions/19890

[35] SOTAAZ. (2026). **llama.cpp KV Cache Quantization, Measured on One A100.** https://sotaaz.com/post/llamacpp-kv-cache-quantization-bench-en

[36] vLLM Blog. (2026). **The State of FP8 KV-Cache and Attention Quantization in vLLM.** https://vllm.ai/blog/2026-04-22-fp8-kvcache

[37] vLLM Blog. (2026). **A First Comprehensive Study of TurboQuant: Accuracy and Performance.** https://vllm.ai/blog/2026-05-11-turboquant

[38] ByteShape. (2026). **If It Fits, It Sits: Qwen 3.6 35B.** https://byteshape.com/blogs/Qwen3.6-35B-A3B/

[39] Hardware Corner. (2026). **RTX 5090 LLM benchmarks.** https://www.hardware-corner.net/gpu-llm-benchmarks/rtx-5090/

[40] Millstone AI. (2026). **Qwen3.5-35B-A3B FP8 on 1× RTX Pro 6000.** https://www.millstoneai.com/inference-benchmark/qwen3-5-35b-a3b-fp8-1x-rtx-pro-6000-blackwell

[41] Millstone AI. (2026). **Qwen3.6-35B-A3B FP8 on 1× RTX Pro 6000.** https://www.millstoneai.com/inference-benchmark/qwen3-6-35b-a3b-fp8-1x-rtx-pro-6000-blackwell

[42] holy_fox. (2026). **Running Qwen3.8-Flash-Next on an RTX 5090 with 128GB RAM using llama.cpp.** https://zenn.dev/holy_fox/articles/04887ff8177b87?locale=en

[43] llama.cpp PR #24162. (2026). **DeepSeek V4.** https://github.com/ggml-org/llama.cpp/pull/24162

[44] RockmSockmJesus. (2026). **DeepSeek-V4-Flash (284B MoE) at ~28 tok/s on 1x RTX 5090.** https://gist.github.com/RockmSockmJesus/30a195ccd9b62e981ec2676a99a57b7e

*Further works.*

[45] Staniszewski, K., Łańcucki, A. (2026). **KV Cache Transform Coding for Compact Storage in LLM Inference.** ICLR 2026. https://arxiv.org/abs/2511.01815

[46] Zhong, S., Sun, Y., Liang, L., et al. (2025). **HybriMoE: Hybrid CPU-GPU Scheduling and Cache Management for Efficient MoE Inference.** DAC 2025. https://arxiv.org/abs/2504.05897

[47] OpenRouter. (2026). **Cache is Crucial.** *Inferred*, no. 3. https://openrouter.ai/data/newsletter/cache-is-crucial

[48] Bai, L., Huang, Z., Zeng, H., et al. (2026). **How Do AI Agents Spend Your Money? Analyzing and Predicting Token Consumption in Agentic Coding Tasks.** arXiv:2604.22750. https://arxiv.org/abs/2604.22750

[49] Niko1221 and contributors. (2026). **Strata.** Community RTX 5090 run, Strata 0.1.29 (d6708a4), IQ2_XS, MTP, median of 3, https://github.com/Niko1221/Strata/tree/main/docs/bench-results/2026-09-30-community-rtx-5090; batching, RTX 5070 12 GB, https://github.com/Niko1221/Strata/blob/main/docs/BATCHING.md

[50] Yao, J., Li, H., Liu, Y., et al. (2025). **CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion.** EuroSys 2025. https://arxiv.org/abs/2405.16444

[51] Hu, J., Huang, W., Wang, W., et al. (2025). **EPIC: Efficient Position-Independent Caching for Serving Large Language Models.** ICML 2025. https://arxiv.org/abs/2410.15332

[52] Ma, D., Wang, Y., Tian, L. (2025). **Block-Attention for Efficient Prefilling.** ICLR 2025. https://arxiv.org/abs/2409.15355

[53] Yang, X., Chen, T., Chen, B. (2025). **APE: Faster and Longer Context-Augmented Generation via Adaptive Parallel Encoding.** ICLR 2025. https://arxiv.org/abs/2502.05431

[54] Feng, J., Steinhardt, J. (2024). **How do Language Models Bind Entities in Context?** ICLR 2024. https://arxiv.org/abs/2310.17191

[55] Dai, Q., Heinzerling, B., Inui, K. (2024). **Representational Analysis of Binding in Language Models.** EMNLP 2024. https://aclanthology.org/2024.emnlp-main.967/

[56] Yang, J., Hou, B., Wei, W., Bao, Y., Chang, S. (2025). **KVLink: Accelerating Large Language Models via Efficient KV Cache Reuse.** NeurIPS 2025. https://arxiv.org/abs/2502.16002

[57] Chen, C., Zhang, G. L., Yin, X., Zhuo, C., Li, B., Schlichtmann, U. (2026). **KV Packet: Recomputation-Free Context-Independent KV Caching for LLMs.** NeurIPS 2026. https://arxiv.org/abs/2604.13226

[58] Zhong, Y., Pang, J., Ching, C.-W., Kim, C., Zhang, R., Qian, C., Hu, L. (2026). **Construct Before You Repair: Surrogate Contexts for Non-Prefix KV Cache Reuse.** arXiv:2612.32638. https://arxiv.org/abs/2612.32638

[59] Yang, B., Leng, Q., Zeng, J., Wu, Z. (2025). **CacheClip: Accelerating RAG with Effective KV Cache Reuse.** arXiv:2510.10129. https://arxiv.org/abs/2510.10129

[60] Liu, Y., Wu, J., Liu, Y., Hu, J., Li, M., Chen, X., Chen, W. (2026). **HYPIC: Position-Independent Caching for Hybrid-Attention LLM Serving.** arXiv:2607.01299. https://arxiv.org/abs/2607.01299

[61] Liu, Y., Qi, R., Wang, L., Wu, X., Chen, J., Jin, Y., Shao, J., Li, X. (2026). **LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs.** arXiv:2608.11231. https://arxiv.org/abs/2608.11231

[62] Peng, Y., Tang, Z., Jia, W. (2026). **Where Should a KV-Cache Repair Budget Go? Distractor Structure and Contextual Compatibility in Non-Prefix Reuse.** arXiv:2611.06397. https://arxiv.org/abs/2611.06397

[63] Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., Chen, B. (2023). **H₂O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.** arXiv:2306.14048. https://arxiv.org/abs/2306.14048

[64] Oren, M., Hassid, M., Yarden, N., Adi, Y., Schwartz, R. (2024). **Transformers are Multi-State RNNs** (TOVA). arXiv:2401.06104. https://arxiv.org/abs/2401.06104

[65] Łańcucki, A., Staniszewski, K., Nawrot, P., Ponti, E. M. (2025). **Inference-Time Hyper-Scaling with KV Cache Compression** (DMS). NeurIPS 2025. https://arxiv.org/abs/2506.05345

[66] Chang, C.-C., Lin, W.-C., Lin, C.-Y., Chiang, H.-Y., Akhauri, Y., Dai, X., Jiang, H., Li, Y., Ceze, L., Wu, K.-C., Abdelfattah, M. S. (2026). **xKV: Cross-Layer KV-Cache Compression via Aligned Singular Vector Extraction.** ICML 2026. https://arxiv.org/abs/2503.18893

[67] Zhang, R., Wang, K., Liu, L., Wang, S., Cheng, H., Zhang, C., Shen, Y. (2024). **LoRC: Low-Rank Compression for LLMs KV Cache with a Progressive Compression Strategy.** arXiv:2410.03111. https://arxiv.org/abs/2410.03111

[68] Frantar, E., Ashkboos, S., Hoefler, T., Alistarh, D. (2023). **GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.** ICLR 2023. https://arxiv.org/abs/2210.17323

[69] Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., Han, S. (2024). **AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.** MLSys 2024. https://arxiv.org/abs/2306.00978

[70] Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., Liang, P. (2024). **Lost in the Middle: How Language Models Use Long Contexts.** Transactions of the Association for Computational Linguistics, 12. https://arxiv.org/abs/2307.03172

[17] and [19]–[23] are background reading and are not cited in the text.

---

## Appendix A: Public Release and Community Collaboration

**Source code:** https://github.com/john-sharratt/candle (public)

**Live system:** https://code.tokera.com — the deployed coding assistant over this repository, on the cluster that produced §9.11.1 and §9.13. It requires sign-in; access is by allowlist, with a queue for guests. The project site, https://www.tokera.com, carries this paper and its earlier versions.

**What is released.** The engine, and the raw measurement rows behind every figure — `docs/performance.md` and `docs/results/`, each naming its build, machine and test — with the tests that produce them; the §9.12 battery's questions, ground truth, harness, analysis and per-answer scores (`zend/examples/dependency_battery/`, `docs/results/battery_128_2026-12-26/`, the earlier run's in `docs/results/battery_128/`, and the pilot's `docs/results/dependency_battery_2026-11-*.md`); and the tests behind §9.6.8 and §9.11.2. Not released: the live substrate, a KV archive valid only for its model and holding conversations that are not this paper's to publish, and a view of which signatures matched at each reprojection. A turn's `projection`, `seed` and reprojection are dials of the request, so every arm of §9.12 is a setting a caller can choose.

**Records.** The text cites the repository's own records as [R1] to [R46]; each is a file or folder of the repository above.

- [R1] `docs/expert_cache_design.md`
- [R2] `docs/moe_live_dispatch_design.md`
- [R3] `docs/deltanet_state_persistence.md`
- [R4] `candle-conversation/src/normalization/`
- [R5] `docs/hit_driven_projection.md`
- [R6] `docs/placed_section_layout.md`
- [R7] `docs/section_scaffold.md`
- [R8] `docs/results/battery_128/reproject_scans.md`
- [R9] `docs/results/provenance_attention_2026-12-02.md`
- [R10] `docs/results/provenance_hit_maps_2026-12-01.md`
- [R11] `docs/provenance_signature_v2.md`
- [R12] `docs/provenance_selection_v2.md`
- [R13] `docs/warm_lift.md`
- [R14] `docs/driver_model.md`
- [R15] `docs/performance.md`
- [R16] `docs/results/sweep_rtx_pro_5000_72gb_2026-11-10.md`
- [R17] `docs/results/gate_qwen4_35b_a3b_2026-12-25.md`
- [R18] `docs/results/theorem_depth_tests_2026-11-10.md`
- [R19] `docs/results/battery_128/census_start_5470.json`
- [R20] `docs/results/battery_128/fig_9_6_telemetry.csv`
- [R21] `docs/results/battery_128/table_9_6_load_bands.csv`
- [R22] `docs/results/moe_live_dispatch_rtx_3090_24gb_2026-10-04.md`
- [R23] `docs/archived/markov_expert_prediction_eval.md`
- [R24] `docs/unbounded_agents_v1.md`
- [R25] `docs/tool_selection_provenance_results.md`
- [R26] `candle-conversation/tests/kv_fragmentation.rs`
- [R27] `docs/results/provenance_gates_2026-10-26.md`
- [R28] `docs/results/provenance_gates_2026-10-25.md`
- [R29] `candle-conversation/tests/provenance_depth.rs`
- [R30] `docs/results/battery_128/`
- [R31] `zend/examples/dependency_battery/battery.yaml`
- [R32] `zend/examples/dependency_battery/battery.rs`
- [R33] `zend/examples/dependency_battery/direct.rs`
- [R34] `docs/results/battery_128_2026-12-26/`
- [R35] `zend/examples/dependency_battery/view.rs`
- [R36] `docs/results/placement_probe_2026-11-26/`
- [R37] `docs/kv_placed_unmask.md`
- [R38] `docs/kv_placed_unmask_theory.md`
- [R39] `docs/results/provenance_scoring_lab_2026-11-16.md`
- [R40] `docs/results/battery_128/needle.md`
- [R41] `docs/results/dependency_battery_2026-11-20_b.md`
- [R42] `docs/results/dependency_battery_2026-11-23_l_m.md`
- [R43] `zend/examples/dependency_battery/`
- [R44] `candle-conversation/examples/provenance_gates`
- [R45] `docs/results/paper_revision_session_2026-11-09.md`
- [R46] `candle-kernels/src/delta-net/delta_net_decode_kernel.cuh`

**Versions.** v1 (13 May 2026, [10.5281/zenodo.20156060](https://zenodo.org/records/20156060)) is archived with an erratum at `docs/unbounded_agents_v1.md`; its "509 t/s" and "2,446 t/s" headlines were prefill rates and are withdrawn. v2 (25 November 2026, [10.5281/zenodo.24529143](https://zenodo.org/records/24529143)), archived at `docs/unbounded_agents_v2.md`, added a measured evaluation across three machines and twelve models from 0.5B to 284B parameters (§9.6), every number produced by a test in this repository and recorded in `docs/performance.md`, and ran the retrieval evaluation on the production system (§9.11–§9.12). v3 (26 December 2026, [10.5281/zenodo.25646655](https://zenodo.org/records/25646655)) moves the daemons to Qwen4-35B-A3B, the fleet's thirteenth model (§9.3); places what provenance retrieves as sections of a knowledge base at the end of the system prompt, each sealed behind its header, in place of v2's reading turns (§6.5); signs each token with three layers unfolded and selects the knowledge base in three phases (§6.7); makes each section's first two KV layers its own (§9.12); reads the sections through the attention tree — stored branches hung from a live stem of their headers (§6.5, §9.12) — and reruns the battery on it. §4.1–§4.3 describe the v1 design on Qwen3-30B-A3B; provenance as production runs it is §6.

**Licence.** This paper is published under CC BY 4.0; the code and the released measurement data are under MIT or Apache-2.0, at the user's choice.

**Invitation.** Critical review of this paper is welcome. The erratum stays part of the record; every figure here names its build, machine and test. Validation, stress tests and optimisations are welcome through the GitHub repository.

---

## Appendix B: Background and Related Work

### B.1 MoE Expert Offloading

Fiddler [Kamahori et al., ICLR 2025] places experts on CPU or GPU by how often they activated in an offline profile. HybriMoE [Zhong et al., DAC 2025] schedules each layer's experts across CPU and GPU at run time, caching by score and prefetching from the next layers' gating. DAOP [Zhang et al., DATE 2025] places experts per input sequence, and computes ahead on the CPU the experts it predicts for the next layer. Our Markov predictor learns online from live routing (§4.2), and the wave-batched kernel merges expert work across concurrent requests (§4.4, §9.7).

### B.2 KV Cache Quantization

**KIVI** [Liu et al., ICML 2024] showed that K has outliers by channel while V is structured by token, and so quantizes K per channel and V per token, down to 2 bits. **KVQuant** [Hooper et al., NeurIPS 2024] added per-vector outlier handling and first-token special-casing, under 0.1 perplexity degradation at 3 bits. **TurboQuant** [Zandieh et al., ICLR 2026] rotates and Lloyd-Max quantizes, quality-neutral at 3.5 bits a channel and marginally degraded at 2.5; community implementations of it in llama.cpp reach 3.8–5.1× and are matched or beaten by q4_0 on perplexity [5]. **Kitty** [Xia et al., 2025] boosts 12.5–25% of K channels to 4 bits by a magnitude ranking computed at run time and names adaptive selection as future work. Other approaches pay in other ways. Token eviction (H2O [63], TOVA [64], StreamingLLM [9]) is lossy by design; DMS [65] needs fine-tuning; SVD approaches (xKV [66], LoRC [67]) are per-prompt; and KVTC [Staniszewski & Łańcucki, ICLR 2026] compresses ~20× offline, for storage rather than live inference. OTT [Su et al., ACL 2025] finds that a few tokens with keys of unusually low magnitude break the channel-wise pattern, and keeps them at full precision; our `_KS` formats likewise give a block's first 4 elements a scale of their own, apart from the other 28.

Every one of these optimises the compression *primitive*. None treats format assignment as a per-block decision with a quality guarantee, and none states a result on error scaling with depth. Here each (layer, head) block chooses its own K and V formats, one for each of its four sub-bands. K is judged by its largest errors, against a threshold scaled by how much the block's queries depend on it; V is judged by normalised mean-squared error. The choice runs along an 11-point Pareto curve (C0–C10), on dense, MoE and DeltaNet-hybrid models up to 180B, and needs no per-model calibration data beyond one threshold scale for K and one for V (§9.9).

### B.3 Autoregressive Error Accumulation

GEAR [Kang et al., 2024] showed that quantization error compounds across the steps of autoregressive decode. RefreshKV [Xu et al., ACL 2025] periodically attends over the full context and re-selects its small cache from that step, as a standalone technique. Our refresh happens at the end of each turn and feeds the per-block format selection directly. RelayCaching [Geng et al., ICML 2026] confirms that prefill and decode K/V agree closely, so prefill is the right ground truth.

### B.4 Attention Sinks

StreamingLLM [Xiao et al., ICLR 2024] showed that the first tokens of a sequence carry disproportionate attention, and KVSink [Su & Yuan, COLM 2025] extended this to sinks in mid-sequence. Here a turn's boundary tokens are sealed with the turn's own K/V when it is re-prefilled (§5.1), and a sink the selector detects in a block tightens that block's V threshold (§11.3). KVTuner [Li et al., ICML 2025] finds that sensitivity to KV precision varies by layer and is a property of the model, keys more sensitive than values, with the earliest layers flagged on Qwen2.5.

### B.5 KV-Based Retrieval

RetrievalAttention [Liu et al., NeurIPS 2025] measured the gap between queries and keys: Q vectors sit more than 10× farther from K than K does from K, which degrades nearest-neighbour search across the two. Provenance indexing avoids the gap by storing Q signatures, so queries are matched with queries.

### B.6 Reusing K/V Computed Apart

Position-independent caching encodes each retrieved chunk once and joins the caches end to end. What it loses is what the chunks would have computed of one another. One family of repairs recomputes part of it: CacheBlend [50] the tokens whose K/V deviates most, EPIC [51] the first tokens of each chunk after the first, at most 32. Another trains the model or the text around the chunks. Block-Attention [52] and APE [53] train or rescale the model to read blocks encoded apart; KVLink [56] fine-tunes the model to read trained link tokens between documents; and KV Packet [57] wraps each document in trained soft-token headers and trailers, the same for every document, so nothing is recomputed. A third changes how the chunk is encoded. SurroKV [58] encodes every chunk behind one fixed surrogate text that is then discarded, and recomputes a tenth of the tokens online by the query's attention. CacheClip [59] encodes each chunk behind the system prompt as a shared prefix, kept once at read, and picks the tokens to recompute with a fine-tuned auxiliary model. HYPIC [60] and LinearKV [61] carry the reuse to models with recurrent layers, as the model here has. Peng et al. [62] find that reuse loses more when the other chunks are of the target's kind, the model naming a similar passage's entity: the failure §9.12 isolates on look-alike source files.

The attention tree (§6.5) shares an ingredient with several of these and is none of them. Its header is written for its own section, in words, with no training. It is sealed with the section and recomputed live among the other sections' headers, and §9.12 measures that it works only when it is both. To our knowledge no prior system combines these.
