# The reading adapter: a low-rank correction of what attention reads from placed sections

> **Superseded as the direction of the work (2026-12-20).** Measured in attention space and
> decoded, the error is each row's own and high-dimensional, in the dims of K that never rotate,
> and no correction computed from the stored tensor reaches it; see
> `docs/kv_placed_unmask.md`, which records where the error is and the unmasking in the
> attention it leads to.
>
> **The class core is removed from the code (2026-12-21).** Its kernel paths (the run
> snapshots, the per-class sums and the correction after the attention), its weights
> buffer, the plan's class-sum scratch, its fit and lab, its substrate object, zend's
> calibration phase and `decode_ab compare-adapter` are gone.
>
> **Everything else of it is removed too (2026-12-22)**, with the class bias of
> `docs/kv_placed_unmask.md` §9: the classes (§3.4), each slot's class table, the pairs
> (§5.1), the fits, the `motherd/examples/reading_adapter` harness and the kernels' adapter
> scaffolding. They stand at commit `b9c3fa55e`. The sections below record how the adapter
> was built and what it measured; the files and functions they name no longer exist. What
> production reads placed sections with is each section's own first two KV layers, made at its
> seal (`docs/kv_placed_unmask.md` §13).

**Status:** built, revised 2026-12-20 (§9, steps 1–6): the binary
`motherd/examples/reading_adapter` draws projections from either tenant's substrate,
read-only, fits the adapter in closed form, tests it on held-out draws and breaks the
held-out share down by where a placed token sits (§5.2); its captures feed a lab that
compares forms of the adapter on the same draws, and the class core — one matrix whose
argument is the chunk's class — is the form it chose (§5.3). zend's calibration fits the
class core behind the question calibration and keeps it in the substrate per trunk, and
every member installs it; the attention kernels apply it (§3.3, §8.1). What remains is
the measure of §6 on a fitted adapter (step 7). The adapter is a LoRA on o_proj
restricted to what attention read from placed sections; by linearity it is applied once
per row and KV head, to the placed part of the attention sum, in the attention kernel's
epilogue (§3.3). Stored K/V, the seal and ingest paths and the K/V convert kernels are
untouched; placed sections are read as they are stored, with no requantization. It
answers the reading gap of `docs/placed_section_layout.md` §6 from the model's side, and
leaves ingest and placement as they are.

## 1. The problem

A knowledge-base section is sealed once: prefilled behind the prompt up to its collection,
its tree lead (the repository and folder listings) and its file's earlier sections, its
K/V stored at every attention layer. A turn places it in the files range and reads that
stored K/V. The model reads it far less reliably than the same text prefilled fresh.

**The size.** Of the expected items in an answer file's placed text at the answer's first
token, the memory arms name:

| Run | Sealed K/V (C1) | The same kind of text (R1 / P1) |
|---|---:|---:|
| v2, 2026-11-24 | 69.9% | 97.6% / 96.0% |
| 2026-12-11 | 79.8% | 97.7% / 98.3% |
| 2026-12-12 | 70.2% | 96.8% / 96.3% |
| 2026-12-13 | 72.5% | 97.4% / 95.7% |
| 2026-12-14 | 69.8% | — / 98.1% |
| 2026-12-14 light | 67.5% | — |

(`docs/results/battery_128*/summary.md`, "an expected item in view as the answer began".)
Every layout change since v2 left it where it was. Recall with an answer file placed sits
at about 48%.

**How it fails: judgment, not retrieval.** The section is attended (on 2026-11-02 by 1,136
of 1,209 layer queries), it can be quoted verbatim when the opening is forced, and the
model decides it is not there. When a placed answer file is missed, 85.7% of answers say
they lack it, by file or identifier, then stop
(`docs/results/battery_128_2026-12-14_light/NOTE.md`).

**The cause is the K/V alone.** The sealed-fresh `reseal` arm held production's recurrence,
which never runs over placed sections, and changed only the members' K/V
(`docs/results/calibration_review_2026-12-04/README.md` §5): resealed behind the prompt's
own prefix the file is read; stored, or resealed behind its tree lead as ingest seals
today, it is not. Position, RoPE, QSA selection, splicing, compression and the recurrence
are each ruled out (`docs/placed_section_layout.md` §6). A section's K/V encodes the
context it was sealed behind, and the reader does not take it as something it holds when
it reads it behind another.

## 2. What others found

Reusing separately computed K/V is an active line of work, almost all of it on plain
transformers answering short RAG questions. None tests a DeltaNet hybrid reading K/V
sealed behind a real prefix, and none measures a model judging its context absent.

| Work | What it changes | What it found |
|---|---|---|
| Block-Attention (arXiv 2409.15355) | the whole model, fine-tuned under a block mask | untrained reuse 66.1% → 49.9% RAG average; trained, within ~1 point of full attention; BBH −3.2 |
| KVLink (2502.16002) | the model, plus trainable link tokens per document | 93–97% of a full-prefill model trained the same; GSM8K 85 → 75, mostly from the fine-tune |
| TurboRAG (2410.07590) | Qwen2-7B fine-tuned for independent attention | RGB 96.8 against 98.2; general benchmarks held |
| "Why Not Both?" (2609.09768) | fine-tune plus 15% recompute | best of either alone; 56.7 against 80.2 at 124K, so the gap grows with length |
| KV Packet (2604.13226) | 8 + 8 learned soft tokens around each document; model frozen; distilled against full prefill on 256–512 samples | HotpotQA 0.215 → 0.423 against full prefill's 0.460; the damage is an attention spike at each block's start, and restoring cross-document attention adds only 0.02 |
| KVShareArena (2609.10266) | a benchmark of the above | KV Packet's adapter loses quality in 12 of 18 tests when the model that wrote the cache changes; retraining costs ~20 GPU-hours; 4-bit K/V costs every method |
| Cache-to-Cache (2510.03215), LCF-X (2605.22863) | a learned residual on K and V per layer, gated per layer and head; models frozen | works for passing a cache between models; LCF cuts the fuser to ~0.7M parameters a layer |
| Fast to Start, Slow to Finish (2611.41720) | training-free, on reasoning models | damaged K/V makes "Wait" 1.7–6.4× as likely and fills the extra thinking with checking; most of the displacement is shared across prompts; sealing behind a fixed 2.2K natural text removes 75–83% of it on RULER, four newlines nothing; the error sits in each chunk's first 8 rows; an average shift (½ on K, all of it on V) cuts the rest by ~41% |
| LinearKV (2608.11231) | training-free, hybrid models | on Gated DeltaNet hybrids the recurrent state is not where the error is; starting from the last chunk's state recovers up to 92% |
| Cache2LoRA (2610.24107), LoRA memory (2606.05698) | LoRAs generated or trained per document, base frozen | parameter-side memory complements retained K/V; MLP LoRAs beat attention LoRAs for storing a document |

What carries over:

1. **Training closes most of the gap; nothing training-free does.**
2. **A reasoning model shows damaged K/V as doubt.** "Wait", checking what it read, and
   stopping — our light battery's pattern.
3. **Most of the displacement is shared, and the rest depends on where the chunk is
   read.** A correction that sees only the stored tensor can learn the first part, not the
   second.
4. **Changing the weights that compute stored K/V means resealing the corpus.** Methods
   that keep the base frozen avoid that and keep general ability; full fine-tunes lose
   points.
5. **A learned fix is tied to what it was trained against**: the model, the sealing recipe
   and the K/V quantization.

## 3. The design

### 3.1 Where: o_proj of the attention layers, on the reader

The shifted K/V enters the reader only at the attention layers. zend and npcd run
Qwen4-35B-A3B (`zend::model::MODEL`, `npcd::model::MODEL`: 40 blocks at hidden 2048): one
attention layer in four, as its config's `layer_kinds` names them, ten in all, plus the
draft head's. An adapter is fitted to a trunk — the weights less those that feed the
logits alone (`ModelKey::trunk`) — and serves only that trunk (§7, risk 1). The
DeltaNet layers between them read nothing from storage; they carry what attention wrote
into the residual stream. Nothing here names a layer by number: the adapter's layers are
whichever attention layers the fit selects, read from the loaded config.

**The adapter corrects what the attention layers read from placed sections, where it
enters the residual stream: o_proj.** o_proj is where the attended V enters the residual
stream, the first point at which the sealed K/V has been read through the model's own
weights. Our failure is the reader's judgment of what it read, and that judgment is formed
downstream of this point. §3.3 shows that a LoRA there, restricted to the placed part of
the attention output, is the same thing as a low-rank transform of each placed chunk's V,
and that it can be applied to the placed part of each row's attention sum, once per row,
inside the attention kernel.

**What it can and cannot learn.** The transform sees the stored V and nothing else; the
reading context reaches it only through the attention weights that sum it. It can learn
the displacement shared across the places a section is read (§2, item 3: most of it), and
none of what depends on where it is read. The held-out share of §5 measures which of the
two the displacement is. An o_proj LoRA that also saw the live part of the output would
see the reading context, at the price of correcting every row, placed or not (§3.3).

Rejected placements:

- **The first attention layer only.** A placed section is never forwarded: its K/V is read
  from storage separately at every attention layer. A correction at layer 3 reaches none
  of the member's stored K/V at layers 7–39, and layer 3 is likely the least displaced: an
  early key depends mostly on its own token and its neighbours, and far context comes to
  dominate the residual stream with depth
  (`docs/results/theorem_depth_tests_2026-11-10.md`).
- **Every layer.** A DeltaNet layer has no stored K/V to read; an adapter there corrects
  downstream of the error with nothing to anchor it.
- **The recurrence.** It is not the cause (§1).

### 3.2 What: a low-rank delta, not retrained weights

Per KV head of each adapted attention layer, `M = B·A`, with A (`r × d`) and B (`d × r`)
a rank-*r* pair and `d` the head's width (256): what a placed token's V contributes is
read as `v + B·(A·v)`. It is the LoRA of §3.3, written per KV head.

- **The seal path runs base.** A sealed section's tokens pass through every attention
  layer, and their output feeds the K/V of every layer after it. Retrained weights would
  change everything sealed from then on and orphan everything sealed before. With the
  delta applied only to what a reader's slot reads from placed chunks, stored K/V stays
  exactly what the base model writes, and the corpus stands as it is.
- **The rank bounds the change.** The frozen-base methods of §2 kept general ability; the
  full fine-tunes did not.
- **The quantized weights are untouched.** o_proj and the V projection are read as the
  pack holds them; nothing is trained through a quantizer.
- **The rank is a measurement.** If a low rank matches the fresh read, the correction is
  the small, mostly shared shift §2 describes. If it needs a high rank, the problem is
  larger than a correction, and that is learned before anything is deployed.

### 3.3 Which K/V: the placed chunks, in the attention kernel

**The delta reads only what attention took from placed sections.** A row's attention
output per query head is a sum over the K/V it attends, `x = g ⊙ Σⱼ aⱼ·vⱼ` (`g` the sigmoid
output gate, applied after the sum). Split by where each chunk came from:

`x = x_placed + x_live`, `x_placed = g ⊙ Σ_{j ∈ placed} aⱼ·vⱼ`

with the same softmax weights `aⱼ` in both halves. An o_proj LoRA on the placed part,
`y = W·x + B'·(A'·x_placed)`, is linear in `x_placed`, and so in each `vⱼ`. Restricted to act
on each head's attended sum before its gate, one block per KV head, it is

`M·Σⱼ aⱼ·vⱼ = Σⱼ aⱼ·(M·vⱼ)`, `M = B·A`,

so the same delta reads every placed chunk as `vⱼ' = vⱼ + B·(A·vⱼ)` and nothing else, with
the weights attention computes anyway — and, because it is linear, it is applied once to
the placed part of the sum rather than to each `vⱼ`. The restriction is what the form
costs, and it is stated in three constraints:

- **Before the gate.** The transform acts on `v`, so the gate multiplies the corrected sum,
  as it multiplies the base one.
- **Per KV head.** Under GQA a KV head is read by its whole query group. A transform of its
  V is one delta shared by the group: block-diagonal on o_proj's input, one block per KV
  head, the same for every query head of a group.
- **V only.** A delta on o_proj's input changes what is read, not where attention looks. K
  displacement is not covered; §4's patching run measures whether it matters.

A chunk is **placed** when its K/V was spliced in from a sealed section: a knowledge-base
member, a tool or system section the projection places. Everything else is live: the
prompt's glue, the conversation's own turns, the reader's own rows.

**The first section is not corrected.** It opens the prompt and was sealed behind exactly
what it is read behind, so its stored K/V is the K/V a fresh prefill writes: the test fit
of 2026-12-19 found its displacement nil, and any map applied to it only adds error. The
correction starts at the second placed section, the first that can be read behind
anything other than what it was sealed behind; the first carries class 0. So:

- a row that attends no placed chunk reads exactly what the base model reads;
- a prompt with nothing placed is the base model, bit for bit;
- the adapter can stay installed for every conversation, because what it corrects is
  selected by the K/V it reads, not by which rows are asked for.

**Applied in the attention kernel, once per row.** The correction a row needs is linear in
the sums of what it attends, class by class (§3.4): `Σ_c M_c·x_c` with
`x_c = Σ_{j ∈ c} aⱼ·vⱼ`, a full-width sum per class under the softmax weights attention
computes anyway. The kernels do not keep those sums beside their own: their one running
sum `acc = Σ aⱼ·vⱼ` is walked in position order, and a class is a run of positions, so
the sum a run added is the difference of `acc` across it. Where the class of the next
columns differs from the run's, the kernel **snapshots** `acc` (and the running max it is
scaled to) to a scratch the launch owns; closing a run of class `c ≠ 0`, it adds
`acc − snapshot · 2^{m_snap − m}` to that class's sum in the scratch, rescaled to the
current max as the running sum is. A tile whose columns span two runs — a section's first
chunk holds two offset bands, a window can hold the end of one section and the start of
the next — is multiplied in one masked PV per run instead of one PV. The combine (decode)
and the correction pass (prefill) merge each class's sums across splits under the same
log-sum-exp weights as the output, and add `Σ_c M_c·x_c / L` before the gate.

So the hot loop keeps exactly its registers — both attention kernels sit at the 128-register
cap at head_dim 256 and already spill, and a second full-width accumulator would cost every
token — and does extra work only where a class changes: a few times a section, against
the tens of tiles a section is read in. Placed sections are read exactly as they are
stored: no dequantize, no requantize, no copy, so the adapter adds no quantization error of
its own and nothing to the cost of placing a section. The K/V convert kernels, the seal and
ingest paths and the stored chunks are not touched.

**Placed is a property of the slot, not of the stored chunk.** The same stored chunk is
read corrected in a reader's slot and base in a seal slot, so the mark cannot live in the
chunk's own record. It lives in a per-slot class table — one byte per chunk entry of the
slot's table, beside it, passed with the launch as the QSA selection is (invariant 2b: read
in place) — set by the projection that places it: 0 for live and for the first placed
section, else the section's ordinal band and membership and whether the chunk is the
section's first. A token's class follows from that byte and its row in the chunk. A slot
with no table, or one of zeros, reads the base model's attention output bit for bit.

**Seal slots run base.** Ingest seals a member behind its lead and the file's earlier
sections, which are placed chunks, so an adapter applied there would make stored K/V
depend on it. A seal slot (a member seal, a reseal, the creation walk's system sections)
marks no chunk placed. The stored corpus stays what the base model writes, and refitting
never orphans it.

**What it costs.** Registers: none in the loop. Memory traffic: a snapshot and a class
sum's read-modify-write (`d` floats per live row) at each class change. Compute: one extra
masked PV per run on a tile two runs share, and the correction — `d²` multiply-adds for
the shared part and `2·r·d` per class present — once per row after the attention. Every
attention path that reads placed chunks carries it: paged decode, the multi-slot prefill
and the chunked prefill (whose carry holds the open run and the classes summed, in a
buffer of its own). The class state is double-buffered by tile in shared memory, one
thread writing the state the next tile reads behind that tile's barriers, and a thread
keeps its own copy of each row's maxes, so a switch waits on no other thread. The
correction runs in two launches after the attention (`reading_adapter_correct.cuh`):
for decode, a block per (row, class) merging the splits and projecting through `A`, then
a block per (row, 32 output dims); for prefill, whose launch has thousands of rows, the
same two steps over tiles of 16 rows of one KV head (`reading_adapter_rows.cuh`), each
weight read once a tile rather than once a row.

Measured on the micro harness (`decode_ab profile`, Qwen4's shape, BF16 arena, RTX 3090
WhiteWorld, 2026-12-19), a 40-section knowledge base, µs, the base kernels against the
adapter's with every table zero (its kernels, nothing to correct) and with the sections
corrected:

| | base | adapter, nothing corrected | adapter, corrected |
|---|---:|---:|---:|
| decode b1 | 624 | 655 | 721 |
| decode b8 | 4477 | 4556 | 4837 |
| prefill 256 tokens b1 | 23,895 | 13,397 | 18,411 |
| prefill 256 tokens b8 | 202,416 | 114,882 | 147,066 |

The adapter's prefill instantiation is faster than the base one at the same work: the
same registers (128) and near the same stack (392 B base, 408 B adapter on sm_86), but
the base kernel's spills sit in its hot loop — one launch at b1 reads 10.4 GB and writes
4.8 GB of local memory against 7.9 GB and 1.4 GB for the adapter's, 19.5 ms against
11.5 ms (Nsight Compute). The fair measure of the adapter is the difference between its
two columns. The switches cost about a third of a prefill at ~117 class changes a row
over the knowledge base; an L2 prefetch of a tile's switch lines under its QK made both
batch sizes ~9% slower and is not used. The correction checks against FP32 on every
segmented scenario and format (`decode_ab compare-adapter`, with `--prefill-tokens` for
prefill): cosine 0.99996–0.99999, relative error 3.7e-3 to 9.3e-3.

The adapter's weights — per KV head and layer `W_x` (`d × d`), `A` (`r × d`) and a core
`W_c` (`d × r`) per class, BF16 — live in one buffer per engine instance, allocated with
the model inside its load window on the reservation's held ground, at the kernels'
widest rank (32): 14.06 MB for Qwen4's eleven KV layers of two KV heads. It is the
identity — every weight zero, so δ = 0 — until a fitted adapter is loaded into it, and every wave's
attention reads it whether or not one is. A load writes it in place on the device's
stream, ordered after every wave already issued, a lower-rank adapter padded with zeros
to 32 (`models::reading_adapter::AdapterBuffer`); with none, the identity is written
back. Nothing about a wave's geometry changes with it.

The draft head's attention layer is adapted as the trunk's are: it reads the same placed
sections, and a draft that reads them uncorrected proposes what the corrected trunk will
not accept. Its KV layer is the buffer's last, fitted with the trunk's from the same
pairs. Its wave pass reads it from the wave's adapter at its own KV layer, and the draft
walk builds an adapter of the walk's sequences' tables read from the head's layer
(`WaveAdapter::from_layer`), since a walk step names its caches' layer 0. A drafted
position lies past every table and reads base.

### 3.4 Beyond a flag: classes read from the data

A chunk's class can say more than placed or live, and what it says is chosen from the
fit (§5.2), not guessed. The displacement may depend on

- **the offset within the section**: a section's first rows were sealed with the least of
  their own context before them, and the literature finds most of the error there (§2);
- **the section's kind**: a knowledge-base member, a tool section, a system section;
- **the section's ordinal** among those placed.

The cheap use of a class would be a gain, one scalar per class on one shared map; the
lab (§5.3) finds it buys under a point. What works is the class choosing the map: the
**class core**, `δ = W_x·v + W_c·(A·v)` for a token of class `c` — a full-rank linear map
shared by every class, and a rank-`r` core per class through one shared projection `A` —
one matrix whose argument is the class. A shift per class adds 0.2 points over it and is
left out, so the kernels need per-class sums of `aⱼ·vⱼ` and no per-class attention mass.
The correction is high-rank in its output: reduced to its top 32 output directions it
keeps 15% of the displacement against 33% (§5.3), so it cannot ride on a narrow
accumulator; the per-class sums are full width.

**K is partly reachable from the kernel.** A correction of placed K moves onto the query:
placed chunks scored with `q' = q + Aᵀ·(Bᵀ·q)`, computed once per row. RoPE is applied at
read, so only a correction that commutes with the rotation (a complex scale per frequency
pair) moves this way. It is kept for after §4's patching run says whether K matters.

## 4. Placement: the patching run

Before anything is fitted, the sealed-fresh harness (`zend/src/session/sealed_fresh*.rs`)
measures where the displacement is and which part of it the reader's judgment depends on.
For each failing case (a sealed run that says the file is absent, whose fresh run reads
it):

1. **The deviation map.** Sealed against fresh K and V of every placed section, at every
   attention layer, by position within the section: relative norm and cosine. Does it
   concentrate in a section's first rows, and does it grow with depth?
2. **Patching by layer.** The sealed run with one attention layer's placed K/V replaced by
   the fresh run's, layer by layer; then K only and V only.
3. **The reading.** A layer whose patch flips the answer to read the file, or moves the
   first answer token's distribution toward the fresh run's (KL), is adapted. A layer that
   changes nothing is left base.

The harness already swaps sealed for fresh chunks at a section's ends (the anchor arm);
this swaps by layer and by K or V. The answer says which layers carry the adapter, and
whether V (the case if the read is found and misjudged, which the adapter covers) or K (if
it is not found, which it does not) carries the damage.

## 5. Fitting: closed form, no backpropagation

The delta is linear in the V it corrects, and its target is too: a placed token's V as the
sealed slot read it, `x`, against the same token's V prefilled fresh, `v_f`. Per KV head of
every attention layer, the fit makes `x + Mᵀ·x ≈ v_f`, with the displacement
`y = v_f − x` regressed on `x`:

`M = (G + λI)⁻¹·C`, `G = Σ x·xᵀ`, `C = Σ x·yᵀ`,

summed over the placed tokens of every fitting pair, with `λ` a small ridge relative to
G's mean diagonal. The reduced rank keeps the `r` output directions the fitted map reaches
with the most energy, the top eigenvectors `V_r` of `Cᵀ·M`, so `M_r = M·V_r·V_rᵀ`, and the
LoRA pair is `A = (M·V_r)ᵀ`, `B = V_r`. It needs only forward passes and a `d × d` solve per
head, which is what this engine runs.

- **V against V.** Both sides of the regression are V the engine wrote, read back from the
  two slots (`ChunkedKvBacking::read_sealed_values`); o_proj, the gate and the attention
  weights never enter the fit, because the delta of §3.3 acts before all three.
- **Sufficient statistics, not rows.** Per KV head, `G`, `C` and the two energies `Σ|y|²`,
  `Σ|x|²` (`d × d` each, `f64`), summed pair by pair; a pair's rows are read one KV layer at
  a time and dropped.
- **Matched rows by layout.** The fresh side prefills the prompt piece by piece, every
  section in its own chunks, as the sealed side holds it, so a section's tokens lie in
  matching chunks on both slots; nothing is decoded but the one token that ends each turn
  (§5.1).
- **Every placed token at once.** The transform reads a stored V and nothing that depends
  on the layers before it, so every layer's fit is independent and one pass fits them all.
- **A no-op where nothing is placed, by construction.** Only the placed part of the sum is
  corrected (§3.3); no zero-target rows are needed to teach it.
- **The rank** is swept: the share of the held-out displacement energy explained,
  `1 − Σ|y − M_rᵀ·x|² / Σ|y|²`, at each power-of-two rank, per KV head and layer, computed
  from the held-out pairs' own `G`, `C` and `Σ|y|²`.
- **The quantization production uses.** The sealed side reads the K/V at the levels the
  card stores, so the fit covers the C-level mix the battery shows, not BF16 alone. The
  fresh side's target is V as a fresh read sees it, under the session's turn policy.

If the closed-form fit plateaus, the same captures train a correction end to end by
distillation (KL to the fresh run's next-token distribution, as KV Packet trains), which
needs a backward path the engine does not have. That is a fallback, not the plan.

### 5.1 The data: prefilled projections

The training set is generated, not collected: projections drawn in their thousands to tens
of thousands, each prefilled twice, nothing decoded, nothing labelled.

**A pair.** A projection is a system prompt with its placed sections, followed by a
reader text. Its two prefills (`candle-conversation/src/reading_adapter/`, which knows no
tenant):

- **sealed** (`SealedSide`): production's path. The tenant opens the `Sequence` and its
  selection as its own turns are projected; the placed sections are their stored K/V and
  the reader text is forwarded over them. Gives `x` for every placed token, at every KV
  layer.
- **fresh** (`ReadingPair`): the same prompt prefilled piece by piece on a bare slot,
  every section in its own chunks, then the same user half. Gives `v_f` for the same
  tokens.

Both slots are described at their turn's end and their chunks held as captures, so the V
is read from exactly what each slot's last forward attended. The rows are the corrected
tokens themselves: every placed section of the projection but the first (§3.3) gives one
row per token, so a projection gives thousands of rows at every layer, and the question's
length does not matter.

**The combinations cover how production reads.** The displacement depends on the
reading context, so each projection draws what differs between a section's seal and its
read:

- which sections are placed, their order, and their place in the range;
- the tree lead placed or not;
- a file's later sections with and without the sections before them;
- how full the range is, and how deep;
- the C-level mix the card stores.

Each tenant draws its projections from what its substrate holds; the draw is seeded, so
a run is reproduced from its seed.

- **zend** (`zend/src/session/reading_pairs.rs`, over the sealed-fresh harness's
  `SealedHalf`): any file the knowledge base places as the needle, read under one of the
  questions a user asks of a file (`READER_TEXTS`), the seed's mandatory files ahead of
  it, other files beside it in a drawn order up to a random token count, the needle first
  or last among those, and a random tools mode, so the tool sections placed vary with it.
  A file is drawn once it is read: the draw waits on no calibration. The binary runs no
  ingest pass, so it restores from their records the files it places, as the pass does
  (`ZendSession::restore_recorded_files`): the seed's once, then each draw's needle and
  neighbours before the draw is read — the whole knowledge base restored at once holds
  more than WhiteWorld's 64 GB. It reaches the repositories through an agent file of its
  own whose checkouts push nothing (`--agent`).
- **npcd** (`npcd/src/engine/mind/reading.rs`): a character's conversation, resumed under
  the mind's projection as its talk turn resumes it, its acts and response templates
  installed as the loader installs them, and one of the user texts its turns read. The
  identities are not installed: they are built from the worlds the cast stands in and
  selected by a persona, and a read of the substrate holds neither. The documents a talk
  turn gathers are placed as turns, which §3.3 counts as live, so an npcd draw fits only
  the sections its projection places.

**The fresh side is the cost.** Each pair costs one full prefill of its prompt; the
sealed side forwards only the question. The fresh prefill sets the budget: thousands of
pairs at production's range sizes are about a day of BlackWorld. Shorter ranges still
carry the mismatch, but the gap grows with depth, so full-size ranges stay in the mix.

**More rows than the fit needs.** Each head's solve is a `d × d` ridge regression with a
capped rank, and every placed token is a row. Breadth of combinations matters more than
their count.

**Held out.** The dependency battery's questions never enter the pool, as the battery
never enters ingest (`zend.ignore`), so it stays the measure. The binary draws its
held-out questions apart from its fitting ones and sums their statistics apart, and the
rank sweep is read from those. Fitting decodes nothing; the behavioural evaluation does,
since whether the model stops judging its sections absent is behaviour (§6).

**The generator** (`motherd/examples/reading_adapter`, `zend` or `npcd`): draw `--pairs`
projections to fit and `--held-out` more to test; prefill each pair; read its placed
tokens' V at every KV layer from both slots and add them to the fitting or held-out
statistics (`Fitting`); solve; print each head's displacement and held-out share by rank,
and the breakdown of §5.2; write `adapter.safetensors` (`layers.{l}.heads.{h}.lora_A`,
`lora_B`) and `report.json`.

The fit's reading of V needs every placed chunk dequantized, including the production
mix where a chunk's K bands are float and its V bands quantized, as C0 stores them
(`dequantize_sealed_in_place` converts any full chunk with a quantized band).

### 5.2 The breakdown: what a chunk's class should carry

Every placed row is also bucketed, along three axes one at a time
(`candle-conversation/src/reading_adapter/breakdown.rs`): its offset in its section
(0–7, 8–31, 32–127, 128–511, 512+), its section's ordinal among those placed (0, 1, 2–3,
4–7, 8+), and its section's kind (its collection, or a bare section's name; the
knowledge base's members, named `section#<id>` in the dump, are the one kind `section`). Each bucket keeps its own `G`, `C` and `Σ|y|²` beside the whole
fit's, on both sides of the split. For each bucket of the held-out rows, at the adapter's
rank (`breakdown_report.rs`):

- **shared**: the share the one map fitted over every placed row explains;
- **with gain**: the same map scaled by the bucket's gain `g = tr(Mᵀ·C_b) / tr(Mᵀ·G_b·M)`,
  fitted on the bucket's fitting rows: the class-gain form of §3.4;
- **own**: a map fitted on the bucket's fitting rows alone: a map per class.

With gain close to shared, a flag serves; with gain well above it, the class carries a
gain; with own well above gain, the class needs a map of its own. The summary weighs every
head by its held-out displacement energy, and gives each bucket's share of that energy,
which says where the displacement is.

### 5.3 The lab: which form the data supports

The fit of §5 solves one form. Which form to build into the kernel is chosen in the lab
instead: the binary keeps each draw's rows (`--capture <dir>`,
`candle-conversation/src/reading_adapter/capture.rs`) — a section's first 32 rows whole and
one in eight after, every layer's sealed and fresh V, each row's place, and per corrected
section the mean V ahead of it in the reading slot, all of it and the chunk just before
(`context.rs`) — and `motherd/examples/reading_adapter_lab` fits every form on the same
pairs in closed form, chooses each one's ridge on validation pairs and scores it on test
pairs (`reading_adapter/lab/`). Each form is a set of blocks of one feature row per token
(`blocks.rs`): the token's V; a constant; a one-hot of its class; the **class core**,
`onehot(class) ⊗ A·v` with `A` the linear fit's rank-`r` input projection, which is one
matrix `B·D_c·A` whose argument is the class; the two context means; random ReLU features
of `v`, a nonlinear map's capacity. A class is a scheme over the section's ordinal band
among the corrected sections (2nd, 3rd, 4th–5th, 6th–9th, later), the token's offset band
(0–7, 8–31, 32+) and whether the section is a knowledge-base member.

Results of 2026-12-19, WhiteWorld's substrate, zend draws, the share of the held-out
displacement energy explained (weighted by each head's energy):

| Form (10–16 pairs) | all | offset 0–7 | 8–31 | 32+ |
|---|---:|---:|---:|---:|
| linear | 28.5% | 57.2% | 30.4% | 25.0% |
| affine | 28.6% | 57.4% | 30.6% | 25.1% |
| a shift per class | 29.3% | 60.4% | 32.0% | 25.4% |
| class core, rank 16 | 32.1% | 73.1% | 40.4% | 26.2% |
| context means | 29.2% | 60.9% | 32.1% | 25.3% |
| class core + context | 32.0% | 73.4% | 40.2% | 26.1% |
| nonlinear (no epilogue applies it) | 29.2% | 60.2% | 33.3% | 25.1% |
| everything | 32.3% | 74.1% | 41.4% | 26.2% |

(the trunk's eleven KV layers, 10 pairs.) On layers 0, 5 and 9 over 16 pairs the class core at rank 16,
32 and 64 explains 31.5%, 32.6% and 33.5% (offset 0–7: 56.8%, 60.1%, 65.2%), reaching the
everything form at 64; and at rank 32 over 20 pairs the class schemes give offset alone
29.5%, ordinal alone 30.3%, offset × member 30.0%, offset × ordinal 31.8%, all three 32.6%.

Over all 160 pairs (96 fitted, 32 validating, 32 tested), the eleven KV layers, the class
core at rank 32 with all three axes:

| Form (160 pairs, rank 32) | all | offset 0–7 | 8–31 | 32+ |
|---|---:|---:|---:|---:|
| linear | 30.0% | 60.4% | 32.8% | 26.0% |
| affine | 30.1% | 60.6% | 32.9% | 26.1% |
| a shift per class | 30.6% | 62.8% | 34.1% | 26.4% |
| class core | 34.5% | 78.0% | 46.7% | 27.6% |
| context means | 31.1% | 63.8% | 35.0% | 26.7% |
| class core + context | 34.8% | 78.3% | 47.2% | 27.9% |
| nonlinear | 32.0% | 64.0% | 36.7% | 27.5% |
| everything | 36.1% | 79.0% | 49.5% | 29.1% |

The 70-pair run gave the same within 0.2 points on every form (class core 34.7%), so the
ranking is settled at this size. A nonlinear map shows two points over the linear one,
most of it in the body, and every input together 1.6 over the class core: not worth a
per-token nonlinear kernel.

What it says:

- **The class core is the form**: one matrix with the class as its argument closes the
  most of every applicable form, within a point of every input together.
- **The class chooses the map, not its strength**: a shift or gain per class buys under a
  point.
- **The axes interact**: offset and ordinal alone buy little, together most of it; the
  correction a token needs depends on which section it is in and where in it, jointly.
- **Neither the bias nor context as mean V adds anything**, and nonlinearity adds a point or
  two that no per-row epilogue can apply.
- **The body is the limit**: past a section's 32nd row about 72% of the displacement is
  not a function of the token's V, its class or those context means. What drives it there
  is not yet found; attention-weighted context and the token's own K are the next inputs.

**What it asks of the kernel.** Three further measures (160 pairs, layers 0, 5 and 9;
`lab/run.rs` `OUT_FORMS`, `SPLIT_FORMS`, `class_core_noshift`) fix the kernel's shape:

| Form (layers 0/5/9) | all | offset 0–7 | 8–31 | 32+ |
|---|---:|---:|---:|---:|
| class core | 33.2% | 63.9% | 47.9% | 28.8% |
| class core, no shift per class | 33.0% | 63.6% | 47.6% | 28.7% |
| class core, output reduced to 128 directions | 26.7% | 55.9% | 39.7% | 22.7% |
| … to 32 | 15.4% | 39.5% | 24.3% | 12.4% |
| linear part whole, class part reduced to 32 | 30.6% | 51.5% | 39.4% | 27.9% |

The correction is high-rank in its output, so no narrow accumulator carries it, and the
shift adds nothing worth a per-class mass. Per-class sums at full width do not fit beside
the kernels' own (30 × 256 floats a row against ~3 KB of free shared memory, and no free
registers), so they are taken as differences of the one running sum at class changes
(§3.3), and the correction is applied once per row after the merge. Step 4 is built to that
shape.

### 5.4 The attention-space measure

The fits of §5–§5.3 score a correction by the share of `|y|²` it removes, distance between
rows. The reader never sees that distance. It sees scores, `s_j = q·R(p_j)k_j / √d`, and an
output, `o = Σ softmax(s)_j·v_j`, and the two weigh a displacement unlike any row norm:

- **K reaches the reader through the softmax, which exponentiates it.** Write a corrected
  section's score moves as `δs_j = μ + ε_j`, its mean and the spread about it. The
  section's log mass moves by about `μ + ½·Var(ε)`, and within the section the mass moves
  to the rows `ε` raised most. Zero-mean noise in K does not cancel: it raises the
  section's mass and makes it spiky. The largest of `N` spurious raises grows like
  `σ·√(2 ln N)`, so a needle that holds its own against a few rows loses to many.
- **V reaches it through an average.** Per-row noise in V shrinks with the rows a query
  attends; a part every row of a section shares does not, and lands in the output whole.
- **Not every dim of K is alike.** A rotary pair that turns within a section's length
  carries position; one that barely turns, and the dims past the rotary ones, carry
  content alike at every row, and RoPE models concentrate large Q and K values in exactly
  those (Jin et al., arXiv 2502.01563; Barbero et al., arXiv 2410.06205). A
  context-dependent offset there moves every row of a section the same way: it is `μ`.

So the measure scores the reader's own queries
(`candle-conversation/src/reading_adapter/attention/`). The R16 K format co-stores each
token's Q — the first query head of its KV group, un-rotated — so the fresh slot's reader
rows give the queries (`ChunkedKvBacking::read_sealed_queries`,
`ConversationEngine::read_capture_queries`), and the model's rotary base gives the rotation
(`ConversationEngine::rotary`). The fresh slot is the reference; the sealed arm is the same
slot with each corrected section's K and V taken from the sealed slot at the fresh
positions — what the patching run's sealed transplant (§4) reads. For each of the reader's
last queries, every KV layer and head (`query.rs`):

- each corrected section's attention mass fresh and with the sealed K, the needle's apart
  from the others', and the sink's (the slot's first four rows);
- `δs` over the corrected rows: its mean, its mass-weighted mean, its maximum, each
  section's `μ` and `σ`, by band — **fast** pairs (a full turn within 1,024 tokens),
  **slow** pairs and **flat** dims — and in a section's first eight rows against its body;
- the mass on the eight most raised rows, fresh and sealed, and the needle's own
  distribution, fresh against sealed (KL, and whether its top row moves);
- the output's relative error with the sealed K, the sealed V, both, and the sealed V with
  each section's `δv` replaced by its mean.

Beside it, the corrected rows' own geometry, un-rotated (`geometry.rs`): the norm ratio and
cosine of sealed against fresh — a stretch or a turn — the share of `|δk|²` in each band
against the share of `|k|²`, and the share of `|δk|²` and `|δv|²` each section's mean
carries. `motherd/examples/reading_adapter --attention N` runs it over N held-out zend draws
as `attention.json`.

## 6. Measures

| Measure | Target | Read from |
|---|---|---|
| Patching: layers that flip a failing case | names the adapted layers | §4 |
| Fit: displacement explained, by layer and rank, held out | chooses the rank | §5 |
| Failing sealed-fresh cases read | most of them | the harness |
| Expected items named when in an answer file's text (C1) | from ~68% toward P1's ~98% | light battery, the in-view table |
| Recall with an answer file placed | above today's ~48% | light battery, Figure 9.12-6 |
| Think length and "states a gap" share on misses | down | the light battery's reasoning |
| Prompts with nothing placed | next-token KL to base within noise | a held-out set read fresh |
| Selection | placement unchanged (§7, risk 2) | the selection probe |
| Decode | within noise of today's | the gates' throughput rows |

The light battery (C1, one run, about an hour) measures each step; the full battery
confirms the result.

## 7. Risks

1. **Tied to the model and the sealing recipe.** A new model, a changed lead, range or
   prompt ahead of the collection changes the displacement, and the adapter is fitted
   again. The closed-form fit makes that a capture pass and a solve, not a training run;
   a changed recipe that is not refitted is a silent regression, so the adapter is named
   with the model and the seal version it was fitted against, and refused on a mismatch.
2. **The reader's Q signatures move.** Provenance compares a question's Q signatures
   (reader rows, with the adapter) against sections' signatures taken at the seal (base).
   An adapted layer below a signed layer changes the residual stream that layer's Q is
   computed from, wherever the question attended a placed section. The selection probe
   measures placement with the adapter on and off.
3. **Judgment may form past o_proj, or in K.** If the V fit closes the displacement and the
   misjudgment stays, the K displacement (§4) or the MLP after the adapted attention
   layers is next, with the distillation fallback of §5, since neither is reached by a
   delta on V.
4. **The kernel cost.** The placed sum doubles the attention kernels' output accumulators,
   and the epilogue adds `2·r·d` per row and head. Decode and prefill are measured before
   and after on every card (§6, the decode row); a variant whose occupancy falls is
   retiled, or carries the placed sum in shared memory.
5. **A uniform correction for a non-uniform context.** A section placed with its lead and
   predecessors needs less correction than one placed alone. The fit sees both in the
   live mix; the risk is a mix that leans one way.
6. **The 4-bit K/V levels.** KVShareArena found 4-bit K/V costs every repair. The fit
   covers the levels used; if the high C-levels resist, the measure says so per level.

## 8. Alternatives considered

- **Seal behind a fixed long natural text** (Fast to Start's offline fix). An ingest
  change, and it removes the shared displacement only; the reader would still read each
  section behind a context it was not sealed in.
- **Fine-tune the model on separately sealed K/V** (Block-Attention, KVLink, TurboRAG).
  Changes the weights that compute stored K/V, so the corpus is resealed, and costs
  general ability.
- **A learned transform of K as well as V** (C2C/LCF style, a residual on both, gated per
  layer and head). The V delta built here is the part of it an o_proj LoRA reaches (§3.3);
  K is added only if §4 finds the damage there, and it changes where attention looks,
  which the selection probe then has to measure.
- **Learned tokens around each section** (KV Packet). An ingest change, and it needs
  resealing.
- **An o_proj LoRA on every row** (no restriction to the placed part). It runs at o_proj
  with no kernel change and sees the reading context, but after attention the placed and
  live contributions are one vector: it cannot tell how much of a row came from placed
  K/V, applies one correction whatever the row's share, and corrects live content with
  the same map. It is no longer a no-op without placed content and cannot stay installed
  for every conversation (§3.3).
- **The transform at splice** (each placed chunk's V dequantized, multiplied through
  `I + B·A` and requantized into a copy the slot owns). Equivalent by linearity, and no
  attention kernel changes; but every placement pays a dequantize and a requantize, the
  requantize adds a quantization step of error to every placed token, and the slot holds a
  copy of every adapted band. Built inside the palette-4 convert on 2026-12-19 and
  reverted the same day: that kernel is the seal and ingest path's, and is not touched.
- **Recompute a share of each section at placement** (CacheBlend, EPIC, CacheWeave). Costs
  a prefill per placement on the hot path and does not touch the judgment; it combines
  with the adapter if the adapter alone falls short.
- **Run the recurrence over placed sections.** The recurrence is not the cause (§1).

## 8.1 Fitting in production: a calibration phase

The adapter is fitted by the engine itself, as a calibration phase that runs once the
question calibration has drained (`zend/src/calibrate/`), at its urgency and its
parallelism, and it is the only way an engine has one: no adapter is carried in the
repository. With none stored, placed sections read base — the identity.

- **What it accumulates.** Only sums, in one pass: per KV layer, head and class, `G_c =
  Σ x·xᵀ`, `C_c = Σ x·yᵀ`, `Σ x`, `Σ y` and the energies, over the corrected rows of every
  pair drawn (`class_core/stats.rs`), fitting and held-out pairs apart. The class core's
  normal equations under any projection `A` are assembled from them
  (`class_core/assemble.rs`), so `A` is chosen after the rows are summed and the pairs run
  in parallel waves in any order.
- **How it is solved.** As the lab solves it (`class_core/solve.rs`): `A` from the linear
  fit, each ridge solved on the fitting pairs and scored on the held-out ones, the best
  kept. The share over every head, weighed by energy, is the adapter's.
- **When it is installed.** When the held-out share clears 20% it is written to the
  substrate as `reading_adapter/<trunk>` (`stored.rs`), with the frame it was fitted
  behind, and every member installs it as the record applies — as the chunk exclusion is
  installed. A share under the floor stores nothing and the engine reads base.
- **When it is fitted again.** When the stored adapter's trunk or frame is not the
  engine's: a new model or a new prompt ahead of the knowledge base. Nothing is carried
  across either; the old statistics are not kept.
- **Who fits it.** One member at a time, under a lease of its own beside the calibration
  units' (`ingest_lease::share_reading_adapter`), as the exclusion fold is; the others wait
  for its record. Every pass, stored or not, is recorded as `reading_adapter_fit/<trunk>`
  with its frame and share, so a pass under the floor is not run again until the frame
  changes.
- **Progress.** The status reports the pairs drawn of those the pass draws
  (`reading_adapter` on `/v1/status`), and the zend page shows it as the strip after the
  questions'.
- **Built** (`zend/src/calibrate/reading/`, `zend/src/session/reading_calibration.rs`): every
  member looks at the record at load and every ten minutes and installs it in the model
  (`ConversationEngine::install_reading_adapter`); one member, under the lease and once
  the calibration has drained, draws 160 fitting and 40 held-out pairs as the fit binary
  draws them (`session::reading_pairs::draw_request`), `calibrate.files_in_flight` at once,
  sums each head's class statistics pair by pair (`class_core::CorePass`), solves the class
  core at rank 32, and stores and installs it at 20% held out or more.

The model holds the adapter buffer (§3.3), the identity from load until a stored adapter
is loaded into it, and the KV layers it spans are the engine's
(`ConversationEngine::reading_adapter_layers`), which is what a pair matches and a fit
spans — the draft head's included. It holds each
slot's class table as its placement declared it — a byte per chunk of the sections after
the first (`projection_assembler::class_bytes_of`, a knowledge-base member marked by the
projection as it places it, `ResolvedSection::member`), copied to a view at its carve and
dropped with the slot. A wave builds each group's array of tables once a forward on its
span (`WaveBuffer::ReadingClassTables`), and each attention layer reads its launch from it.
A prefill launch's class sums are a carve of the wave's span the plan prices
(`WaveBuffer::ReadingAdapterScratch`, `reading_adapter_scratch_bytes`): a row per token and
query head, its row-splits a split launch's most on the device
(`prefill_utils::prefill_split_rows`), ~40 KB a row at head dim 256 — so a wave's width is
chosen with the adapter's scratch in it. Decode's is taken as the split-KV partials are
(`grow_scratch`).

**No production launch binds the adapter.** Decode's class sums are not bounded by the
card: a launch's row-splits are its rows times its splits, and under a QSA selection the
split count comes from the selection's stride (up to 256), not from the SMs. At 48 slots ×
32 heads and 64 splits that is ~3 GB of class sums a launch, more than any forward's span
is priced for (`kernel_scratch.rs` prices the recent asks), so the ask fell through held
ground to the driver until decode found no VRAM: draft walks, turns and calibration readings
failed with "the split-KV partial pool could not be allocated" from 08:26Z on BlackWorld on
2026-12-20, the adapter's pool failing under the split-KV pool's status. Qwen4's wave and
draft walk therefore bound no class core, and on 2026-12-21 it was removed: the buffer, the
fitting, the store and the install with it. What they bind instead, once class offsets are
fitted, is the class bias (`docs/kv_placed_unmask.md` §9): the same class tables, a score
bias per class, no class sums, 31 values of scratch a row; its plan prices the class tables
and the prefill's row biases (`ModelGeometry::class_bias`).

## 9. Build order

1. **Built.** Reading a sealed sequence's V back in logical order
   (`ChunkedKvBacking::read_sealed_values`, `candle-nn/src/kv_cache/chunked/backing/values.rs`):
   full chunks holding a quantized band — float K beside quantized V included —
   dequantized into temporary F16 bands, the palettes gathered back
   into dim order by each head's palette map; the gather unit-tested on exact values.
2. **Built.** A described slot's capture read a KV layer at a time
   (`SchedulerRequest::ReadCaptureValues`, `ConversationEngine::read_capture_values`), the
   capture of a raw slot left to its caller (`infer_raw_token_ids_swapped`).
3. **Built.** The pair and the fit, tenant-free, in `candle-conversation/src/reading_adapter/`:
   the sealed side, the fresh side with the placed sections' chunks matched, the seeded
   draw, the statistics, the Cholesky and Jacobi solves, the reduced-rank fit and the
   held-out share, each unit-tested on exact values. Each tenant's projection beside its
   own code (`zend/src/session/reading_pairs.rs`, `npcd/src/engine/mind/reading.rs`), and
   one binary for both, `motherd/examples/reading_adapter`.
4. The adapter in the attention kernels (§3.3, §3.4). **Built:** the run snapshots, the
   masked PV of a tile two runs share and the per-class sums in paged decode, the
   multi-slot prefill and the chunked prefill; the correction after decode (into the
   combine) and after prefill, before the gate; the launch arguments
   (`prefill_utils::AdapterLaunch`, taken by `paged_decode_attn`, `paged_decode_attn_q8`
   and `paged_prefill_batched`); measured in §3.3. **Built:** the per-slot class table,
   set by the projection for placed sections and never by a seal slot, bounded by its
   length in the kernels, and the adapter's buffer allocated with the model as the
   identity and loaded in place, read by every attention layer, the draft head's in its
   wave pass and its walk included (§3.3, §8.1).
   Each existing kernel is changed on the micro harness
   (`candle-examples/examples/decode_ab`, Qwen4 scenarios), its golden extended to the
   per-class sums and its profile measured before and after on every card. Baseline,
   RTX 3090 (WhiteWorld), kernels at `9d31d5f25`, µs: decode b1 2K 82.6, b1 32K 613.1,
   b8 2K 332.5, b8 8K 1157.6 (BF16 arena); b1 40-section KB 785.8, b8 5777.6 (Q8_0);
   prefill of 256 tokens b1 2K 4394, b1 40-section KB 25973.
5. **Built.** The class core and its store
   (`candle-conversation/src/reading_adapter/class_core/`, `stored.rs`): the per-class
   statistics, their assembly and solve, and the substrate object
   `reading_adapter/<trunk>` with the trunk, the files collection's frame
   (`members_frame_of`), the core's rank, the classes, the KV layers (the trunk's and the
   draft head's), the head shape, the held-out share and the pairs in its
   metadata. An adapter whose trunk, heads or frame are not the engine's is not read
   (§7, risk 1; `StoredAdapter::reads`).
6. **Built.** The calibration phase (§8.1): pairs drawn as the fit binary draws them, the
   statistics summed, the solve, the gate, the store and the install, the progress on the
   status.
7. The patching run of §4 and, after step 4, the measures of §6, light battery first. The
   patching run decides whether K needs a correction of its own.

## Sources

- Block-Attention for Efficient Prefilling — https://arxiv.org/abs/2409.15355
- KVLink — https://arxiv.org/abs/2502.16002
- TurboRAG — https://arxiv.org/abs/2410.07590
- Fine-Tuning a KV Cache Concatenation-Aware Model or Recomputing KV Caches? Why Not Both? — https://arxiv.org/abs/2609.09768
- KV Packet — https://arxiv.org/abs/2604.13226
- KVShareArena — https://arxiv.org/abs/2609.10266
- Cache-to-Cache — https://arxiv.org/abs/2510.03215
- Latent Cache Flow (LCF-X) — https://arxiv.org/abs/2605.22863
- Fast to Start, Slow to Finish — https://arxiv.org/abs/2611.41720
- CacheWeave — https://arxiv.org/abs/2611.01735
- EPIC — https://arxiv.org/abs/2410.15332
- CacheBlend — https://arxiv.org/abs/2405.16444
- APE — https://arxiv.org/abs/2502.05431
- LinearKV — https://arxiv.org/abs/2608.11231
- Cache2LoRA — https://arxiv.org/abs/2610.24107
- Rethinking LoRA Memory Through the Lens of KV Cache Compression — https://arxiv.org/abs/2606.05698
