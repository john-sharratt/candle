# The reading adapter: a LoRA on o_proj that reads sealed K/V as fresh

**Status:** design, 2026-12-14. Nothing here is built. §3.3's gate is per chunk of K/V:
the adapter corrects only what attention read from placed sections. It answers the reading gap of
`docs/placed_section_layout.md` §6 from the model's side, and leaves ingest and placement
as they are.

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
Qwen4-35B-A3B (`Model::Qwen4_35B_A3B_StyleTune`, 40 blocks at hidden 2048): one attention
layer in four, as its config's `layer_kinds` names them, plus the draft head's. The
DeltaNet layers between them read nothing from storage; they carry what attention wrote
into the residual stream. Nothing here names a layer by number: the adapter's layers are
whichever attention layers the fit selects, read from the loaded config.

**The adapter is a LoRA on o_proj of the attention layers the patching run selects (§4),
applied to reader tokens only.** o_proj is where the attended V enters the residual
stream, the first point at which the sealed K/V has been read through the model's own
weights with the reading context present. Our failure is the reader's judgment of what it
read, and that judgment is formed downstream of this point.

Rejected placements:

- **A transform on the stored K/V alone.** It sees only the section and what the section
  was sealed behind, so it can learn the shared displacement and none of what depends on
  where the section is read (§2, item 3), and it changes what is retrieved, not how it is
  judged. KV Packet works because its tokens are read through the model beside the
  document, not because the stored tensor is corrected.
- **The first attention layer only.** A placed section is never forwarded: its K/V is read
  from storage separately at every attention layer. A correction at layer 3 reaches none
  of the member's stored K/V at layers 7–47, and layer 3 is likely the least displaced: an
  early key depends mostly on its own token and its neighbours, and far context comes to
  dominate the residual stream with depth
  (`docs/results/theorem_depth_tests_2026-11-10.md`).
- **Every layer.** A DeltaNet layer has no stored K/V to read; an adapter there corrects
  downstream of the error with nothing to anchor it.
- **The recurrence.** It is not the cause (§1).

### 3.2 What: a LoRA, not a retrained o_proj

`y = W·x + B·(A·x)`, with W the base o_proj, frozen and quantized as the pack holds it, and
A, B a rank-*r* BF16 pair per adapted layer.

- **The seal path runs W alone.** A sealed section's tokens pass through every o_proj, and
  its output feeds the K/V of every attention layer after it. A retrained o_proj would
  change everything sealed from then on and orphan everything sealed before. With a LoRA,
  stored K/V stays exactly what the base model writes, and the corpus stands as it is.
- **The rank bounds the change.** The frozen-base methods of §2 kept general ability; the
  full fine-tunes did not.
- **The quantized weights are untouched.** No training through the quantizer, no
  requantization.
- **The rank is a measurement.** If a low rank matches the fresh read, the correction is
  the small, mostly shared shift §2 describes. If it needs a high rank, the problem is
  larger than a correction, and that is learned before anything is deployed.

A retrained o_proj is considered only if the LoRA plateaus short of the fresh read at
every rank, and it would still need W kept for the seal path.

### 3.3 Which K/V: a flag per chunk

**The delta reads only what attention took from placed sections.** A row's attention
output is a sum over the K/V it attends, `x = g ⊙ Σⱼ aⱼ·vⱼ` per head (`g` the sigmoid
output gate). Split by where each chunk came from:

`x = x_placed + x_live`, `x_placed = g ⊙ Σ_{j ∈ placed} aⱼ·vⱼ`

with the same softmax weights `aⱼ` in both halves. The adapter is

`y = W·x + B·(A·x_placed)`.

A chunk is **placed** when its K/V was spliced in from a sealed section — a knowledge-base
member, a tool or system section the projection places. Everything else is live: the
prompt's glue, the conversation's own turns, the reader's own rows. So:

- a row that attends no placed chunk gets exactly `W·x`, whatever sequence it is in;
- a prompt with nothing placed is the base model, bit for bit;
- the adapter can stay installed for every conversation, because what it corrects is
  selected by the K/V it reads, not by which rows are asked for.

**The flag is the chunk's.** Every paged attention kernel already reads a 16-byte
`ChunkMeta` per block (`candle-kernels/src/arena_table.cuh`,
`candle-nn/src/kv_cache/chunked/types/chunk_meta.rs`), two words of it reserved padding.
Bit 0 of `_pad0` becomes `PLACED`. It is set where a section's chunks are spliced into a
slot and nowhere else, so it costs no table, no upload and no host branch (`AGENTS.md`
invariants 2b, 4 and 5). Sections already lie in whole chunks of their own, each ending in
its own partial chunk, so a chunk is never half placed.

**The kernels emit `x_placed` beside `x`.** The online softmax keeps one running max and
one denominator; a second accumulator adds `aⱼ·vⱼ` only on `PLACED` chunks and is
normalised by the same denominator. The second output is written only when an adapter or
a capture asks for it; with neither, the kernels run as they do today.

**Seal slots run base.** Ingest seals a member behind its lead and the file's earlier
sections, which are placed chunks, so the delta would fire there and stored K/V would
depend on the adapter. A seal slot — a member seal, a reseal, the creation walk's system
sections — has the adapter off for the whole slot. The stored corpus stays what the base
model writes, and refitting never orphans it.

The draft head's attention layer keeps its base o_proj. It proposes tokens; the main
model's acceptance decides what is emitted. If acceptance falls on placed content, it gets
its own adapter, fitted the same way.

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
this swaps by layer and by K or V. The answer says which layers carry a LoRA, and whether
V (the case if the read is found and misjudged) or K (if it is not found) carries the
damage.

## 5. Fitting: closed form, no backpropagation

A LoRA on o_proj is linear in its input. At an adapted layer, with `x_s` the o_proj input
(the attention's gated head outputs) in the sealed run, `p_s` its placed part (§3.3), and
`x_f` the same position's input in the fresh run, the delta that makes the sealed output
the fresh one is

`B·A·p_s ≈ W·(x_f − x_s)`.

That is reduced-rank linear regression: ridge regression of the right side on `p_s`, then
the best rank-*r* approximation of the fitted map. It needs only forward passes, which is
what this engine runs.

- **Sufficient statistics, not rows.** Per adapted layer and fitting pass, accumulate
  `PᵀP` and `PᵀΔ` over the reader rows of every pair (d × d each), never the rows
  themselves. Both `W·x` products come from the engine's own o_proj, so the quantized
  weight is never read on the host.
- **Matched rows by prefill.** Both runs prefill the same text, so every row is a matched
  position; nothing is decoded (§5.1).
- **Layer by layer, in order.** Layer *l* is fitted with the layers before it already
  adapted, so its inputs are the ones it sees in production, not the fresh run's. Each fit
  is one more sealed pass over the reader rows; the fresh side is never run again.
- **A no-op where nothing is placed, by construction.** A row that attends no placed
  chunk has `p_s = 0`, so the delta is 0 whatever the fit learns; no zero-target rows are
  needed to teach it.
- **The rank** is swept: the share of `W·(x_f − x_s)` explained on held-out pairs, at each
  rank, per layer.
- **The quantization production uses.** Sealed runs read the K/V at the levels the card
  stores, so the fit covers the C-level mix the battery shows, not BF16 alone.

If the closed-form fit plateaus, the same captures train it end to end by distillation (KL
to the fresh run's next-token distribution, as KV Packet trains), which needs a backward
path the engine does not have. That is a fallback, not the plan.

### 5.1 The data: prefilled projections

The training set is generated, not collected: projections drawn in their thousands to tens
of thousands, each prefilled twice, nothing decoded, nothing labelled.

**A pair.** A projection is a system prompt with its placed sections, followed by **reader
text**. Its two prefills:

- **sealed**: production's path. The placed sections are their stored K/V, and only the
  reader text is forwarded. Gives `x_s` at every reader row, at every adapted layer.
- **fresh**: the whole prompt forwarded. Gives `x_f` at the same rows.

A teacher-forced decode is a prefill of the text it is forced on, so the reader text is
prefilled identically on both sides and every row is matched without decoding.

**The reader text reads the sections.** A question alone gives 50–100 rows, and a row that
does not attend placed content carries almost nothing (`x_s ≈ x_f`). The misjudgment forms
while the model reasons over what it holds, so the question is followed by reasoning that
reads the placed files: calibration runs with their thinking kept, and live answers, each
over the sections its own question was answered from. A projection then gives a few
hundred to a thousand rows, at almost no cost on the sealed side.

**The combinations cover how production reads.** The correction depends on the reading
context, so each projection draws what differs between a section's seal and its read:

- which sections are placed, their order, and their place in the range;
- the tree lead placed or not;
- a file's later sections with and without the sections before them;
- how full the range is, and how deep;
- the C-level mix the card stores.

A blend: the selection's own choices for each question (the realistic clusters of related
files), and random draws around them (the coverage that keeps the fit from learning one
layout). Projections with nothing placed give `x_s = x_f`: the no-op rows, free.

**The fresh side is the cost, and it runs once.** Each pair costs one full prefill of its
prompt; the sealed side forwards only the reader rows. The fresh prefill sets the budget:
thousands of pairs at production's range sizes are about a day of BlackWorld, and tens of
thousands take shorter ranges or more time. Shorter ranges still carry the mismatch, but
the gap grows with depth, so full-size ranges stay in the mix. Because the targets never
change, the fresh pass keeps `W·x_f` per adapted layer for a sampled set of reader rows,
and every fitting pass after it is sealed-only: it computes `Δ = W·x_f − W·x_s` with the
layers before already adapted. What is kept scales with rows × adapted layers × hidden
size, so the sample is sized to the disk, not to the fit.

**More rows than the fit needs.** Each layer's solve is a d × d ridge regression with a
capped rank. Ten thousand projections at a few hundred rows each is millions of rows;
breadth of combinations matters more than their count.

**Held out.** The dependency battery's questions never enter the pool, as the battery
never enters ingest (`zend.ignore`), so it stays the measure. A slice of the projections
is held out for the rank sweep. Training decodes nothing; the evaluation does, since
whether the model stops judging its sections absent is behaviour (§6).

**The generator.** Draw a projection; prefill it fresh once and keep its targets; prefill
its sealed reader rows once per fitting pass; accumulate the statistics.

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
3. **Judgment may form past o_proj.** If the o_proj fit closes the displacement and the
   misjudgment stays, the MLP after the adapted attention layers is next, with the
   distillation fallback of §5, since it is not linear.
4. **A uniform correction for a non-uniform context.** A section placed with its lead and
   predecessors needs less correction than one placed alone. The fit sees both in the
   live mix; the risk is a mix that leans one way.
5. **The 4-bit K/V levels.** KVShareArena found 4-bit K/V costs every repair. The fit
   covers the levels used; if the high C-levels resist, the measure says so per level.

## 8. Alternatives considered

- **Seal behind a fixed long natural text** (Fast to Start's offline fix). An ingest
  change, and it removes the shared displacement only; the reader would still read each
  section behind a context it was not sealed in.
- **Fine-tune the model on separately sealed K/V** (Block-Attention, KVLink, TurboRAG).
  Changes the weights that compute stored K/V, so the corpus is resealed, and costs
  general ability.
- **A learned transform on the stored K/V** (C2C/LCF style), or learned tokens around each
  section (KV Packet). The first sees no reading context (§3.1); the second is an ingest
  change and needs resealing.
- **Recompute a share of each section at placement** (CacheBlend, EPIC, CacheWeave). Costs
  a prefill per placement on the hot path and does not touch the judgment; it combines
  with the adapter if the adapter alone falls short.
- **Run the recurrence over placed sections.** The recurrence is not the cause (§1).

## 9. Build order

1. The `PLACED` chunk flag: set where a section's chunks are spliced into a slot, carried
   through fork, view carve, compaction and tier moves with the rest of `ChunkMeta`;
   unit tests on the raw `ChunkMeta` bytes.
2. The kernels' second accumulator: the paged decode and prefill attention kernels (the
   QSA-selected paths included) emit `x_placed` beside `x` when asked; tests against a
   host reference on exact values, and a test that a slot with no placed chunk gives
   `x_placed = 0` and an unchanged `x`.
3. The adapter in the wave: `y = W·x + B·(A·x_placed)` in qwen4exp's attention layers,
   seal slots base, the refusal on a model or seal-version mismatch; a seal test that
   stored K/V is bit-identical with the adapter installed.
4. The capture and the fitting binary (`zend/examples/reading_adapter`): the draw of
   §5.1 from a read-only substrate, the fresh pass keeping `W·x_f`, the layer-ordered
   sealed passes accumulating `PᵀP` and `PᵀΔ`, the closed-form fit, the rank sweep and the
   held-out test; the solver unit-tested against a direct regression on a small synthetic
   layer with exact values.
5. The patching run of §4 and the measures of §6, light battery first.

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
