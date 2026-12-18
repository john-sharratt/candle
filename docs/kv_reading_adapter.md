# The reading adapter: a low-rank V transform that reads sealed K/V as fresh

**Status:** built, 2026-12-19; fitted and measured: not yet (§9, step 6). The binary
`motherd/examples/reading_adapter` draws projections from either tenant's substrate,
read-only, fits the adapter in closed form and tests it on held-out draws; the adapter is
applied at splice and installed per trunk from the repository (steps 4–5). The adapter is
a LoRA on o_proj restricted to what attention read from placed sections, which by
linearity is a low-rank transform of each KV head's V, applied to a placed section's
chunks when they are spliced into a slot (§3.3). The attention kernels are unchanged; the
transform runs inside the palette-4 convert. It answers the reading gap of `docs/placed_section_layout.md` §6 from the model's
side, and leaves ingest and placement as they are.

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
and that form is the one built.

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

Per KV head of each adapted attention layer, `v' = v + B·(A·v)`, with A (`r × d`) and B
(`d × r`) a rank-*r* pair and `d` the head's width (256). It is the LoRA of §3.3 written
where it is applied.

- **The seal path runs base.** A sealed section's tokens pass through every attention
  layer, and their output feeds the K/V of every layer after it. Retrained weights would
  change everything sealed from then on and orphan everything sealed before. With the
  delta applied only to placed chunks in a reader's slot, stored K/V stays exactly what
  the base model writes, and the corpus stands as it is.
- **The rank bounds the change.** The frozen-base methods of §2 kept general ability; the
  full fine-tunes did not.
- **The quantized weights are untouched.** o_proj and the V projection are read as the
  pack holds them; nothing is trained through a quantizer.
- **The rank is a measurement.** If a low rank matches the fresh read, the correction is
  the small, mostly shared shift §2 describes. If it needs a high rank, the problem is
  larger than a correction, and that is learned before anything is deployed.

### 3.3 Which K/V: the placed chunks, at splice

**The delta reads only what attention took from placed sections.** A row's attention
output per query head is a sum over the K/V it attends, `x = g ⊙ Σⱼ aⱼ·vⱼ` (`g` the sigmoid
output gate, applied after the sum). Split by where each chunk came from:

`x = x_placed + x_live`, `x_placed = g ⊙ Σ_{j ∈ placed} aⱼ·vⱼ`

with the same softmax weights `aⱼ` in both halves. An o_proj LoRA on the placed part,
`y = W·x + B'·(A'·x_placed)`, is linear in `x_placed`, and so in each `vⱼ`. Restricted to act
on each head's attended sum before its gate, one block per KV head, it is

`M·Σⱼ aⱼ·vⱼ = Σⱼ aⱼ·(M·vⱼ)`, `M = B·A`,

so the same delta is `vⱼ' = vⱼ + B·(A·vⱼ)`, applied to every placed chunk and nowhere else,
and attention sums the corrected V with the weights it computes anyway. The restriction is
what the form costs, and it is stated in three constraints:

- **Before the gate.** The transform acts on `v`, so the gate multiplies the corrected sum,
  as it multiplies the base one.
- **Per KV head.** Under GQA a KV head is read by its whole query group. A transform of its
  V is one delta shared by the group: block-diagonal on o_proj's input, one block per KV
  head, the same for every query head of a group.
- **V only.** A delta on o_proj's input changes what is read, not where attention looks. K
  displacement is not covered; §4's patching run measures whether it matters.

A chunk is **placed** when its K/V was spliced in from a sealed section: a knowledge-base
member, a tool or system section the projection places. Everything else is live: the
prompt's glue, the conversation's own turns, the reader's own rows. So:

- a row that attends no placed chunk reads exactly what the base model reads;
- a prompt with nothing placed is the base model, bit for bit;
- the adapter can stay installed for every conversation, because what it corrects is
  selected by the K/V it reads, not by which rows are asked for.

**Applied at splice, to the slot's copy.** Where a section's chunks are spliced into a
slot, the adapted layers' V bands of those chunks are dequantized, multiplied through
`I + B·A` per head, and quantized again into chunks the slot owns, in the formats the
stored chunk holds. K is shared with the stored chunk as it is. The transform is two small
products per chunk and head inside the palette-4 convert that re-encodes the band, one
launch per section and layer; no flag, no table, and the attention kernels read the slot
as they read it today. The stored chunk, every other slot and the corpus are untouched.

**Seal slots run base.** Ingest seals a member behind its lead and the file's earlier
sections, which are placed chunks, so an adapter applied there would make stored K/V
depend on it. A seal slot (a member seal, a reseal, the creation walk's system sections)
splices without the adapter. The stored corpus stays what the base model writes, and
refitting never orphans it.

The draft head's attention layer reads base V. It proposes tokens; the main model's
acceptance decides what is emitted. If acceptance falls on placed content, it gets its own
adapter, fitted the same way.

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
- **A no-op where nothing is placed, by construction.** Only placed chunks are transformed
  (§3.3); no zero-target rows are needed to teach it.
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
is read from exactly what each slot's last forward attended. The rows are the placed
tokens themselves: every section of the projection gives one row per token, so a
projection gives thousands of rows at every layer, and the question's length does not
matter.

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
statistics (`Fitting`); solve; print each head's displacement and held-out share by rank;
write `adapter.safetensors` (`layers.{l}.heads.{h}.lora_A`, `lora_B`) and `report.json`.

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
4. **The splice cost.** Every placement of an adapted section dequantizes, transforms and
   requantizes its V at every adapted layer, and the slot holds its own copy of those
   bands. The projection's timing and the slot's footprint are measured with the adapter
   on (§6, the decode row); if a section placed in many slots makes the copies dear, the
   adapted bands are cached per section beside the stored ones.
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
- **An o_proj LoRA on every row** (no restriction to the placed part). It sees the reading
  context, but corrects every row whether it read a placed section or not, so it is no
  longer a no-op without placed content and cannot stay installed for every
  conversation (§3.3).
- **Recompute a share of each section at placement** (CacheBlend, EPIC, CacheWeave). Costs
  a prefill per placement on the hot path and does not touch the judgment; it combines
  with the adapter if the adapter alone falls short.
- **Run the recurrence over placed sections.** The recurrence is not the cause (§1).

## 9. Build order

1. **Built.** Reading a sealed sequence's V back in logical order
   (`ChunkedKvBacking::read_sealed_values`, `candle-nn/src/kv_cache/chunked/backing/values.rs`):
   full quantized chunks dequantized into temporary F16 bands, the palettes gathered back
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
4. **Built.** The adapter at splice. The palette-4 convert kernel's `ADAPT` instantiation
   (`candle-kernels/src/quantize/palette4_convert.cuh`, `run_palette4_adapt_v`) stages each
   chunk's V as it converts, multiplies it through `I + B·A` of its KV head over logical
   dims, and encodes it in the stored band's own format, map and scale: one launch per
   section and layer, nothing back to the host. `adapt_sealed_values`
   (`candle-nn/src/kv_cache/chunked/compress/adapt.rs`) gives a sequence whose V bands the
   copy owns and whose K is the stored chunk's; the stored chunks are read and never
   written. The scheduler holds the engine's adapter (`SchedulerRequest::InstallReadingAdapter`)
   and a reader's projection applies it in `inject_sealed_section`, the one path sections
   are placed by; turns, glue and seals never pass through it, so seal slots splice base.
   Tests: the adapted V reads as `(I + B·A)·v` of the stored within a Q8_0 step under the
   selection's palette maps, the stored V reads bit-identically after, K is shared and V
   owned, a mismatched shape is refused.
5. **Built.** The bolt-on (`candle-conversation/src/reading_adapter/bolt_on.rs`). The fit
   writes `adapter.safetensors` with what it was fitted against in its metadata: the trunk
   digest, the files collection's frame (`members_frame_of`) on the fitting substrate, the
   rank, the KV layers (the trunk's; a draft head's KV layer is not fitted) and the head
   shape. Kept as `candle-conversation/reading_adapters/<trunk>.safetensors`, it is embedded
   by `build.rs`; an engine of that trunk installs it at start, and one of any other trunk
   finds none and reads base. A substrate whose knowledge base is addressed behind another
   frame was sealed behind another prompt, and is read base (§7, risk 1). The fit, and the
   off arm of the measures, read base through `ConversationEngine::uninstall_reading_adapter`.
6. The patching run of §4, the fit on the full draw, and the measures of §6, light battery
   first. The patching run decides whether K needs an adapter of its own; it runs before
   the adapter is installed in the repository.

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
