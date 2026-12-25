# Provenance signatures, version 2: three layers, hierarchical magnitude

**Status: built and switched (2026-12-02).** It replaced the folded three-group signature
(`provenance/wide_sig.rs`, `FoldParams::derive`, both removed) for the re-ingest. The code is
`candle-conversation/src/provenance/sig_v2/`; the selection that reads it is
`docs/provenance_selection_v2.md`, whose §9.9 records the switch as built. The evidence is
`docs/results/provenance_attention_2026-12-02.md` (§2, §5.1–§5.6), and the learnings are
gathered in `docs/results/provenance_hit_maps_2026-12-01.md` §6.

## 1. Why

The folded signature kept one bit a dim of `sign(Q)` for three groups: `[n − 2, 1, 1]` over the
capture layers. On Qwen4Exp that was the XOR fold of L3–L39, then L43, then L47. The raw-Q
measurements found three problems with it:

- **The fold discards the layers that answer.** Read against the content's own keys, the layers
  that find the files a cross-file question is about are L7–L31. L15 fuses best, L7 is best
  alone, and L43/L47 are among the weakest. The fold XORs L7–L39 into a group that agrees at
  chance and meets no layer's keys.
- **One bit a dim loses the dims that dominate.** Two magnitudes a dim (a "large" bit beside the
  sign) recover the raw Q's quality at L15. One magnitude a vector does not help.
- **Averaging the groups equally dilutes the strong one.** L15 alone beat L15 + L43 + L47
  averaged.

## 2. The layout

A signature is **2,048 bits, 256 bytes, a token**, spread evenly over three single layers. The
layers are integers set per model, approximated when a model has none (selection §2). On
Qwen4Exp they are:
- L15, where cross-file questions are answered;
- L43 and L47, the top layers, where a question finds the one file it is about (§3.1 of the
  results).

Each layer has two KV heads, and its query is the first query head of each KV group (the R16 Q
capture). No layer is folded.

Every part is a multiple of 16 bytes, the kernel's aligned load, so the page needs no padding:
`3 × (64 B signs + 16 B levels) + 16 B header = 256 B`.

| Part | Stored per token | Bytes |
|---|---|---|
| header | `e_G`: the token's overall scale G (the RMS of all six head vectors), log₂ in 1/16 octave, 8-bit | 1 |
| header | `e_{l,h}`: each head's RMS relative to G, log₂ in 1/16 octave, 8-bit; 3 layers × 2 heads | 6 |
| header | the token id the signature was taken at, u32 | 4 |
| header | spare, zero | 5 |
| levels | `L_{l,g}`: one level bit per dim group, shared by the layer's two heads; 128 groups a layer | 3 × 16 |
| signs | `s_{l,h,d}`: the sign of every dim of every head | 3 × 64 |
| **total** | | **256** |

**Every signature keeps its token**, in its own header. That holds for every record that keeps
signatures: sections, turns, calibration windows and anything distilled to provenance.
- Under the folded signature a distilled record (a calibration) kept its signatures and dropped
  its tokens. A match then named a position whose text could no longer be read, so the questions
  a calibration asked and the words a lock ran along could not be shown or checked.
- In the header the id costs nothing extra: it is resident with the signature, and a match reads
  its text without another lookup.
- A calibration keeps its signatures, and with them its tokens, only: no K/V. Distillation drops
  the K/V, never the tokens.

**Dim groups (per model, stored once).** Each layer's 256 dims form 128 groups. The structure
comes from what is known about Q and K, not from a sweep:
- **Large magnitudes sit in fixed channels.** They appear in the same channels from token to
  token, and in the same positions across heads (Jin et al. 2025, *Massive Values in
  Self-Attention Modules*, arXiv:2502.01563; KIVI, arXiv:2402.02750).
  - So one static order per model and layer is enough.
  - The two heads can share their levels.
- **The channels are cleanest before RoPE.** RoPE mixes each rotary pair by an angle set by the
  position (KVQuant, arXiv:2401.18079). The capture takes Q un-rotated, which is where the
  channel structure holds.
- **A rotary pair is one unit.** A rotation keeps a pair's norm, so a level shared by the pair
  means the same at any position. RoPE's massive values gather in its low-frequency pairs, which
  carry meaning rather than position (Jin et al.).

The grouping that follows, on Qwen4Exp (64 rotary dims, so 32 pairs, and 192 dims without
RoPE):

| Groups | Dims | What they are |
|---|---|---|
| 32 pairs | 64 | the rotary pairs, each pair one level |
| 64 singles | 64 | the most informative of the 192 dims without RoPE |
| 32 fours | 128 | the other 128 dims without RoPE |
| **128** | **256** | |

The structure fits the 128-group budget exactly. On another model the rotary pairs come first,
and the remaining groups are split over the remaining dims in the same proportion.

**Which dims are "most informative" is a statistic, not an experiment.** It is a dim's
contribution to the dot product times how often its level changes:
`E|q_d| · p_d(1 − p_d)`, with `p_d` the share of tokens whose level bit is set.
- A massive channel that is large on every token has `p_d ≈ 1`. Its bit would carry nothing, so
  it goes in a four, and the head scale carries its size.
- The fours are formed in rank order of the same score.
- The statistic is taken once from Q the model has already produced: the 152 battery questions'
  captured raw Q at every layer. It is computed when the model's provenance parameters are made.
- A model with no captured Q takes the expected `|q_d|` from its query weights and norm gains.
  That is the size term only, with `p_d` at ½.

**The dims are stored in importance order.** At capture each layer's dims are permuted by the
model's order, and the probe's Q and K are permuted the same way, so a dot product is unchanged.
- Every group then lies on contiguous dims.
- Each boundary falls on a 32-dim MMA step: pairs in steps 0–1 (the two halves of a pair 32
  apart), singles in 2–3, fours in 4–7.
- Unpacking a group's level is a fixed shift for each step, with no lookup table on the device.

The order is a property of the model, computed once from captured Q and kept with the model's
provenance parameters. It is a permutation per layer, the same for both heads, because the
heads share their levels.

## 3. The formula

For token t, layer l, KV head h, dim d, with g(d) its group:

1. **Token scale:** G = RMS over all 3 × 2 × 256 values of q.
   `e_G = clamp(round(16·log₂ G) + 128, 0, 255)`.
2. **Head scale:** r_{l,h} = S_{l,h} / G, where S_{l,h} is the head's RMS.
   `e_{l,h} = clamp(round(16·log₂ r_{l,h}) + 128, 0, 255)`.
3. **Dim group level:** a_{l,g} = mean over (h, d ∈ g) of |q| ÷ mean over (h, d) of |q|;
   `L_{l,g} = [a_{l,g} ≥ τ]`, with τ = 1.5. Any τ from 1 to 2 measured alike (§5.5 of the
   results).
   - The reference is the layer's mean |q|, the form the two-level result was measured in.
   - On Qwen4Exp's captured questions (`provenance_gates q-stats`) it leaves no dim always set
     at L15 or L43, two at L47, and 0–8 a layer never set.
   - A median reference carries about 23% more information a bit (mean `p(1 − p)` 0.163 → 0.200
     at L15). The code uses the mean (`sig_v2/capture.rs`, `layer_part`).
4. **Head sign:** `s_{l,h,d} = +1 if q ≥ 0 else −1`.

Here `d` is a dim in the model's importance order (§2).

**Reconstruction:** `q̂[l,h,d] = G · r_{l,h} · (1 + L_{l,g(d)}) · s_{l,h,d}`.

## 4. Scoring

Every reading is an **integer dot product per layer** on the int8 IMMA scan. Any float scale is
applied in the epilogue. How the readings make a selection is
`docs/provenance_selection_v2.md`.

- **The stored value per dim**, `s · (1 + L)`, lies in {−2, −1, +1, +2}. The gallery operand is
  unpacked from 2 bits a dim instead of 1, in the same once-per-chunk expansion, and the
  tensor-core work is unchanged.
- **The probe side is int8 at full resolution.** Only the gallery is stored. A live probe's Q
  (or K) is quantised to int8 with one scale per (token, layer, head). A stored probe is
  expanded to its {−2, −1, 1, 2} values with its record's head scales.
- **One accumulator per layer.** The scan's group axis becomes the layer axis, so `acc_l` comes
  from the same pass with no change to the grid. Layers combine with the scorer's weights `w_l`,
  so L15 is not averaged down by L43/L47 (§5.3 of the results).
- **Against another signature (phase 1, the scan):**
  `acc_l = Σ_{h,d} q₈ · s · (1 + L)`, read **without the gallery token's scales**. Phase 1 reads
  shape, and the normaliser fights loudness (selection §4.2).
- **Against keys (phase 2, reverse attention):** the content's `q̂ = G · r_{l,h} · (1 + L) · s`
  against the question's int8 K, per head, with `G · r_{l,h}` applied per element. Here the content's
  magnitude is the query's temperature (selection §6).
- **Phase locks** read the per-pair phase-1 readings of the question window against a pool file's
  sections, in a lock epilogue of the same kernel (selection §5).

The b1 BMMA backend could not carry level bits and was removed with the switch. The 3090, the 4090
Mobile and Blackwell all run the IMMA scan (selection §9.6).

## 5. Cost

- **Gallery:** about 870 MB for about 3.4 M content tokens, against 650 MB folded (+33%),
  resident on the card, with no padding. On disk it is about 4% of a token's stored K/V.
- **Tokens:** inside the 256 bytes (the header), so they cost nothing more.
- **Scan:** the same int8 GEMM, plus unpacking 2 bits a dim. On the scale measured (3.4 M
  tokens × 256 probe tokens, about 18 ms for the folded scan) it stays the same order.
  - The kernel is instruction-bound on unpacking, so that is where the extra cost lands.
  - **Accumulators:** a layer is one block of the grid, as a fold group was. The scaled and
    reverse epilogues split the K-loop at the head boundary, so they hold two accumulators where
    the folded scan held one, six over the three layers.
- **Every machine runs it.** INT8 MMA needs sm_80, and the build ships sm_86, sm_89 and sm_120
  SASS, so the RTX 3090 runs the same IMMA scan as the others.

## 6. Migration

A version-2 signature is not a fold. A stored history is stamped with its parameters
(`SigParams::stamp`, in the `PSV2` header of `sig_v2/record.rs`), and a reader refuses one signed
under other parameters (`decode_history`, `sig_v2/active.rs` `admits`).

**The switch was a wipe and a re-ingest** (decided 2026-12-02):
- **The wipe renamed the substrate folder; nothing was deleted.** The version-1 substrate stayed
  whole beside the new one as the backup.
- The substrate started fresh.
- The knowledge base was re-ingested, and every section is signed in version 2 at seal.
- Every unit was re-calibrated. Its questions were generated again and signed with their tokens
  kept.
- Conversations and npcd's minds started fresh.
  - A sealed turn keeps its tokens but not its Q, so re-signing one in place would have meant
    re-prefilling it.
  - The version-1 calibrations had lost their tokens and could not be re-signed at all.

There is no dual path: the old fold was removed with the switch.

**Build order.** The wipe needed only what writes and reads a signature, so the version-2
capture, the record and page layout, and the IMMA phase-1 scan came first
(`docs/provenance_selection_v2.md` §9.9); the locks, reverse attention, the reductions and the
fusion followed on the re-ingested substrate (`provenance/three_phase/`, selection §9.10).

## 7. The checks listed before the build

Each was listed to be measured with the captured raw Q, at the same bit count. The code is built
with the levels shared by a layer's two heads, the grouping of §2 and the mean reference
(`sig_v2/params.rs`, `sig_v2/capture.rs`):

1. **Level bits shared by the two heads, against per head.** Per-head levels were what was
   measured (two-level, §5.4 of the results).
2. **The grouping, as a check only**, against one level per dim, on the captured questions'
   raw Q. The grouping is taken from the literature (§2). The check is there to catch a model
   whose channels do not behave as described, not to choose a grouping.
3. **The level's reference: the layer's mean |q| against its median |q|**, on the same forms
   sweep. The median carries more information a bit (§3), and the mean is what was measured.
4. **Layer weights from r_{l,h} against equal votes.**
5. **The Q·Q scan with this format.** It needs content signed in version 2, the switch itself.
