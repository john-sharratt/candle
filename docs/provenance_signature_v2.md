# Provenance signatures, version 2: three layers, hierarchical magnitude

**Status: designed, not built (2026-12-02).** It replaces the folded three-group signature
(`provenance/wide_sig.rs`, `FoldParams::derive`) on the next re-ingest. The selection that reads
it is `docs/provenance_selection_v2.md`. The evidence is
`docs/results/provenance_attention_2026-12-02.md` (§2, §5.1–§5.6), and the learnings are
gathered in `docs/results/provenance_hit_maps_2026-12-01.md` §6.

## 1. Why

Today's signature keeps one bit a dim of `sign(Q)` for three groups: `[n − 2, 1, 1]` over the
capture layers. On Qwen4Exp that is the XOR fold of L3–L39, then L43, then L47. The raw-Q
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

| Level | Stored per token | Bits |
|---|---|---|
| token | `e_G`: the token's overall scale G (the RMS of all six head vectors), log₂ in 1/16 octave, 8-bit | 8 |
| layer | `e_l`: each layer's RMS relative to G, log₂ in 1/16 octave, 8-bit; 3 layers | 24 |
| dim group | `L_{l,g}`: one level bit per dim group, shared by the layer's two heads; 160 groups a layer | 480 |
| head | `s_{l,h,d}`: the sign of every dim of every head | 1,536 |
| **total** | | **2,048** |

**Every signature keeps its token.** The token id each signature was taken at is stored with it,
1:1, for every record that holds signatures: sections, turns, calibration windows and anything
distilled to provenance.
- Today a distilled record (a calibration) keeps its signatures and drops its tokens. A match
  then names a position whose text can no longer be read, so the questions a calibration asked
  and the words a lock ran along cannot be shown or checked.
- The ids cost 4 bytes a token (u32; the vocabulary needs 18 bits), against the signature's 256:
  about 1.6% more.
- A calibration keeps its signatures and its tokens only: no K/V. Distillation drops the K/V,
  never the tokens.

**Dim groups (per model, stored once).** Each layer's 256 dims form 160 groups:
- the 96 dims of largest mean |q| over the model's tokens get a group each;
- the other 160 are paired, so 96 + 64 = 160.

The grouping is a property of the model, computed once from captured Q and kept with the model's
calibration. A token stores only the 160 bits.

## 3. The formula

For token t, layer l, KV head h, dim d, with g(d) its group:

1. **Token scale:** G = RMS over all 3 × 2 × 256 values of q.
   `e_G = clamp(round(16·log₂ G) + 128, 0, 255)`.
2. **Layer scale:** r_l = S_l / G, where S_l is the layer's RMS.
   `e_l = clamp(round(16·log₂ r_l) + 128, 0, 255)`.
3. **Dim group level:** a_{l,g} = mean over (h, d ∈ g) of |q| ÷ mean over (h, d) of |q|;
   `L_{l,g} = [a_{l,g} ≥ τ]`, with τ = 1.5. Any τ from 1 to 2 measured alike (§5.5 of the
   results).
4. **Head sign:** `s_{l,h,d} = +1 if q ≥ 0 else −1`, as today.

**Reconstruction:** `q̂[l,h,d] = G · r_l · (1 + L_{l,g(d)}) · s_{l,h,d}`.

## 4. Scoring

Every reading is an **integer dot product per layer** on the int8 IMMA scan. Any float scale is
applied in the epilogue. How the readings make a selection is
`docs/provenance_selection_v2.md`.

- **The stored value per dim**, `s · (1 + L)`, lies in {−2, −1, +1, +2}. The gallery operand is
  unpacked from 2 bits a dim instead of 1, in the same once-per-chunk expansion, and the
  tensor-core work is unchanged.
- **The probe side is int8 at full resolution.** Only the gallery is stored. A live probe's Q
  (or K) is quantised to int8 with one scale per (token, layer). A stored probe is expanded to
  its {−2, −1, 1, 2} values.
- **One accumulator per layer.** The scan's group axis becomes the layer axis, so `acc_l` comes
  from the same pass with no change to the grid. Layers combine with the scorer's weights `w_l`,
  so L15 is not averaged down by L43/L47 (§5.3 of the results).
- **Against another signature (phase 1, the scan):**
  `acc_l = Σ_{h,d} q₈ · s · (1 + L)`, read **without the gallery token's scales**. Phase 1 reads
  shape, and the normaliser fights loudness (selection §4.2).
- **Against keys (phase 2, reverse attention):** the content's `q̂ = G · r_l · (1 + L) · s` against
  the question's int8 K, per head, with `G · r_l` applied per element. Here the content's
  magnitude is the query's temperature (selection §6).
- **Phase locks** read the per-pair phase-1 readings of the question window against a pool file's
  sections, in a lock epilogue of the same kernel (selection §5).

The b1 BMMA backend cannot carry level bits and is removed with the switch. The 3090, the 4090
Mobile and Blackwell all run the IMMA scan (selection §9.6).

## 5. Cost

- **Gallery:** about 870 MB for about 3.4 M content tokens, against 650 MB today (+33%),
  resident on the card. On disk it is about 4% of a token's stored K/V.
- **Tokens:** 4 bytes a token, on disk beside the signatures and not in the resident gallery: a
  match reads the text of the positions it names when it needs them.
- **Scan:** the same int8 GEMM, plus unpacking 2 bits a dim, plus three accumulators. On the
  scale measured (3.4 M tokens × 256 probe tokens, about 18 ms today) it stays the same order.
  - The kernel is already instruction-bound on unpacking, so that is where the extra cost lands.
  - Three accumulators raise the epilogue's register use. That is checked against occupancy
    when built.
- **Every machine runs it.** INT8 MMA needs sm_80, and the build ships sm_86, sm_89 and sm_120
  SASS, so the RTX 3090 runs the same IMMA scan as the others.

## 6. Migration

A version-2 signature is a different fold. Its record is stamped with its parameters, and a
scorer refuses a mismatch, as `FoldParams` refuses one today (`wide_sig.rs`). The switch is a
re-ingest: every section, turn and calibration is re-signed at seal, with its tokens kept. There
is no dual path: the old fold is removed with the switch.

## 7. To measure before it is built

Each is measurable in phase 2 with the captured raw Q (`provenance_gates layer-sweep`, forms),
at the same bit count:

1. **Level bits shared by the two heads, against per head.** Per-head levels were what was
   measured (two-level, §5.4 of the results).
2. **Static-importance grouping against plain pairs.** If the dims that dominate are the same
   from token to token, the per-model table does most of the level bits' work.
3. **Layer weights from r_l against equal votes.**
4. **The Q·Q scan with this format.** It needs content signed in version 2, the switch itself.
