# Calibration review, 2026-12-04 (BlackWorld)

Every `code_reading` calibration in BlackWorld's substrate was read back and checked: which question
sets are failed or bad, of what kind, and why. The list itself is `flagged.txt` beside this file;
the counts are `summary.json`.

## 1. How it was read

`GET /v1/substrate/zend/calibrations` (`zend/src/calibrate/review.rs`) reads back every calibration's
subject, unit and questions, and every unit's recorded failures. Each set is checked two ways:

- **On its face** — `empty`, `few` (under 3 questions), `repeated`, `not_a_question`, `refusal`
  (wording a draft writes when it does not see its file), `unarchived`.
- **Against its sealed text** (`zend/src/calibrate/grounding.rs`) — every name a question puts in
  backticks, reduced to the identifier a text would spell (`Tensor::zeros()` → `zeros`), is looked
  for in the set's own section and in its whole file. A set is **`invented`** when under half its
  names are anywhere in the file, and **`elsewhere`** when they are the file's but under half are in
  its own section. Sets of fewer than three names are not judged.

`?format=text&flagged=true` writes a block per flagged set — heading
`## {timeline} {subject} {unit} [{flags}] names={n} section={s} file={f}`, then its questions — and,
at the end, every unit whose draft failed (`# failures`, with its tries). That is `flagged.txt`.

## 2. The numbers

15,645 calibrations of 8,621 files, 185,705 questions (`summary.json`). 3,919 sets of 2,311 files
are flagged:

| Flags | Sets |
|---|---:|
| invented | 2,859 |
| elsewhere | 736 |
| refusal | 278 |
| refusal + invented | 30 |
| few | 9 |
| refusal + elsewhere | 4 |
| unarchived | 2 |
| few + refusal | 1 |

1,488 units hold a failure record (no calibration, or one kept on its last try); 35 have used every
try. By repository: `candle/` 3,358 flagged sets, `battle-cities/` 561.

**By section position — the finding:**

| A file's… | Sets grounded | `invented` | `elsewhere` |
|---|---:|---:|---:|
| first section (`#1-N`) | 8,621 | 15 (0.2%) | 0 |
| later sections | 7,024 | 2,874 (40.9%) | 740 (10.5%) |

A file's first section is calibrated soundly; a later section's draft writes about names its
section does not hold four times in ten.

## 3. The categories

From a sampled reading of about 450 flagged blocks (shares are estimates from the sample):

| Code | What the draft wrote | Flags | Share |
|---|---|---|---|
| G — library invention | Names plausible for the library the path suggests, absent from the file | invented | ~40% of flagged |
| T — template sets | A few templates ("what does X do / where is X / what calls X") with the symbol swapped | invented, elsewhere | ~35% (overlaps G, N) |
| N — neighbour section | Real names of the file, from another of its sections | elsewhere | 19% (736 of 3,919) |
| W — wrong repository or file | Questions about a file of another repository | invented | ~5% |
| D — runaway | A name grown by one suffix per question | invented | <1% |
| R — true refusal | "I can't find the file … in the knowledge base" | few, refusal | ~0.3% |

Examples, verbatim:

- G — `candle-core/src/metal_backend/mod.rs#1634-1803`: "What does `MPSGraphTensorData` represent in
  the `MetalBackend` struct?"; `candle-core/src/quantized/avx.rs#167-350` (8 names, 3 in the file):
  "Where is `QDataType` defined?"; `battle-cities/crates/client/src/clouds/mod.rs#414-601`, a sky
  renderer: "What does the `CloudProvider` trait require implementors to provide?"
- T — `candle-core/src/quantized/cuda/dense_matmul.rs#194-389`: `Gemm` asked six ways.
- N — `battle-cities/crates/dmo/src/model/game_time.rs#431-665` (9 names, 4 in the section): "What
  does `GameTime::new()` do?"
- W — `battle-cities/crates/art-tone/src/main.rs#199-218`: every question about
  `candle/examples/gpt2/main.rs`.
- D — `metal_backend/mod.rs#1984-2176`: "What does
  `MetalBackend::new_with_device_options_and_metadata_and_metal_and_metal` return?"
- R — `candle-core/src/quantized/k_quants/q0_v_tables/curve_picks.rs#969-1128`: "I can't find the
  file … in the knowledge base".

Failures (`# failures` in `flagged.txt`) come in whole files — every section of
`candle/agent/src/jobs.rs`, of `battle-cities/crates/dmo/src/assets/item.rs` — long, many-section
files.

## 4. What the flags get wrong

- **`refusal` is mostly noise.** "When would I need to modify `x`?" matches "i need to"; questions
  quoting a real error ("Alliance does not exist in the world directory") match "does not exist";
  `file_read` is a real tool name in this repository. Of the 313 `refusal` sets, the sample found
  one true refusal. Its wording list wants the refusal's own phrases ("I can't find the file", "in
  the knowledge base", "I need to read/look at") rather than fragments a good question contains.
- **Tiny sections** (9–13 lines) can be `invented` by a single wrong name; their sets are short.
- **Documents** ask conceptual questions with few backticked names, which grounding cannot grade.
- `unarchived` marked two uncommitted-but-sound sets.

## 5. Why

The draft of section *k* is pinned to that section alone (`calibrate::run::draft`,
`FilesPin::Only(vec![section])`), but section *k*'s K/V was sealed as the continuation of sections
1…*k*−1 (`conversation/member_seal.rs`: each member behind the members before it). Placed without
them, the model does not read it: it writes from the path and from what the library it expects
would hold (G, T), from what it knows of the file's other sections (N), or from the prompt's other
context (W). A first section, sealed behind its lead alone, is read — 0.2% invented.

The other observed failure — a first section the model does not read at all, `zend-vfs/src/read/mod.rs`
— is the sealed-K/V reading gap (`docs/results/provenance_hit_maps_2026-12-01.md`, the §9.12 work):
on `sealed-fresh` over the same 52,724-token prompt the fresh prefill reads the file and the stored
members do not; resealed behind the prompt's own prefix (`reseal: prompt`) it reads, resealed as the
ingest seals it today (`reseal: lead`, behind its root and folder listings, 615 tokens) it does not.
A reseal by the ingest therefore reproduces it, as it reproduces the later-section failures: neither
is a stale member.

## 6. The pilot reseal

`POST /v1/substrate/zend/files/reseal` retired six listed files — 37 member streams, their 37
calibrations and 27 failure counts — for the ingest to seal and calibrate them again:
`zend-vfs/src/{read/mod.rs, runner.rs, sandbox/process.rs}` (first sections the model did not read)
and `candle-core/src/{metal_backend/mod.rs, cuda_backend/single_operand.rs,
cuda_backend/graph/tests/tests_capture.rs}` (later sections invented).

Result: pending — the sets their recalibration wrote are compared with the ones above when it ends.

## 7. Framing the draft — the fix, measured

`POST /v1/substrate/zend/calibrations/probe` (`zend/src/calibrate/draft_probe.rs`) drafts a section as
production does under another framing (`calibrate/framing.rs`) and grounds what it wrote, sealing
nothing. Ten later sections the review flagged, production's framing against **led** — the
listings the file is sealed behind, then its sections 1…*k* — with the file named by its workspace
path and the message opened by "Ask only about lines *a*–*b* of `<file>`" (names in section / in
file / asked):

| Unit | Production | Led, workspace path, focus |
|---|---|---|
| `candle-conversation/src/projection/project/emit.rs` §1 | 1 / 1 / 8 | 9 / 10 / 10 |
| `emit.rs` §2 | 2 / 2 / 3 | 6 / 8 / 8 |
| `projection/project/pipeline/sink.rs` §3 | 1 / 5 / 9 | 7 / 9 / 9 |
| `sink.rs` §5 | 1 / 1 / 1 | 2 / 6 / 6 |
| `sink.rs` §7 | 2 / 2 / 4 | 16 / 18 / 18 |
| `projection/resolver/log_reconstruct.rs` §2 | 3 / 3 / 7 | 8 / 13 / 13 |
| `battle-cities/crates/client/src/clouds/mod.rs` §1 | 4 / 5 / 6 | 16 / 19 / 19 |
| `clouds/mod.rs` §2 | 4 / 4 / 4 | 8 / 16 / 16 |
| `candle-core/src/quantized/avx.rs` §1 | 1 / 3 / 8 | 1 / 12 / 12 |
| `battle-cities/crates/dmo/src/model/game_time.rs` §3 | 3 / 4 / 5 | 4 / 5 / 5 |
| **All** | **22 / 30 / 55** | **77 / 116 / 116** |

Every name the led drafts asked about is in the file (116 of 116, against 30 of 55), and two in three
are in the section itself (against two in five), from twice as many names. `avx.rs` §3 shows the
difference in the words: production asked about `QMatMulBf16Fused`, `QUnembed` and `gemm_metal`,
none in the file; led asked what `vec_dot_q5k_q8k` uses to accumulate the minimum values and what
breaks in `vec_dot_q4k_q8k` if `get_scale_shuffle` changes — the section's own k-quant products.

Shown alone with the same naming and focus, a draft still guesses (`avx.rs` §3: 1 / 1 / 5): the
context is the fix, the naming steers it. Where it still leans on the sections before it (`avx.rs`
§1, `sink.rs` §5) the questions are about real names of the file asked of the wrong section — a
vote for a neighbour, not for nothing.
