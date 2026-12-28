# Qwen4-35B-A3B for the NPC cast

Qwen's first open-weight Qwen4 (released 2026-12-03, Apache 2.0) is the model
`npcd` runs (`npcd::MODEL`, the StyleTune preset) — 35 B total, ~3 B active —
and the same architecture family as the `qwen4exp` port of
Qwen3.8-Flash-Next. It is **not** a new architecture: its GGUF declares
`general.architecture = "qwen4exp"` and every metadata key
[`Qwen4ExpConfig::from_gguf_metadata`](../candle-transformers/src/models/qwen4exp/config.rs)
reads is present. It is the same engine at a smaller geometry; the loader gaps
that the newer upstream GGUF convention opened are closed as described below.

This doc is authoritative for that work. Where the code disagrees, the code is
wrong unless this doc is, and then this doc is fixed in the same change.

## The two models

Both are the **same conversion** (ggml-org's pipeline, arch `qwen4exp`), so
their tensor layout, PLE format and sidecars are identical. They relate the way
the halves of `npcd`'s Qwen3.6 hybrid do, but more simply — there is one trunk
here, not two.

| Model | Repo | What it is |
|---|---|---|
| **Uncensored base** | [`OpenUncensored/Qwen4-35B-A3B-Uncensored`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) (+ `-GGUF`) | An abliteration of stock Qwen4-35B-A3B. Own GGUF repo: Q4_K_M 36 GB / Q6_K 51 GB / Q8_0 59 GB, plus `mmproj` and MTP sidecars (BF16 / Q4_K_M / Q8_0). |
| **StyleTune** | [`Gryphe/Qwen4-35B-A3B-StyleTune`](https://huggingface.co/Gryphe/Qwen4-35B-A3B-StyleTune); GGUFs via [`mradermacher`](https://huggingface.co/mradermacher/Qwen4-35B-A3B-StyleTune-GGUF) | The uncensored base with **only `output.weight` (lm_head) retrained** for prose. Same author and method as the 3.6 StyleTune. mradermacher's GGUF carries **no MTP sidecar**. |

StyleTune *is* the uncensored base plus a styled head. So the registration
reuses the current head-override mechanism, but only for the head:

- **`Qwen4_35B_A3B_Uncensored`** — the base GGUF, packed by the routed build
  with its MTP sidecar folded in as the draft head (`ModelSpec::draft_head`).
- **`Qwen4_35B_A3B_StyleTune`** — the **uncensored base GGUF** as trunk, with
  StyleTune's `output.weight` swapped in (a `tensor_overrides` head read from
  StyleTune's GGUF), and the **base's** MTP sidecar folded in. The pack build
  fetches StyleTune's GGUF only to take that one tensor and releases it with
  the other sources, and the base's sidecar gives StyleTune the drafter its own
  GGUF lacks.

`test_qwen4_35b_styletune_forward` gates the graft. Greedy decoding cannot tell
the two presets apart: both read " Paris. The capital of Germany is Berlin. The
capital of" from "The capital of France is", because on a factual prompt the
shared trunk decides the argmax. So the gate also compares the prefill's logits
row with the base's, and a build that dropped the override reads the base's row
exactly.

The hybrid pattern earns its keep here only to graft the MTP-carrying base under
the styled head — not for the trunk, which is shared.

## Geometry (from the released GGUF metadata)

40 layers, 3:1 schedule (30 Gated-DeltaNet linear-attention, 10 full-attention
QSA), every layer MoE, hyper-connections in place of layer norms.

| | Value |
|---|---|
| hidden / hc streams / hc low_rank | 2048 / 4 / 256 |
| full-attention heads | 16 Q, 2 KV, head_dim 256 |
| GDN heads | 32 value, 16 key, head_dim 128 |
| experts | 256 routed, top-8, + 1 shared; expert ff 512 |
| QSA indexer | 4 heads × 128, top-k 2048, compress ratio 4 |
| PLE n-gram | 16 heads × **128**, ~160 M rows, **Q8_0** (136 bytes/row) in the pinned Uncensored Q8_0, Q5_0 (88 bytes/row) in its Q4_K_M, injected at layer 2 (1-based `ple_layer_ids`) |
| MTP | 1 NextN layer, in a **sidecar GGUF** |
| rope | theta 1e7, sections [11, 11, 10], partial 0.25 |
| vocab / context | 248 320 / 1 048 576 |

Contrast with Flash-Next (48 layers, hidden 2560, hc low_rank 320, 512 experts
top-10, PLE 160-wide Q8_0) — only the numbers differ; the engine is the same.

## Loader gaps

The gaps apply to both models (same conversion). They opened because the loader
predated the upstream fusion that PR ggml-org/llama.cpp#33626 (merge `74e7f44`)
made the norm; each section says how the tree closes its gap.

### 1. Fused weight pairs — split on load

The converter writes four weight pairs fused as `[a | b]` along the **output
dim**, in tuple order, with sizes from config (llama.cpp `create_merged`,
`src/models/qwen4exp.cpp`). The loader reads either spelling.

| Fused tensor in file | Split into (first → second) | Where | Split point |
|---|---|---|---|
| `blk.N.attn_qkv_gate` {2048, 12288} | `attn_qkv` → `attn_gate` | GDN layers | qkv = (2·n_k_heads + n_v_heads)·head_dim = 8192; gate = n_v_heads·head_dim = 4096 |
| `blk.N.ssm_beta_alpha` {2048, 64} | `ssm_beta` → `ssm_alpha` | GDN layers | n_v_heads = 32 each |
| `blk.N.hc_attn_down_inject` {8192, 260} | `hc_attn_down` → `hc_attn_inject` | every layer | hc low_rank 256; inject = hc count 4 |
| `blk.N.hc_ffn_down_inject` {8192, 260} | `hc_ffn_down` → `hc_ffn_inject` | every layer | as above |

It mirrors `create_merged` exactly: **try the fused name and slice along
the output dim; else read the separate names.** This is genuine on-disk format
variance (the Flash-Next pin `unsloth/Qwen3.8-Flash-Next-GGUF@38bb39e` predates
the fusion and is un-fused), not a compat shim — upstream carries both too, so
no flag and no dual *behaviour*, just two spellings of one weight.

The two `hc_*_down_inject` tensors are nearly free: the loader already stacks
`down` over `inject`, so a fused tensor is used directly in that stacked layout.

### 2. PLE n-gram table — per-format gather, 128-wide

The Uncensored Q8_0 table is **Q8_0, 128 elements per row** (136 bytes, ~22 GB),
and its Q4_K_M's is **Q5_0** at the same width (88 bytes:
4 blocks of 32 at 22 — f16 `d`, u32 high-bits, 16 low-nibble bytes), ~14 GB. The
device gather ([`ple_gather_dequant.cu`](../candle-kernels/src/simple/ple_gather_dequant.cu))
once read only **Q8_0, 160-wide** (170-byte records), and the loader gate
([`open_cached_ple`](../candle-transformers/src/models/qwen4exp/loader.rs)) and
`RECORD_ELEMS`/`RECORD_BYTES` pinned that single geometry.

Decision: **teach the kernel the on-disk format** rather than requant at prepare
(the table is read only through its row cache, never resident). The gather kernel
carries one decode path per format — Q8_0, and Q5_0 (low nibble | high bit − 16,
× `d`, mirroring ggml `dequantize_row_q5_0`) — the record geometry is per-model
(160-wide for Flash-Next, 128-wide for Qwen4-35B), and the
loader gate accepts either. Each kernel is pinned bit-for-bit against its CPU codec
in `ple_cache` tests.

The formats are the ones the fleet's files actually hold: a dtype census of every
GGUF in the local caches finds Q8_0 and Q5_0 PLE tables and no IQ4_NL anywhere, so
candle reads no IQ4_NL: a checkpoint that ships one fails at the GGUF read (file
code 20 is unknown), and that file is what the format is added against.

### 3. MTP drafter — a sidecar GGUF

The NextN head is a separate file
(`mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf`, same repo and revision as the
trunk), not `blk.{num_layers}` of the main file. The sidecar declares
`qwen4exp.block_count = 41` and `nextn_predict_layers = 1` and carries only
`blk.40.*` plus its own `token_embd`/`output`; the trunk declares 40 blocks and no
head. Its experts are stored like the trunk's (Q8_0), so they take the same slot
geometry.

`ModelSpec::draft_head` names the sidecar, and `pack_source::spec_request` hands
it to the pack build as the `mtp` source role. The build folds it in
([`model_pack/draft_head.rs`](../candle-transformers/src/models/model_pack/draft_head.rs)):
the trunk's block count is `block_count − nextn_predict_layers`, the head must be
the contiguous blocks that start where the trunk ends, and its count must match
the sidecar's declared `nextn_predict_layers` — any other shape is refused. The
pack then declares `block_count = 41`, `nextn_predict_layers = 1`. In the routed
build ([`routed_build.rs`](../candle-transformers/src/models/model_pack/routed_build.rs))
the head's experts are written into the expert section as layer 40, after the
trunk's 40, from the sidecar's own mapping; every other head tensor goes into the
dense composition. The qwen35 build uses the same fold. The engine loads the head
as block `num_layers` and drafts from it.

The builder refuses a `draft_head` on an architecture that drafts from no head, and
an override of a spec's repo drops the head (it belongs to the repo it names).

### 4. Vision tower

Included (NPCs may consume images). The tower is an unmodified Qwen3-VL ViT
(27 layers, hidden 1152, patch 16, merge 2). Its pinned pack is
`QWEN4_35B_VISION` (`candle-conversation/src/models/qwen4.rs`), built from the
repo's BF16 `mmproj` and read through `qwen_vision`, as Flash-Next's
`FLASH_NEXT_VISION` is.

### 5. The Q8_0 checkpoint, and each card's expert width

Both presets are packed from the **Q8_0** files: the trunk, its draft head and
StyleTune's head. The dense weights are read as stored, and only the routed
experts are repacked, to the width the card holds
(`models::expert_twins::qwen4_35b_expert_twins`):

| Card | gate / up / down | A slot | All 10,496 experts |
|---|---|---|---|
| 64 GiB and up | `Q8_KO` / `Q8_KO` / `Q8_KO` | 3.24 MB | 34 GB, every one on the card |
| under 64 GiB | `Q5_KO` / `Q5_KO` / `Q6_KO` | 2.20 MB | 23 GB, streamed |

A narrower width is one rounding of the Q8_0 weights. Packed from the Q4_K_M
file, the same 5-bit slot held 4-bit weights rounded a second time: the bytes of
one width and the precision of the other. The formats are part of the pack's
file name (`….precision.q5q5q6.pack.gguf`), so a pack at another width is
another pack.

| Tensor | Stored | Read through |
|---|---|---|
| `token_embd` | Q8_0 (515 MiB) | the embed gather kernel (`embed_gather_dequant.cu`), pinned bit for bit against the ordinary dequantize |
| `output` | Q8_0 | its KO twin |
| `attn_qkv_gate` / `ssm_beta_alpha` | Q8_0 / BF16 | split per §1, then stacked per format |
| `attn_q`, `attn_k`, `attn_v` | Q8_0 | stacked |
| routed experts | Q8_0 | the expert section, at the card's width |

**A substrate the Q4_K_M model wrote opens under this one, and none is written
again** (`docs/shared_model_host.md` §4.1): the Q8_0 files are named as
conversions of the Q4_K_M ones (`models/identity/conversions.rs`), so the weights
and trunk digests are the ones every substrate records, and a prompt goes on
naming the model `Qwen4-35B-A3B-Uncensored-Q4_K_M`. A member on either width
joins the same cluster. K/V sealed under the Q4_K_M weights is read as it is, and
takes the wider weights' precision when it is next sealed. It is a wider step than
Flash-Next's rungs, which share a Q8_0 trunk and differ in their experts alone:
here the attention projections move from 4 and 6 bits to 8 too.

A projection group whose members are stored at different formats cannot be one
stacked matrix of one dtype. `stacked_proj::same_format_runs` splits the group
into its runs of a single format, and each run is stacked and dispatched as its
own KO matmul; a group stored at one format (Flash-Next's) is still one run, one
launch.

### 6. Tokenizer

The release's native tokenizer is tiktoken. Its `tokenizers` form is published
beside it at `tokenizer-compat/tokenizer.json`, and the spec names that file
(`ModelSpec::tokenizer_file`, carried through the pack request to the build,
which embeds that file's contents). The path itself is not recorded in the
pack: a preset fixes one file per pinned `(repo, rev)`, and a pack is judged
against that pair.
`the_tokenizer_is_the_checkpoints_vocabulary` pins it against the GGUF's own
`tokenizer.ggml.tokens`: 248 077 ids, every one naming the same string in the
checkpoint's 248 320-entry table (the 243 past it are padding and never emitted).

### 7. Its own measurements: KV row and draft sweep

The architecture is Flash-Next's, but a C10 edge and a draft ceiling are
properties of a checkpoint's weights. The engine reads which release it loaded
from its geometry (`qwen4exp::release`, refusing a geometry no release has) and
looks both up by it.

- **KV row** — `QWEN4_35B_KV_FACTORS` (k 1.8 / v 2.5), bracketed on the
  C-ladder gate on the RTX 3090 at Precision; the bracket is in the constant's
  doc. At the row C5, the level zend runs, is 4.07× and C10 6.68×.
- **Draft sweep** — `models::qwen4_35b_sweep`, from `qwen4exp::tests_sweep`:
  ceiling 3 at width 1 and 2 from 2 through 32, 1.6–1.9× plain throughout, with
  its own `TOKEN_COST` (0.19). One card is swept; every card reads its row until
  another's is recorded beside it.

### 8. The hyper-connection pre-mix at decode width, in one launch

Every block runs two pre-mixes (attention and FFN), and the head runs one more:
81 a step. Each is the grouped norm, the stacked low-rank `down` (Q8_KO
[288, 8192]), the SiLU'd `up` (Q8_KO [8192, 256]) and the stream collapse.
The separate chain is four launches. Each launch boundary is a grid-wide
dependency, and at decode width the chain cost ~40 µs a module against 4.6 MB
of weights the 3090 streams in ~5.5 µs. With the weights already folded at
load (the KO twins, the folded gate), the remaining cost was the dependency
chain itself, so the fix is a kernel, not a repack.

`hc_premix.cuh` (driven from `qwen4exp/hyper/premix.rs`) runs the four as
phases of one cooperative grid, joined by counters in global memory. There are
36 DOWN blocks (an 8-row tile of `down` each) and 32 UP blocks (64 mix columns
each), 68 blocks on 82 SMs, one block an SM. The UP blocks run the norm first.
At few rows each norm row is replicated over up to four half-blocks, so its
serial quantize is split. The DOWN blocks then fold their K tiles, and the UP
blocks quantize `silu(proj)`, run the gate MMAs and collapse the streams. The
output is the chain's bit for bit: the same reduction tree, the same per-tile
fold order, the same quantizer. `the_fused_premix_is_the_chain_bit_for_bit`
pins it. `hc_mix` takes the fused launch for 1–16 rows whenever `fits`
approves the geometry on the device at module build, and runs the chain
otherwise.

What the micro-harness (`gr_hyper_bench premix [iters] [widths]`,
`hyper/bench_premix.rs`) found, on the RTX 3090:

- **Weights straight into MMA registers.** The Q8_KO k1024 chunk is lane-major,
  so a lane's B fragments and row scales are three plain loads. No weight byte
  goes through shared memory.
- **LDG, not cp.async.** An SM keeps about half as many cp.async bytes in flight
  as LDG.128 bytes: ~7 GB/s an SM against ~12. A DOWN block's 67 KB share
  landed in ~9–10 µs by cp.async and ~5.5 µs by LDG. `prefetch.global.L2` made
  it slower.
- **Order the DRAM queue by the critical path.** The DOWN weights go out at
  entry. The UP weights go out after the UP blocks' norm work, because issued
  at entry they delay the norm's loads and the down weights, which the critical
  path waits on.
- **Load the latency-bound parts ahead.** The activation fragments of a whole
  batch run ahead of the down MMAs. The mix's `x` and gain are loaded before
  the wait on `down`. Every SiLU tile of a warp is requested before the first
  is quantized.

| rows | chain µs | fused µs | speedup |
|---:|---:|---:|---:|
| 1 | 40.6 | 19.2 | 2.12× |
| 2 | 42.4 | 20.0 | 2.12× |
| 4 | 43.6 | 21.1 | 2.07× |
| 8 | 42.2 | 25.4 | 1.66× |
| 12 | 51.1 | 30.9 | 1.65× |
| 16 | 54.3 | 34.3 | 1.58× |

Plain decode (`tests_profile::profile_plain_decode_device` without profiling,
StoryRewrite, warm-up row excluded, 3090), against the chain:

| config | chain: step / t/s | fused: step / t/s |
|---|---|---|
| BF16 ×1 | 10.2 ms / 98.3 | 9.4 ms / 106.4 |
| BF16 ×8 | 16.0 ms / 497.8 | 15.2 ms / 524.7 |
| C5 ×8 | 15.8 ms / 502.0 | 15.2 ms / 521.9 |

At one row the remaining ~19 µs is the dependency chain, not bandwidth. The
norm takes ~4 µs. The down loop and its store take ~3–4 µs once the norm
lands. The up tail (SiLU-quantize, gate MMAs, mix and emit) takes ~5 µs. The
counter hops between them account for the rest. These figures come from
`clock64` stamps in the kernel, because Nsight Compute needs GPU
performance-counter access (`ERR_NVGPUCTRPERM` without it: "allow access to the
GPU performance counters to all users" in the NVIDIA control panel, or an
elevated run).

## Build & test

On **WhiteWorld, off-cluster** (it is `npcd`'s machine): `/stop/motherd`, run a
standalone `motherd` on a scratch config (no `clusters`/`cluster_name`/
`group_key`, unused ports and data dirs), smoke a
prompt, `/start/motherd`. Nothing replicates. Diff the oracle against llama.cpp
on the same prompt before trusting decode.

Footprint: Q8_0 is 59 GB on disk, but ~22 GB of that is the PLE table
(160 M rows × 136 bytes), never on the card. It is read through the row cache,
a twelfth of host RAM (`qwen4exp::ple_cache_size`); on a machine whose eighth
holds the whole table — BlackWorld's 186 GiB — the table is held in RAM by row
instead (`qwen4exp::ple_resident`), read in one sequential pass from the moment
it opens, so after a restart no step waits on a row for longer than that pass
takes rather than until the traffic has warmed a cache. A prompt's rows are copied out of
it by the step's own threads (`candle::step_pool`), as is all the host work the forward's
thread splits: over rayon's global pool that copy waited behind whatever else the process
had split there, and with 32 conversations opening at once one gather stood for 6.3 s
where it takes 17 ms (BlackWorld, 2026-12-28). Resident
is the dense block plus the streaming expert working set — the same shape that
fits a 35B-A3B on the 16 GB card. Greedy continuation of "The capital of France
is" on WW's 24 GB (RTX 3090) → " Paris. The capital of Germany is Berlin. The
capital of", pinned token for token by `test_qwen4_35b_config_and_forward`.

**The pack lives on NVMe.** Unlike a model whose pack is read once at load, this
one is read during decode: a PLE row the cache does not hold is read from the
pack on the step that needs it, and every drafted token forms n-grams the text
never had. On WW's HDD (`E:\cold`) those reads were random seeks inside the
step — a cold StoryRewrite at draft budget 2 ran 62.7 t/s against 180.6 t/s for
the same run warm (`qwen4exp::tests_profile`, 2026-12-12), the difference all in
the layer-2 DeltaNet span the PLE injects at. The pack cache's per-repo folder for
this model therefore points at the NVMe volume (`D:\cold\zend\models` on WW, and
on BlackWorld `D:\zend-models`, its striped pair, by a junction: the system
drive answered scattered reads at ~6k a second against the pair's ~25k,
`direct_io_bench::pack_scattered_sector_reads`, 2026-12-22).

## Order of work

1. Fused split (gap 1) — oracle loader, then engine loader. Unit-tested.
2. PLE gather (gap 2) — loader gate + record geometry, then a kernel decode path
   per on-disk format (Q8_0 and Q5_0).
3. MTP sidecar (gap 3) — folded into the pack by the routed build.
4. Vision (gap 4).
5. Register both models; add a 40-layer/35B config parse test.
6. Its own KV row and draft sweep (§7).
7. WW standalone smoke + oracle/llama.cpp diff.
