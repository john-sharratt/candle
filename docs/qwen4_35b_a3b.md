# Qwen4-35B-A3B for the NPC cast

Qwen's first open-weight Qwen4 (released 2026-12-03, Apache 2.0) is the same
size class as the model `npcd` runs today — 35 B total, ~3 B active — and the
same architecture family as the `qwen4exp` port already in the tree
(Qwen3.8-Flash-Next). It is **not** a new architecture: its GGUF declares
`general.architecture = "qwen4exp"` and every metadata key
[`Qwen4ExpConfig::from_gguf_metadata`](../candle-transformers/src/models/qwen4exp/config.rs)
reads is present. It is the same engine at a smaller geometry, blocked only by
loader gaps that the newer upstream GGUF convention opened.

This doc is authoritative for that work. Where the code disagrees, the code is
wrong unless this doc is, and then this doc is fixed in the same change.

## The two models

Both are the **same conversion** (ggml-org's pipeline, arch `qwen4exp`), so
their tensor layout, PLE format and sidecars are identical. They relate the way
`npcd`'s current hybrid does, but more simply — there is one trunk here, not
two.

| Model | Repo | What it is |
|---|---|---|
| **Uncensored base** | [`OpenUncensored/Qwen4-35B-A3B-Uncensored`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) (+ `-GGUF`) | An abliteration of stock Qwen4-35B-A3B. Own GGUF repo: Q4_K_M 36 GB / Q6_K 51 GB / Q8_0 59 GB, plus `mmproj` and MTP sidecars (BF16 / Q4_K_M / Q8_0). |
| **StyleTune** | [`Gryphe/Qwen4-35B-A3B-StyleTune`](https://huggingface.co/Gryphe/Qwen4-35B-A3B-StyleTune); GGUFs via [`mradermacher`](https://huggingface.co/mradermacher/Qwen4-35B-A3B-StyleTune-GGUF) | The uncensored base with **only `output.weight` (lm_head) retrained** for prose. Same author and method as the 3.6 StyleTune. mradermacher's GGUF carries **no MTP sidecar**. |

StyleTune *is* the uncensored base plus a styled head. So the registration
reuses the current head-override mechanism, but only for the head:

- **`Qwen4_35B_A3B_Uncensored`** — the base GGUF, loaded straight. Keeps its MTP
  drafter sidecar.
- **`Qwen4_35B_A3B_StyleTune`** — the **uncensored base GGUF** as trunk, with
  StyleTune's `output.weight` swapped in (a `tensor_overrides` head read from
  StyleTune's GGUF), and the **base's** MTP sidecar folded in. This avoids a
  second 36 GB download and gives StyleTune the drafter its own GGUF lacks.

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
| PLE n-gram | 16 heads × **128**, ~160 M rows, **IQ4_NL**, injected at layer 2 (1-based `ple_layer_ids`) |
| MTP | 1 NextN layer, in a **sidecar GGUF** |
| rope | theta 1e7, sections [11, 11, 10], partial 0.25 |
| vocab / context | 248 320 / 1 048 576 |

Contrast with Flash-Next (48 layers, hidden 2560, hc low_rank 320, 512 experts
top-10, PLE 160-wide Q8_0) — only the numbers differ; the engine is the same.

## Loader gaps

All four apply to both models (same conversion). None is in the tree today — a
repo-wide search for the fused names finds nothing — because the loader predates
the upstream fusion that PR ggml-org/llama.cpp#33626 (merge `74e7f44`) made the
norm.

### 1. Fused weight pairs — split on load

The converter writes four weight pairs fused as `[a | b]` along the **output
dim**, in tuple order, with sizes from config (llama.cpp `create_merged`,
`src/models/qwen4exp.cpp`). Our loader reads the **un-fused** names.

| Fused tensor in file | Split into (first → second) | Where | Split point |
|---|---|---|---|
| `blk.N.attn_qkv_gate` {2048, 12288} | `attn_qkv` → `attn_gate` | GDN layers | qkv = (2·n_k_heads + n_v_heads)·head_dim = 8192; gate = n_v_heads·head_dim = 4096 |
| `blk.N.ssm_beta_alpha` {2048, 64} | `ssm_beta` → `ssm_alpha` | GDN layers | n_v_heads = 32 each |
| `blk.N.hc_attn_down_inject` {8192, 260} | `hc_attn_down` → `hc_attn_inject` | every layer | hc low_rank 256; inject = hc count 4 |
| `blk.N.hc_ffn_down_inject` {8192, 260} | `hc_ffn_down` → `hc_ffn_inject` | every layer | as above |

The fix mirrors `create_merged` exactly: **try the fused name and slice along
the output dim; else read the separate names.** This is genuine on-disk format
variance (the Flash-Next pin `unsloth/Qwen3.8-Flash-Next-GGUF@38bb39e` predates
the fusion and is un-fused), not a compat shim — upstream carries both too, so
no flag and no dual *behaviour*, just two spellings of one weight.

The two `hc_*_down_inject` tensors are nearly free: the loader already stacks
`down` over `inject`, so a fused tensor is used directly in that stacked layout.

### 2. PLE n-gram table — IQ4_NL, 128-wide

The published table is **IQ4_NL, 128 elements per row** (72 bytes: 4 blocks of
32 at 18 bytes). The device gather
([`ple_gather_dequant.cu`](../candle-kernels/src/simple/ple_gather_dequant.cu))
reads only **Q8_0, 160-wide** (170-byte records), and the loader gate
([`open_cached_ple`](../candle-transformers/src/models/qwen4exp/loader.rs)) and
`RECORD_ELEMS`/`RECORD_BYTES` pin that single geometry.

Decision: **teach the kernel IQ4_NL** rather than requant at prepare. The gather
kernel gains an IQ4_NL decode path (nibble → `kvalues_iq4nl[16]` codebook ×
block `d`), the record geometry becomes per-model (160-wide Q8_0 for Flash-Next,
128-wide IQ4_NL for Qwen4-35B), and the loader gate accepts either. The 170-byte
record and 160-element row stop being compile-time constants.

IQ4_NL is also a **first-class repackable weight format**, not only a gather
source. It gains a standalone device dequant (`run_dequantize_iq4nl`, kept off the
locked QTYPE tables exactly like MXFP4's), so a *weight*-tensor IQ4_NL repacks to
the same 4-bit KO twin every other 4-bit source does — `Q4_KO` in
`Int8Mode::Performance`, `Q5_KO` in `Precision` — through the banded
dequantize-then-`quantize_ko` route (`to_ko`, `repackable_to_ko`). The PLE table
stays on the gather path; the repack serves any IQ4_NL matmul weight so it reaches
the q8a128 int8 tensor-core kernel rather than a slow dequantize-and-requant
fallback. The decode is bit-identical to `BlockIq4Nl::to_float`, pinned by the
cuda_tests repack harness (functional + a warmed-median perf guard against Q4_K).

### 3. MTP drafter — a sidecar GGUF

The NextN head is a separate file (`mtp-…-*.gguf`), not `blk.{num_layers}` of
the main file. The loader must open main + MTP together and fold the head in as
`blk.{num_layers}` (as Flash-Next already assembles, `qwen38_flash_next.rs`).
Head tensors: `nextn_fc_embedding`/`nextn_fc_hidden` (→ one `eh_proj`),
`nextn_hc_head`, `enorm`, `hnorm`, `hc_head_norm`/`_up`/`_down`.

### 4. Vision tower

Include it (NPCs may consume images). The tower is an unmodified Qwen3-VL ViT
(27 layers, hidden 1152, patch 16, merge 2), with a Q8_0/F16 `mmproj`. Wire it
through `qwen_vision` as Flash-Next's `FLASH_NEXT_VISION` does.

## Build & test

On **WhiteWorld, off-cluster** (it is `npcd`'s machine): `/stop/motherd`, run a
standalone `motherd` on a scratch config (no `clusters`/`cluster_name`/
`group_key`, unused ports and data dirs) pointed at the Q4_K_M GGUF, smoke a
prompt, `/start/motherd`. Nothing replicates. Diff the oracle against llama.cpp
on the same prompt before trusting decode.

Footprint: Q4_K_M is 36 GB on disk, but ~11 GB of that is the IQ4_NL PLE table,
read only through the row cache (not resident). Resident is the dense block plus
the streaming expert working set — the same shape that fits a 35B-A3B on the
16 GB card. Measure on WW's 24 GB before claiming it fits.

## Order of work

1. Fused split (gap 1) — oracle loader, then engine loader. Unit-tested.
2. PLE IQ4_NL (gap 2) — loader gate + record geometry, then the kernel.
3. MTP sidecar (gap 3).
4. Vision (gap 4).
5. Register both models; add a 40-layer/35B config parse test.
6. WW standalone smoke + oracle/llama.cpp diff.
