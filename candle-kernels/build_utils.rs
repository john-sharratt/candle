// Shared utilities for CUDA kernel compilation, caching, and archive management.
// Used by both build.rs (cargo build script) and kernel_tool (CLI binary).
//
// This file is consumed via include!() — it is NOT a crate module.
// Both consumers must have anyhow, flate2, sha2 in their dependency graph.

use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

// ============================================================================
// Kernel lists
// ============================================================================

// Simple CUDA kernels: basic operations, indexed operations, and simple transformations
// NOTE: Only include properly formed dispatcher files that use <<<...>>> kernel launch syntax.
// (`src/simple/quantized_dispatcher.cu` — the seal-time quantize/select
// kernels — compiles in its own group under the bit-exact mirror contract
// flags; see the `quantize_dispatch` group below.)
const SIMPLE_KERNELS: [&str; 75] = [
    "src/api.cu", // FFI wrapper functions for all simple kernels
    "src/simple/nvtx.cu",
    "src/simple/tensor_assert.cu",
    "src/simple/corpus_gather.cu",
    // Kernel implementations
    "src/simple/add_at_indices.cu",
    "src/simple/router_topk.cu",
    "src/simple/gather_r16_kv.cu",
    "src/simple/gather_rows.cu",
    "src/simple/embed_gather_dequant.cu",
    "src/simple/image_rope_rows.cu",
    "src/simple/prov_sig_layer.cu",
    "src/simple/prov_probe_rows.cu",
    "src/simple/kv_migrate.cu",
    "src/simple/warm_lift.cu",
    "src/simple/fletcher32.cu",
    "src/simple/handoff_ping.cu",
    "src/simple/moe_bucketize.cu",
    "src/simple/moe_cpu_export.cu",
    "src/simple/sinkhorn.cu",
    "src/simple/w4a16_repack.cu",
    "src/simple/ple_gather_dequant.cu",
    "src/simple/ple_fused.cu",
    "src/simple/qsa_score_paged.cu",
    "src/simple/qsa_topk.cu",
    "src/simple/qsa_hits.cu",
    "src/simple/qsa_shadow.cu",
    "src/simple/qsa_index_append.cu",
    "src/simple/qsa_page_place.cu",
    "src/simple/qsa_rope_rows.cu",
    "src/simple/gr_hyper.cu",
    "src/simple/hyper_mhc.cu",
    "src/simple/compressor_pool.cu",
    "src/simple/indexer_score.cu",
    "src/simple/rows_scatter.cu",
    "src/simple/launch_error.cu",
    "src/simple/f32_rows_matmul.cu",
    "src/simple/kv_hash.cu",
    "src/simple/kv_record_fill.cu",
    "src/simple/kv_gap_claim.cu",
    "src/simple/comp_idx.cu",
    "src/simple/bdp.cu",
    "src/simple/moe_scatter.cu",
    "src/simple/moe_shared_residual.cu",
    "src/simple/affine.cu",
    "src/simple/binary.cu",
    "src/simple/cast.cu",
    "src/simple/cast_dispatcher.cu",
    "src/simple/conv.cu",
    "src/simple/div_at_indices.cu",
    "src/simple/fast_exp.cu",
    "src/simple/fill.cu",
    "src/simple/indexing.cu",
    "src/simple/mul_at_indices.cu",
    "src/simple/multinomial.cu",
    "src/simple/quantized.cu",
    "src/simple/reduce.cu",
    "src/simple/repeat_penalty.cu",
    "src/simple/sort.cu",
    "src/simple/sub_at_indices.cu",
    "src/simple/sub_at_indices_with_values.cu",
    "src/simple/ternary.cu",
    "src/simple/unary.cu",
    "src/simple/fused_silu_mul.cu",
    // Properly formed dispatcher files with <<<...>>> kernel launch syntax
    "src/simple/affine_dispatcher.cu",
    "src/simple/conv_dispatcher.cu",
    "src/simple/fill_dispatcher.cu",
    "src/simple/multinomial_dispatcher.cu",
    "src/simple/reduce_dispatcher.cu",
    "src/simple/repeat_penalty_dispatcher.cu",
    "src/simple/scatter_op_dispatcher.cu",
    "src/simple/sort_dispatcher.cu",
    // Quantized batched matmul dispatcher
    "src/quantized/dispatcher.cu",
    // Weight repacking for GEMX format
    "src/quantized/repack_gemx.cu",
    // Dequantize repacked tensors (for debugging)
    "src/quantized/dequantize.cu",
    // GPU-side quantize kernels (for KV cache quantization)
    "src/quantize/quantize_kernels.cu",
    // Note: GEMX kernels are in impl/q4_0_f16.cu, q4_0_bf16.cu, q4_k_f16.cu, q4_k_bf16.cu
];

// Quantized kernel instantiations (14 loaders × 3 Y_types: F16, BF16, F32)
const QUANTIZED_KERNELS: [&str; 47] = [
    "src/quantized/impl/qkv_segmented_f32.cu",
    "src/quantized/impl/hc_premix_f32.cu",
    "src/quantized/impl/q2_K_f16.cu",
    "src/quantized/impl/q2_K_bf16.cu",
    "src/quantized/impl/q2_K_f32.cu",
    "src/quantized/impl/q3_k_f16.cu",
    "src/quantized/impl/q3_k_bf16.cu",
    "src/quantized/impl/q3_k_f32.cu",
    "src/quantized/impl/q4_0_f16.cu",
    "src/quantized/impl/q4_0_bf16.cu",
    "src/quantized/impl/q4_0_f32.cu",
    "src/quantized/impl/q4_1_f16.cu",
    "src/quantized/impl/q4_1_bf16.cu",
    "src/quantized/impl/q4_1_f32.cu",
    "src/quantized/impl/q4_k_f16.cu",
    "src/quantized/impl/q4_k_bf16.cu",
    "src/quantized/impl/q4_k_f32.cu",
    "src/quantized/impl/q5_0_f16.cu",
    "src/quantized/impl/q5_0_bf16.cu",
    "src/quantized/impl/q5_0_f32.cu",
    "src/quantized/impl/q5_1_f16.cu",
    "src/quantized/impl/q5_1_bf16.cu",
    "src/quantized/impl/q5_1_f32.cu",
    "src/quantized/impl/q5_k_f16.cu",
    "src/quantized/impl/q5_k_bf16.cu",
    "src/quantized/impl/q5_k_f32.cu",
    "src/quantized/impl/q6_k_f16.cu",
    "src/quantized/impl/q6_k_bf16.cu",
    "src/quantized/impl/q6_k_f32.cu",
    "src/quantized/impl/q8_0_f16.cu",
    "src/quantized/impl/q8_0_bf16.cu",
    "src/quantized/impl/q8_0_f32.cu",
    "src/quantized/impl/q8_1_f16.cu",
    "src/quantized/impl/q8_1_bf16.cu",
    "src/quantized/impl/q8_1_f32.cu",
    "src/quantized/impl/q8_k_f16.cu",
    "src/quantized/impl/q8_k_bf16.cu",
    "src/quantized/impl/q8_k_f32.cu",
    "src/quantized/impl/mxfp4_f32.cu",
    "src/quantized/impl/q2_ko_f32.cu",
    "src/quantized/impl/q3_ko_f32.cu",
    "src/quantized/impl/q_awq_f16.cu",
    "src/quantized/impl/q_awq_bf16.cu",
    "src/quantized/impl/q_awq_f32.cu",
    "src/quantized/impl/q_awq_g64_f16.cu",
    "src/quantized/impl/q_awq_g64_bf16.cu",
    "src/quantized/impl/q_awq_g64_f32.cu",
];

// Flash-attention kernels: 12 total
const FLASH_KERNELS: [&str; 25] = [
    // Batched sampling (1 api + 4 variants), its count-table stamp, the
    // many-blocks-a-row greedy pick, and the allow-list rows
    "src/sampling/batched_sampling_api.cu",
    "src/sampling/batched_sampling_f32.cu",
    "src/sampling/batched_sampling_f16.cu",
    "src/sampling/batched_sampling_bf16.cu",
    "src/sampling/batched_sampling_fp8_e4m3.cu",
    "src/sampling/count_table.cu",
    "src/sampling/argmax_rows.cu",
    "src/sampling/allow_list.cu",
    // Paged decode: a thin per-dtype dispatcher, plus one TU per head dim.
    //
    // Separate files because nvcc compiles a translation unit serially and each
    // head dim expands to a whole dispatch tree — naming them all from one file
    // made it a ten-minute job by itself while the parallel slots below sat
    // idle. See `paged_decode_hd_bf16.cuh`.
    // The host-installed allocator every launcher's grow-only scratch uses.
    "src/paged-decode/kernel_scratch.cu",
    "src/paged-decode/paged_decode_api_fp16.cu",
    "src/paged-decode/paged_decode_api_bf16.cu",
    "src/paged-decode/paged_decode_bf16_hd64.cu",
    "src/paged-decode/paged_decode_bf16_hd128.cu",
    "src/paged-decode/paged_decode_bf16_hd256.cu",
    "src/paged-decode/paged_decode_fp16_hd64.cu",
    "src/paged-decode/paged_decode_fp16_hd128.cu",
    "src/paged-decode/paged_decode_fp16_hd256.cu",
    // INT8 prefix-attention prefill (1 api dispatcher + fp16, bf16)
    "src/paged-prefill/paged_prefill_int8_api.cu",
    "src/paged-prefill/paged_prefill_int8_fp16.cu",
    "src/paged-prefill/paged_prefill_int8_bf16.cu",
    // Paged glue: reprojection glue forward (decode-derivative; fp16, bf16)
    "src/paged-glue/paged_glue_api_fp16.cu",
    "src/paged-glue/paged_glue_api_bf16.cu",
    // Paged latent attention: single-latent K≡V window + compressed top-k
    "src/paged-latent/paged_latent_api_bf16.cu",
    // Gated DeltaNet (Qwen3.5/3.8 hybrid layers): one F32 entry TU over the
    // decode-step/conv-step and fused-prefill-scan kernel headers
    "src/delta-net/delta_net_api_f32.cu",
    // Dense int8 attention for diffusion transformers: unmasked, unpaged,
    // per-row scales — see the file header for why none of the paged kernels fit
    "src/dit-attn/dit_attn_int8.cu",
];

/// The version-2 provenance kernels (INT8 tensor cores, sm_80+ incl.
/// Blackwell): the paged scan, its per-head passes, the fused phase-lock
/// score, and the dedup codebook's naming. All compile with the sampling args
/// (fast-math): the scan result is a relevance ranking, the lock score spells
/// every rounding it must share with its CPU reference, and the naming is
/// integer popcounts.
const PROVENANCE_KERNELS: [&str; 5] = [
    "src/provenance/bdp_v2.cu",
    "src/provenance/bdp_v2_heads.cu",
    "src/provenance/prov_dedup_codes.cu",
    "src/provenance/prov_forward_q2k.cu",
    "src/provenance/prov_lock_score.cu",
];

// ============================================================================
// Archive group definition and construction
// ============================================================================

/// The GPU architectures every kernel is compiled for — the whole fleet.
///
/// Ampere (sm_86, RTX 3090), Ada (sm_89, RTX 4090 Mobile) and Blackwell
/// (sm_120, RTX PRO 5000 and the ordered 5090s). All three, always, because the
/// framework has to work on all three and none of them is "the" target — so the
/// list is the fleet, not whichever card the build happened to run on, and an
/// archive built anywhere runs everywhere.
///
/// **This is the single source of truth.** It generates the `-gencode` flags
/// below *and* the `BUILT_ARCHES` constant the runtime check reads, so the two
/// cannot disagree about what was actually built. A new card is one entry here.
///
/// **An omission does not fail loudly — it returns zeros.** Because
/// `code=sm_NN` emits SASS and no PTX, a card outside this list has no image to
/// load and no JIT to fall back on. Every launch fails with
/// `cudaErrorNoKernelImageForDevice`, and the launchers return `void`, so the
/// error is never seen: the caller reads back the `alloc_zeros` buffer it
/// passed in, and the whole KV data path — writes, migration, quantization,
/// format selection — quietly produces zero. That reads as a numerical bug
/// anywhere but here. sm_86 was missing once and cost 17 red tests in
/// `candle-nn` and 5 in `candle-conversation`, not one of which named a kernel.
/// `CudaDevice::validate_compute_capability` now refuses such a card at device
/// creation instead.
const KERNEL_ARCHES: [u32; 3] = [86, 89, 120];

/// An archive group: a set of kernels compiled with the same flags, linked into one .a
struct ArchiveGroup {
    name: String,
    kernels: Vec<String>,
    compile_args: Vec<String>,
    include_dirs: Vec<String>,
}

/// Build all archive group definitions. `is_msvc` adds the MSVC-specific flags.
fn build_archive_groups(is_msvc: bool) -> Vec<ArchiveGroup> {
    // Base build arguments
    let mut base_args = vec![
        "-std=c++17".to_string(),
        "-O3".to_string(),
        "-U__CUDA_NO_HALF_OPERATORS__".to_string(),
        "-U__CUDA_NO_HALF_CONVERSIONS__".to_string(),
        "-U__CUDA_NO_HALF2_OPERATORS__".to_string(),
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__".to_string(),
        "-DCUDA_ARCH=800".to_string(),
        "-Icutlass/include".to_string(),
        "--expt-relaxed-constexpr".to_string(),
        "--expt-extended-lambda".to_string(),
        "--use_fast_math".to_string(),
        // One `-gencode` per entry in [`KERNEL_ARCHES`], appended below.
        //
        // They live in the shared compile args (rather than at the nvcc call)
        // so that changing the list invalidates the per-kernel and archive
        // caches — otherwise stale cubins of the wrong arch get reused, which
        // fails exactly the way an omitted arch does.
        //
        // **SASS only — no embedded PTX.** `code=[sm_120,compute_120]` also
        // emitted compute_120 PTX so a future architecture could JIT from it.
        // That fallback costs another code image in every cubin and the ptxas
        // work to produce it, for a card that does not exist yet; when one
        // arrives it gets its own entry in `KERNEL_ARCHES`, which is a better
        // answer than shipping a JIT path nobody has ever run.
    ];
    base_args.extend(
        KERNEL_ARCHES
            .iter()
            .map(|sm| format!("-gencode=arch=compute_{sm},code=sm_{sm}")),
    );

    // **`kernel-lineinfo` — off, and not how a fault is found here.**
    //
    // A device-side fault in this repository is hunted with the `tensor-assert`
    // harness: `readonly_regions` declares the ground that must never be written
    // again and names the *writer* at the moment of the write, on the thread
    // that did it, before the corruption — rather than leaving an address to
    // decode afterwards. See AGENTS.md.
    //
    // `--generate-line-info` costs nothing at runtime and is two thirds of the
    // build's output on disk. Measured across a cubin: 175 KB of `.text` SASS
    // against 592 KB of debug sections, `.nv_debug_ptx_txt` — the embedded PTX
    // source text — being 490 KB of that on its own. Those archives are
    // statically linked into every CUDA test binary, and cargo keeps every
    // generation of every binary, so the multiplier is large. Since the compile
    // args are hashed, turning it on rebuilds the affected archive groups and
    // turning it off restores the cached small ones.
    if std::env::var_os("CARGO_FEATURE_KERNEL_LINEINFO").is_some() {
        base_args.push("--generate-line-info".to_string());
    }

    if is_msvc {
        base_args.push("-D_USE_MATH_DEFINES".to_string());
        // Match Rust's MSVC target, which links the *dynamic* CRT: without
        // this, cl.exe compiles nvcc's host-side launch stubs against the
        // static CRT (/MT → LIBCMT defaultlib directives in every object),
        // and the final link reports LNK4098 (`LIBCMT conflicts with use of
        // other libs`) — two CRTs in one binary, which is a real hazard
        // (duplicate allocators/locale state), not just noise.
        base_args.push("-Xcompiler".to_string());
        base_args.push("/MD".to_string());
    } else {
        base_args.push("-Xcompiler".to_string());
        base_args.push("-fPIC".to_string());
    }

    let simple_includes = vec!["-Isrc".to_string(), "-Isrc/simple".to_string()];
    let quantized_includes = vec![
        "-Isrc".to_string(),
        "-Isrc/quantized".to_string(),
        "-Isrc/quantized/impl".to_string(),
        "-Isrc/quantized/loader".to_string(),
    ];
    let flash_includes = vec!["-Isrc".to_string()];

    let paged_common_args = vec![
        "-Xptxas=-O3".to_string(),
        "--extra-device-vectorization".to_string(),
    ];
    let paged_prefill_extra: Vec<String> = paged_common_args
        .iter()
        .cloned()
        .chain(std::iter::once("-maxrregcount=128".to_string()))
        .collect();
    let paged_decode_extra: Vec<String> = paged_common_args
        .iter()
        .cloned()
        .chain(std::iter::once("-maxrregcount=96".to_string()))
        .collect();

    let simple_args: Vec<String> = base_args
        .iter()
        .chain(simple_includes.iter())
        .chain(paged_common_args.iter())
        .cloned()
        .collect();
    let quantized_args: Vec<String> = base_args
        .iter()
        .chain(quantized_includes.iter())
        .chain(paged_common_args.iter())
        .cloned()
        .collect();
    let sampling_args: Vec<String> = base_args
        .iter()
        .chain(flash_includes.iter())
        .cloned()
        .collect();
    let prefill_args: Vec<String> = base_args
        .iter()
        .chain(flash_includes.iter())
        .chain(paged_prefill_extra.iter())
        .cloned()
        .collect();
    let decode_args: Vec<String> = base_args
        .iter()
        .chain(flash_includes.iter())
        .chain(paged_decode_extra.iter())
        .cloned()
        .collect();

    let mut groups: Vec<ArchiveGroup> = Vec::new();

    // 1. Simple kernels
    groups.push(ArchiveGroup {
        name: "simple".to_string(),
        kernels: SIMPLE_KERNELS.iter().map(|s| s.to_string()).collect(),
        compile_args: simple_args.clone(),
        include_dirs: simple_includes.clone(),
    });

    // 1b. Seal-time quantize/select dispatcher — its own group under the
    //     bit-exact mirror contract flags. The CPU codecs (the latent band
    //     `band_chunk_roundtrip`, the Qwen selection oracles) replicate the
    //     encoders and error measurements op-for-op; `--use_fast_math`'s
    //     approximate division and implicit fma contraction break that at
    //     .5 rounding boundaries (measured: one-code quant flips). These
    //     kernels run at seal time, not on the decode hot path, so the
    //     precise-math cost is irrelevant.
    //
    //     **`--use_fast_math` is REMOVED, not overridden.** It is an umbrella
    //     that sets `-prec-div=false -prec-sqrt=false -fmad=true --ftz=true`,
    //     and appending the opposites after it leaves the result up to how
    //     nvcc resolves a flag against an umbrella that already implied it —
    //     which is not a guarantee to build a bit-exactness contract on. It was
    //     not holding: `ko_repack_scratch_is_a_bounded_band` measured 16,709 of
    //     35,651,584 twin bytes diverging from the CPU codec over the same
    //     dequantized source — 11,488 in the `dm` plane (a 1-ULP `scale`, so
    //     the f16 rounds the other way) and 5,221 in `ql` (that scale moving a
    //     `roundf` across a .5 boundary, one nibble each). Dropping the
    //     umbrella and stating the four settings outright leaves nothing to
    //     resolve. `--ftz=false` is named for the same reason: the CPU codec
    //     does not flush denormals, so neither may this.
    {
        let quantize_dispatch_args: Vec<String> = simple_args
            .iter()
            .filter(|a| a.as_str() != "--use_fast_math")
            .cloned()
            .chain(
                [
                    "-fmad=false".to_string(),
                    "-prec-div=true".to_string(),
                    "-prec-sqrt=true".to_string(),
                    "--ftz=false".to_string(),
                ]
                .into_iter(),
            )
            .collect();
        groups.push(ArchiveGroup {
            name: "quantize_dispatch".to_string(),
            kernels: vec!["src/simple/quantized_dispatcher.cu".to_string()],
            compile_args: quantize_dispatch_args,
            include_dirs: simple_includes.clone(),
        });
    }

    // 2. Quantized kernels — split per quant type
    {
        let mut quant_groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for kernel_path in QUANTIZED_KERNELS.iter() {
            let stem = Path::new(kernel_path)
                .file_stem()
                .unwrap()
                .to_str()
                .unwrap();
            let qtype = stem
                .strip_suffix("_f16")
                .or_else(|| stem.strip_suffix("_bf16"))
                .or_else(|| stem.strip_suffix("_f32"))
                .unwrap_or(stem);
            quant_groups
                .entry(qtype.to_string())
                .or_default()
                .push(kernel_path.to_string());
        }
        for (qtype, kernels) in quant_groups {
            groups.push(ArchiveGroup {
                name: qtype,
                kernels,
                compile_args: quantized_args.clone(),
                include_dirs: quantized_includes.clone(),
            });
        }
    }

    // 3. Sampling kernels
    {
        let sampling_kernels: Vec<String> = FLASH_KERNELS
            .iter()
            .filter(|k| k.contains("sampling/"))
            .map(|s| s.to_string())
            .collect();
        groups.push(ArchiveGroup {
            name: "sampling".to_string(),
            kernels: sampling_kernels,
            compile_args: sampling_args.clone(),
            include_dirs: flash_includes.clone(),
        });
    }

    // 3b. Provenance BDP scan — full fast-math (like sampling); the scan result
    // is a relevance ranking, so ~ULP float differences vs the CPU are fine.
    {
        groups.push(ArchiveGroup {
            name: "provenance".to_string(),
            kernels: PROVENANCE_KERNELS.iter().map(|s| s.to_string()).collect(),
            compile_args: sampling_args.clone(),
            include_dirs: flash_includes.clone(),
        });
    }

    // 4. Paged prefill kernels
    {
        let prefill_kernels: Vec<String> = FLASH_KERNELS
            .iter()
            .filter(|k| k.contains("paged-prefill") || k.contains("paged_prefill"))
            .map(|s| s.to_string())
            .collect();
        groups.push(ArchiveGroup {
            name: "paged_prefill".to_string(),
            kernels: prefill_kernels,
            compile_args: prefill_args,
            include_dirs: flash_includes.clone(),
        });
    }

    // 5. Paged decode kernels
    {
        let decode_kernels: Vec<String> = FLASH_KERNELS
            .iter()
            .filter(|k| k.contains("paged-decode") || k.contains("paged_decode"))
            .map(|s| s.to_string())
            .collect();
        groups.push(ArchiveGroup {
            name: "paged_decode".to_string(),
            kernels: decode_kernels,
            compile_args: decode_args.clone(),
            include_dirs: flash_includes.clone(),
        });
    }

    // 6. Paged glue kernels (decode-derivative — shares the decode device
    //    helpers and the same compile flags).
    {
        let glue_kernels: Vec<String> = FLASH_KERNELS
            .iter()
            .filter(|k| k.contains("paged-glue") || k.contains("paged_glue"))
            .map(|s| s.to_string())
            .collect();
        groups.push(ArchiveGroup {
            name: "paged_glue".to_string(),
            kernels: glue_kernels,
            compile_args: decode_args.clone(),
            include_dirs: flash_includes.clone(),
        });
    }

    // Dense int8 attention for diffusion transformers — unmasked, unpaged, and
    // therefore nothing the paged kernels above can serve. Its own group so a
    // change to it does not invalidate their archives, which are the expensive
    // ones.
    {
        let dit_kernels: Vec<String> = FLASH_KERNELS
            .iter()
            .filter(|k| k.contains("dit-attn"))
            .map(|s| s.to_string())
            .collect();
        groups.push(ArchiveGroup {
            name: "dit_attn".to_string(),
            kernels: dit_kernels,
            compile_args: decode_args.clone(),
            include_dirs: flash_includes.clone(),
        });
    }

    // 7. Paged latent attention (decode-derivative fork: single-latent K≡V,
    //    HEAD_DIM=512). Same flags as the stock decode PLUS `-fmad=false`:
    //    implicit mul+add contraction is disabled so the CPU mirror oracle can
    //    reproduce the kernel bit-for-bit — fused multiply-adds exist only
    //    where the kernel writes an explicit `__fmaf_rn`.
    //
    //    NOTE: this group keeps `--use_fast_math` (from base_args) for the
    //    hot path — `-prec-div` cost a measured ~8% on prefill/decode. The
    //    handful of divisions that must match the mirror bit-for-bit (the
    //    int8-requant reciprocal, the per-128 constant scales) are written
    //    as explicit IEEE ops in the kernel (`__frcp_rn`, `x*(1.f/K)`), so
    //    they are precise regardless of the fast-math flag. The seal-time
    //    quantize/select kernels — where the encoders run — DO compile under
    //    `-prec-div=true` (the `quantize_dispatch` group), since perf is
    //    irrelevant at seal time.
    {
        let latent_kernels: Vec<String> = FLASH_KERNELS
            .iter()
            .filter(|k| k.contains("paged-latent") || k.contains("paged_latent"))
            .map(|s| s.to_string())
            .collect();
        let latent_args: Vec<String> = decode_args
            .iter()
            .cloned()
            .chain(std::iter::once("-fmad=false".to_string()))
            .collect();
        groups.push(ArchiveGroup {
            name: "paged_latent".to_string(),
            kernels: latent_kernels,
            compile_args: latent_args,
            include_dirs: flash_includes.clone(),
        });
    }

    // 8. Gated DeltaNet (Qwen3.5/3.8 hybrid layers). Plain F32 recurrence
    //    kernels — no tensor cores, no smem heroics — validated against the
    //    tolerance-based sequential reference, so the stock decode flags are
    //    all it needs.
    {
        let dn_kernels: Vec<String> = FLASH_KERNELS
            .iter()
            .filter(|k| k.contains("delta-net"))
            .map(|s| s.to_string())
            .collect();
        groups.push(ArchiveGroup {
            name: "delta_net".to_string(),
            kernels: dn_kernels,
            compile_args: decode_args.clone(),
            include_dirs: flash_includes.clone(),
        });
    }

    groups
}

// ============================================================================
// Hashing and caching utilities
// ============================================================================

/// The path a quoted `#include "…"` line names, or `None` for any other line —
/// a system `<…>` include included.
///
/// The path is everything between the first quote and the next, so a trailing
/// comment (`#include "moe_live.cuh"  // why`) does not hide the dependency.
/// Requiring the line to END with the closing quote did exactly that: the
/// header dropped out of every hash that should have covered it, and a struct
/// layout change rebuilt the kernels that read the struct but not the launcher
/// that filled it.
fn include_target(line: &str) -> Option<&str> {
    let rest = line.trim().strip_prefix("#include")?.trim_start();
    let (path, _) = rest.strip_prefix('"')?.split_once('"')?;
    Some(path)
}

/// Parse #include statements from a file and return list of included paths.
/// include_dirs: list of -I paths to search (e.g., ["-Isrc", "-Isrc/quantized"])
fn parse_includes(
    file_path: &Path,
    base_dir: &Path,
    include_dirs: &[String],
) -> Result<Vec<PathBuf>> {
    let content = fs::read_to_string(file_path)
        .with_context(|| format!("Failed to read file: {}", file_path.display()))?;

    let mut includes = Vec::new();

    for line in content.lines() {
        let Some(quoted) = include_target(line) else {
            continue;
        };

        let file_dir = file_path.parent().unwrap_or(base_dir);
        let mut found_path: Option<PathBuf> = None;

        // Try relative to file's directory first
        let relative_path = file_dir.join(quoted);
        if relative_path.exists() {
            found_path = Some(relative_path.canonicalize()?);
        } else {
            // Try each include directory
            for inc_dir in include_dirs {
                let dir = inc_dir.strip_prefix("-I").unwrap_or(inc_dir);
                let inc_path = base_dir.join(dir).join(quoted);
                if inc_path.exists() {
                    found_path = Some(inc_path.canonicalize()?);
                    break;
                }
            }
        }

        if let Some(path) = found_path {
            includes.push(path);
        } else if quoted.ends_with(".cu") || quoted.ends_with(".cuh") {
            panic!(
                "Include file not found: '{}' (referenced from {})\nSearched in:\n  - {}\n{}",
                quoted,
                file_path.display(),
                file_dir.display(),
                include_dirs
                    .iter()
                    .map(|d| format!("  - {}", d.strip_prefix("-I").unwrap_or(d)))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
        }
    }

    Ok(includes)
}

/// Recursively collect all dependencies for a file
fn collect_dependencies(
    file_path: &Path,
    base_dir: &Path,
    include_dirs: &[String],
    visited: &mut HashSet<PathBuf>,
) -> Result<Vec<PathBuf>> {
    let canonical = file_path.canonicalize()?;

    if visited.contains(&canonical) {
        return Ok(Vec::new());
    }
    visited.insert(canonical.clone());

    let mut deps = vec![canonical.clone()];
    let includes = parse_includes(&canonical, base_dir, include_dirs)?;

    for include in includes {
        let sub_deps = collect_dependencies(&include, base_dir, include_dirs, visited)?;
        deps.extend(sub_deps);
    }

    Ok(deps)
}

/// Compute SHA256 hash of a file (line-ending normalised so CRLF ≡ LF)
fn hash_file(path: &Path) -> Result<String> {
    let raw = fs::read(path).with_context(|| format!("Failed to read file: {}", path.display()))?;
    let contents: Vec<u8> = raw.into_iter().filter(|&b| b != b'\r').collect();
    let mut hasher = Sha256::new();
    hasher.update(&contents);
    Ok(format!("{:x}", hasher.finalize()))
}

/// Compute combined hash of kernel source + all its #include deps + compiler flags
fn compute_kernel_hash(
    kernel_path: &str,
    build_args: &[String],
    base_dir: &Path,
    include_dirs: &[String],
    dep_cache: &mut HashMap<String, String>,
) -> Result<String> {
    let mut hasher = Sha256::new();
    let kernel_file = base_dir.join(kernel_path);

    let mut visited = HashSet::new();
    let dependencies = collect_dependencies(&kernel_file, base_dir, include_dirs, &mut visited)?;

    let mut dep_paths: Vec<_> = dependencies.iter().collect();
    dep_paths.sort();

    for dep in &dep_paths {
        let dep_str = dep.to_string_lossy().to_string();
        let hash = if let Some(cached) = dep_cache.get(&dep_str) {
            cached.clone()
        } else {
            let h = hash_file(dep)?;
            dep_cache.insert(dep_str, h.clone());
            h
        };
        hasher.update(hash.as_bytes());
    }

    for arg in build_args {
        hasher.update(arg.as_bytes());
    }

    Ok(format!("{:x}", hasher.finalize()))
}

/// Every source file `kernel_path`'s object depends on: the kernel itself and
/// each file it reaches through `#include`.
fn kernel_sources(
    kernel_path: &str,
    base_dir: &Path,
    include_dirs: &[String],
) -> Result<Vec<PathBuf>> {
    let mut visited = HashSet::new();
    collect_dependencies(
        &base_dir.join(kernel_path),
        base_dir,
        include_dirs,
        &mut visited,
    )
}

/// Every source file any kernel of `group` depends on, without repeats.
fn group_sources(group: &ArchiveGroup, base_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut all = Vec::new();
    for kernel_path in &group.kernels {
        all.extend(kernel_sources(kernel_path, base_dir, &group.include_dirs)?);
    }
    all.sort();
    all.dedup();
    Ok(all)
}

/// Whether `artifact` was built no earlier than the newest of `sources`.
///
/// **A matching hash sidecar cannot prove this, and trusting it alone shipped a
/// stale kernel.** The sidecar says which source text an object is *labelled*
/// as built from; anything that writes a sidecar without recompiling — the
/// `kernel_tool` re-stamp commands, a build that overlapped a source change —
/// can label an old object with the current hash, and every later build then
/// reads that pair as a cache hit forever. Measured: 81 staged objects
/// compiled before a source change carried sidecars written afterwards, so the
/// `paged_prefill_int8` kernel launched from a RoPE-refactored Rust caller was
/// the pre-refactor kernel — its argument list ended `rope_offsets, rope_cs`
/// where the caller passed a 24-byte `RopeRungs` — and every pointer past
/// `softmax_scale` read at the wrong offset. The result was a
/// `CUDA_ERROR_ILLEGAL_ADDRESS` on every model, on a tree whose sources were
/// correct.
///
/// An object older than a file it was compiled from is stale whatever its
/// label says, so the modification time is checked as well. Unreadable
/// metadata on either side counts as stale: a spurious rebuild costs minutes,
/// a spurious hit costs a wrong kernel.
fn artifact_is_fresh(artifact: &Path, sources: &[PathBuf]) -> bool {
    let Ok(built) = fs::metadata(artifact).and_then(|m| m.modified()) else {
        return false;
    };
    let mut newest = std::time::SystemTime::UNIX_EPOCH;
    for source in sources {
        match fs::metadata(source).and_then(|m| m.modified()) {
            Ok(t) => newest = newest.max(t),
            Err(_) => return false,
        }
    }
    built >= newest
}

/// Check if a precompiled archive is valid: its aggregate hash matches, and the
/// archive is no older than any source it was built from ([`artifact_is_fresh`]).
fn is_archive_cache_valid(
    archive_name: &str,
    precompiled_dir: &Path,
    current_hash: &str,
    sources: &[PathBuf],
) -> bool {
    let hash_file = precompiled_dir.join(format!("lib{}.a.sha256", archive_name));
    let gz_file = precompiled_dir.join(format!("lib{}.a.gz", archive_name));

    if !hash_file.exists() || !gz_file.exists() {
        return false;
    }

    match fs::read_to_string(&hash_file) {
        Ok(stored_hash) => {
            stored_hash.trim() == current_hash && artifact_is_fresh(&gz_file, sources)
        }
        Err(_) => false,
    }
}

/// Save aggregate hash for an archive
fn save_archive_hash(archive_name: &str, hash: &str, precompiled_dir: &Path) -> Result<()> {
    let hash_file = precompiled_dir.join(format!("lib{}.a.sha256", archive_name));
    fs::write(&hash_file, hash)
        .with_context(|| format!("Failed to write hash file: {}", hash_file.display()))?;
    Ok(())
}

/// Compute aggregate hash for an archive group from individual kernel hashes
fn compute_archive_hash(kernel_hashes: &[(String, String)]) -> String {
    let mut hasher = Sha256::new();
    for (path, hash) in kernel_hashes {
        hasher.update(path.as_bytes());
        hasher.update(b":");
        hasher.update(hash.as_bytes());
        hasher.update(b"\n");
    }
    format!("{:x}", hasher.finalize())
}

/// Filter out platform-specific build args that don't affect CUDA device code output.
fn canonical_args_for_hash(args: &[String]) -> Vec<String> {
    args.iter()
        .filter(|a| !matches!(a.as_str(), "-D_USE_MATH_DEFINES" | "-Xcompiler" | "-fPIC"))
        .cloned()
        .collect()
}

/// Compute per-kernel hashes and aggregate hash for an archive group.
/// Returns (kernel_hashes, aggregate_hash).
fn compute_group_hashes(
    group: &ArchiveGroup,
    base_dir: &Path,
    dep_cache: &mut HashMap<String, String>,
) -> Result<(Vec<(String, String)>, String)> {
    let canonical_args = canonical_args_for_hash(&group.compile_args);
    let mut kernel_hashes: Vec<(String, String)> = Vec::new();
    for kernel_path in &group.kernels {
        let hash = compute_kernel_hash(
            kernel_path,
            &canonical_args,
            base_dir,
            &group.include_dirs,
            dep_cache,
        )?;
        kernel_hashes.push((kernel_path.clone(), hash));
    }
    kernel_hashes.sort_by(|a, b| a.0.cmp(&b.0));
    let aggregate_hash = compute_archive_hash(&kernel_hashes);
    Ok((kernel_hashes, aggregate_hash))
}

// ============================================================================
// GPU detection
// ============================================================================

fn detect_cuda_compute_cap() -> Result<u32> {
    if let Ok(v) = std::env::var("CUDA_COMPUTE_CAP") {
        if let Ok(cap) = v.trim().parse::<u32>() {
            if cap >= 50 && cap <= 999 {
                return Ok(cap);
            }
        }
    }

    if let Ok(output) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    {
        if output.status.success() {
            let s = String::from_utf8_lossy(&output.stdout);
            if let Some(first_line) = s.lines().next() {
                let tok = first_line.trim();
                if let Some((maj, min)) = tok.split_once('.') {
                    if let (Ok(maj), Ok(min)) =
                        (maj.trim().parse::<u32>(), min.trim().parse::<u32>())
                    {
                        return Ok(maj * 10 + min);
                    }
                }
                if let Ok(cap) = tok.parse::<u32>() {
                    return Ok(cap);
                }
            }
        }
    }

    Ok(80)
}

// ============================================================================
// Compilation
// ============================================================================

/// Compile a single kernel with nvcc. Target archs come from `build_args`.
fn compile_kernel_nvcc(
    kernel_path: &str,
    build_dir: &Path,
    build_args: &[String],
) -> Result<PathBuf> {
    let kernel_name = PathBuf::from(kernel_path)
        .file_stem()
        .unwrap()
        .to_string_lossy()
        .to_string();
    let out_obj = build_dir.join(format!("{}.o", kernel_name));

    let mut cmd = std::process::Command::new("nvcc");
    with_host_compiler(&mut cmd);
    cmd.arg("-c")
        .arg(kernel_path)
        .arg("-o")
        .arg(&out_obj)
        // Compile the gencode arches (sm_86 + sm_89 + sm_120) in parallel within
        // this nvcc invocation, so the per-kernel tail is one arch long rather
        // than the sum of all three.
        .arg("--threads")
        .arg("3");

    for arg in build_args {
        cmd.arg(arg);
    }

    let output = cmd
        .output()
        .with_context(|| format!("Failed to run nvcc for {}", kernel_name))?;
    if !output.status.success() {
        anyhow::bail!(
            "nvcc failed for {}:\n{}\n{}",
            kernel_name,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    if !out_obj.exists() {
        anyhow::bail!(
            "nvcc reported success but did not produce output: {}",
            out_obj.display()
        );
    }

    Ok(out_obj)
}

/// Compile multiple kernels in parallel using threads
fn compile_kernels_parallel(
    kernel_paths: &[&str],
    build_dir: &Path,
    build_args: &[String],
    max_threads: usize,
) -> Result<Vec<PathBuf>> {
    use std::sync::mpsc;
    use std::thread;

    if kernel_paths.is_empty() {
        return Ok(Vec::new());
    }

    let (tx, rx) = mpsc::channel();
    let mut handles = Vec::new();
    let mut pending = kernel_paths.iter().peekable();
    // (duration, kernel path) per nvcc job, reported slowest-first below.
    let mut timings: Vec<(std::time::Duration, String)> = Vec::new();

    while pending.peek().is_some() || !handles.is_empty() {
        while handles.len() < max_threads {
            if let Some(&kernel_path) = pending.next() {
                let tx = tx.clone();
                let build_dir = build_dir.to_path_buf();
                let build_args = build_args.to_vec();
                let kernel_path = kernel_path.to_string();

                handles.push(thread::spawn(move || {
                    let started = std::time::Instant::now();
                    let result = compile_kernel_nvcc(&kernel_path, &build_dir, &build_args);
                    let elapsed = started.elapsed();
                    tx.send((kernel_path, result, elapsed)).unwrap();
                }));
            } else {
                break;
            }
        }

        if !handles.is_empty() {
            let (kernel_path, result, elapsed) = rx.recv().unwrap();
            handles.pop();
            result.with_context(|| format!("Failed to compile {}", kernel_path))?;
            timings.push((elapsed, kernel_path));
        }
    }

    // **Where the kernel build's time actually goes.**
    //
    // Wall-clock on a laptop is unusable for this: back-to-back full builds of
    // the same tree measured 11m58s, 12m59s, 20m40s and 9m43s, and the slowest
    // was the one doing the least work. Thermal state and whatever else the box
    // is doing swamp any change worth making, so "did that help?" cannot be
    // answered from the clock.
    //
    // Per-kernel durations can be. They are measured inside one process, they do
    // not include cargo's own work, and a kernel that takes minutes stands out
    // regardless of how hot the machine is. nvcc compiles a translation unit
    // serially, so this list is also the critical path: the slowest single entry
    // is the floor for the whole group no matter how many cores are free.
    //
    // stderr, not `cargo:warning=` — build-script stdout is metadata cargo diffs
    // between runs, and a line whose content changes every build would rebuild
    // every dependent crate. Read it with `cargo build -vv`.
    timings.sort_by(|a, b| b.0.cmp(&a.0));
    let total: std::time::Duration = timings.iter().map(|(d, _)| *d).sum();
    eprintln!(
        "candle-kernels: compiled {} kernels, {:.1}s of nvcc across {} job slots",
        timings.len(),
        total.as_secs_f64(),
        max_threads
    );
    for (elapsed, path) in timings.iter().take(10) {
        eprintln!(
            "  {:>7.1}s  {}",
            elapsed.as_secs_f64(),
            PathBuf::from(path)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| path.clone())
        );
    }

    let out_files: Vec<PathBuf> = kernel_paths
        .iter()
        .map(|p| {
            let name = PathBuf::from(p)
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .to_string();
            build_dir.join(format!("{}.o", name))
        })
        .collect();

    Ok(out_files)
}

// ============================================================================
// Archive and compression
// ============================================================================

/// Compress a file with gzip and write to dest.
/// Retries on Windows file-lock errors (OS error 1224 / 32).
fn compress_gz(src: &Path, dest: &Path) -> Result<()> {
    let start = std::time::Instant::now();
    let data = fs::read(src).with_context(|| format!("Failed to read {}", src.display()))?;
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    encoder
        .write_all(&data)
        .context("gzip compression failed")?;
    let compressed = encoder.finish().context("gzip finish failed")?;

    let max_retries = 3;
    let mut last_err = None;
    for attempt in 0..=max_retries {
        match fs::write(dest, &compressed) {
            Ok(()) => {
                if attempt > 0 {
                    eprintln!(
                        "  Compressed {} (succeeded on retry {})",
                        dest.file_name().unwrap().to_string_lossy(),
                        attempt,
                    );
                }
                last_err = None;
                break;
            }
            Err(e) => {
                let raw = e.raw_os_error().unwrap_or(0);
                if (raw == 1224 || raw == 32) && attempt < max_retries {
                    eprintln!(
                        "  Retry {}/{}: {} locked (OS error {}), waiting 2s...",
                        attempt + 1,
                        max_retries,
                        dest.file_name().unwrap().to_string_lossy(),
                        raw,
                    );
                    std::thread::sleep(std::time::Duration::from_secs(2));
                    last_err = Some(e);
                } else {
                    return Err(e).with_context(|| format!("Failed to write {}", dest.display()));
                }
            }
        }
    }
    if let Some(e) = last_err {
        return Err(e).with_context(|| {
            format!(
                "Failed to write {} after {} retries",
                dest.display(),
                max_retries
            )
        });
    }

    eprintln!(
        "  Compressed {} -> {} ({:.1} MB -> {:.1} MB, {:.1}s)",
        src.file_name().unwrap().to_string_lossy(),
        dest.file_name().unwrap().to_string_lossy(),
        data.len() as f64 / (1024.0 * 1024.0),
        compressed.len() as f64 / (1024.0 * 1024.0),
        start.elapsed().as_secs_f64(),
    );
    Ok(())
}

/// Decompress a gzip file and write to dest.
fn decompress_gz(src: &Path, dest: &Path) -> Result<()> {
    let start = std::time::Instant::now();
    let compressed = fs::read(src).with_context(|| format!("Failed to read {}", src.display()))?;
    let mut decoder = GzDecoder::new(&compressed[..]);
    let mut data = Vec::new();
    decoder
        .read_to_end(&mut data)
        .context("gzip decompression failed")?;
    fs::write(dest, &data).with_context(|| format!("Failed to write {}", dest.display()))?;
    eprintln!(
        "  Decompressed {} ({:.1} MB, {:.1}s)",
        dest.file_name().unwrap().to_string_lossy(),
        data.len() as f64 / (1024.0 * 1024.0),
        start.elapsed().as_secs_f64(),
    );
    Ok(())
}

/// Link object files into a static archive
fn create_archive(
    lib_name: &str,
    object_files: &[PathBuf],
    build_dir: &Path,
    is_msvc: bool,
) -> Result<()> {
    let lib_file = build_dir.join(format!("lib{}.a", lib_name));

    if is_msvc {
        // Same directory as `cl.exe`, and the same problem: reachable from a
        // Developer Command Prompt and from nowhere else.
        let mut cmd = std::process::Command::new("lib.exe");
        with_host_compiler(&mut cmd);
        cmd.arg(format!("/OUT:{}", lib_file.display()));
        for obj in object_files {
            cmd.arg(obj);
        }
        let output = cmd.output().context("Failed to run lib.exe")?;
        if !output.status.success() {
            anyhow::bail!(
                "lib.exe failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    } else {
        let mut cmd = std::process::Command::new("ar");
        cmd.arg("rcs").arg(&lib_file);
        for obj in object_files {
            cmd.arg(obj);
        }
        let output = cmd.output().context("Failed to run ar")?;
        if !output.status.success() {
            anyhow::bail!("ar failed: {}", String::from_utf8_lossy(&output.stderr));
        }
    }
    Ok(())
}

// ============================================================================
// Staged .o cache operations
// ============================================================================

/// Check if a staged .o file is valid for the given kernel hash
fn is_staged_kernel_valid(
    staged_dir: &Path,
    kernel_name: &str,
    expected_hash: &str,
    sources: &[PathBuf],
) -> bool {
    let staged_o = staged_dir.join(format!("{}.o", kernel_name));
    let staged_hash = staged_dir.join(format!("{}.o.sha256", kernel_name));

    staged_o.exists()
        && staged_hash.exists()
        && fs::read_to_string(&staged_hash)
            .map(|h| h.trim() == expected_hash)
            .unwrap_or(false)
        && artifact_is_fresh(&staged_o, sources)
}

/// Whether every staged object behind `group` is valid — the archive-level half
/// of the freshness rule.
///
/// An archive is a product of the staged objects, so its own modification time
/// says nothing about them: an archive re-linked *after* a source change, from
/// objects compiled *before* it, is newer than the source and still holds the
/// old kernel. That is how a stale `paged_prefill_int8` passed the archive's
/// [`artifact_is_fresh`] check and kept launching. Each staged object that
/// exists is therefore checked against its hash and its sources; an object that
/// is absent is skipped, so an archive restored without its `staged/` directory
/// still counts on its own hash.
fn staged_objects_are_fresh(
    group: &ArchiveGroup,
    kernel_hashes: &[(String, String)],
    staged_dir: &Path,
    base_dir: &Path,
) -> Result<bool> {
    for kernel_path in &group.kernels {
        let name = kernel_stem(kernel_path);
        if !staged_dir.join(format!("{}.o", name)).exists() {
            continue;
        }
        let hash = kernel_hashes
            .iter()
            .find(|(p, _)| p == kernel_path)
            .map(|(_, h)| h.as_str())
            .unwrap_or("");
        let sources = kernel_sources(kernel_path, base_dir, &group.include_dirs)?;
        if !is_staged_kernel_valid(staged_dir, &name, hash, &sources) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Save a compiled .o file to the staged cache with its hash.
///
/// Refuses an object that is missing or older than `sources` ([`artifact_is_fresh`]):
/// labelling it would turn a stale kernel into a permanent cache hit. The build
/// fails here, loudly, rather than linking it.
fn save_to_staged_cache(
    build_dir: &Path,
    staged_dir: &Path,
    kernel_name: &str,
    hash: &str,
    sources: &[PathBuf],
) -> Result<()> {
    let build_o = build_dir.join(format!("{}.o", kernel_name));
    let staged_o = staged_dir.join(format!("{}.o", kernel_name));
    let staged_hash = staged_dir.join(format!("{}.o.sha256", kernel_name));
    if !build_o.exists() {
        anyhow::bail!(
            "{kernel_name}: nvcc reported success but {} does not exist",
            build_o.display()
        );
    }
    if !artifact_is_fresh(&build_o, sources) {
        anyhow::bail!(
            "{kernel_name}: {} is older than the sources it would be labelled as built \
             from — refusing to stamp a stale object as current",
            build_o.display()
        );
    }
    fs::copy(&build_o, &staged_o)
        .with_context(|| format!("Failed to copy {}.o to staged cache", kernel_name))?;
    fs::write(&staged_hash, hash)
        .with_context(|| format!("Failed to write staged hash for {}", kernel_name))?;
    Ok(())
}

/// Copy a staged .o file to the build directory
#[allow(dead_code)]
fn copy_from_staged_cache(staged_dir: &Path, build_dir: &Path, kernel_name: &str) -> Result<()> {
    let staged_o = staged_dir.join(format!("{}.o", kernel_name));
    let dest = build_dir.join(format!("{}.o", kernel_name));
    fs::copy(&staged_o, &dest)
        .with_context(|| format!("Failed to copy staged {} to build dir", kernel_name))?;
    Ok(())
}

/// Extract the kernel stem name from a kernel path like "src/quantized/impl/q4_0_f16.cu"
fn kernel_stem(kernel_path: &str) -> String {
    PathBuf::from(kernel_path)
        .file_stem()
        .unwrap()
        .to_string_lossy()
        .to_string()
}

/// Detect if the current target is MSVC (for build.rs context).
/// Falls back to cfg!(windows) heuristic when TARGET env is not set.
fn detect_is_msvc() -> bool {
    if let Ok(target) = std::env::var("TARGET") {
        target.contains("msvc")
    } else {
        cfg!(windows)
    }
}

/// The MSVC toolset a directory name like `14.44.35207` denotes, as the
/// `_MSC_VER` the compiler itself reports (`1944`).
///
/// `_MSC_VER` is the number CUDA's guard tests, and it tracks the toolset
/// directory exactly: `_MSC_VER == 1900 + minor` for every toolset since 14.0
/// (VS 2015 → 1900, VS 2017's 14.16 → 1916, 14.44 → 1944). A major other than
/// 14 has no published mapping, so this reports `None` rather than guess one.
#[cfg(any(windows, test))]
fn toolset_msc_ver(dir_name: &str) -> Option<u32> {
    let mut parts = dir_name.split('.');
    if parts.next()? != "14" {
        return None;
    }
    let minor: u32 = parts.next()?.parse().ok()?;
    Some(1900 + minor)
}

/// The integer immediately following `marker` in `line`.
#[cfg(any(windows, test))]
fn number_after(line: &str, marker: &str) -> Option<u32> {
    let rest = line.split_once(marker)?.1;
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// The `[low, high)` range of `_MSC_VER` a CUDA toolkit accepts, read out of
/// its own `crt/host_config.h`.
///
/// The header states the whole rule as one guard —
/// `#if _MSC_VER < 1910 || _MSC_VER >= 1950` — so the bounds come from the
/// toolkit that will actually run. Tracking them here instead would go stale
/// the first time CUDA is upgraded, and be wrong in the direction that picks a
/// compiler nvcc refuses.
#[cfg(any(windows, test))]
fn parse_msvc_range(header: &str) -> Option<(u32, u32)> {
    for line in header.lines() {
        if !line.trim_start().starts_with("#if ") {
            continue;
        }
        let (Some(low), Some(high)) = (
            number_after(line, "_MSC_VER < "),
            number_after(line, "_MSC_VER >= "),
        ) else {
            continue;
        };
        return Some((low, high));
    }
    None
}

/// The `_MSC_VER` a `cl.exe` startup banner reports.
///
/// Run with no arguments, `cl.exe` prints
/// `Microsoft (R) C/C++ Optimizing Compiler Version 19.44.35228 for x64` on
/// **stderr**. Only the first two components matter: `19.44` is `_MSC_VER`
/// 1944, matching toolset directory `14.44` — the third component is a build
/// number that moves independently of both.
#[cfg(any(windows, test))]
fn parse_cl_banner(banner: &str) -> Option<u32> {
    let mut parts = banner.split_once("Version ")?.1.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;
    Some(major * 100 + minor)
}

/// `host_config.h` belonging to the CUDA that will compile the kernels.
///
/// Located from the `nvcc` on `PATH`, because that is the one
/// [`compile_kernel_nvcc`] spawns. `CUDA_PATH` can name a different install
/// entirely — it is consulted only as a fallback, since answering with the
/// wrong toolkit's limits is worse than not answering.
#[cfg(windows)]
fn cuda_host_config() -> Option<PathBuf> {
    let on_path = std::env::var_os("PATH")
        .map(|path| {
            std::env::split_paths(&path)
                .map(|dir| dir.join("nvcc.exe"))
                .find(|nvcc| nvcc.is_file())
        })
        .unwrap_or_default()
        .and_then(|nvcc| Some(nvcc.parent()?.parent()?.join(r"include\crt\host_config.h")));

    on_path
        .into_iter()
        .chain(
            std::env::var_os("CUDA_PATH")
                .map(|root| PathBuf::from(root).join(r"include\crt\host_config.h")),
        )
        .find(|header| header.is_file())
}

/// The directory holding a `cl.exe` **this CUDA will accept**.
///
/// `nvcc` compiles device code but hands the host half to the platform
/// compiler, which it locates **on `PATH`** — not through anything cargo sets
/// up. So a build that links perfectly well still dies with
/// `nvcc fatal : Cannot find compiler 'cl.exe' in PATH` in any shell that is
/// not a Developer Command Prompt: an ordinary terminal, a CI step, an editor's
/// integrated shell. The usual answer is "remember to open the right prompt",
/// which is a requirement nobody can see and everybody forgets.
///
/// So the build finds it. `vswhere.exe` ships at a fixed location with every
/// Visual Studio since 2017 and can report every installation carrying the C++
/// toolset.
///
/// **Every** installation, and not `-latest`, because newest and *usable* are
/// different questions. Each CUDA release names an upper bound on the host
/// compiler it will build against, and a Visual Studio newer than that bound
/// fails the check in `crt/host_config.h` before a single line of device code
/// is read. A machine carrying both — VS 2026's 14.51 alongside VS 2022's
/// 14.44, with CUDA accepting `_MSC_VER < 1950` — has a perfectly good
/// compiler that `-latest` walks straight past. So the toolsets are ranked and
/// the newest one inside CUDA's range wins.
///
/// Deliberately *not* solved by putting MSVC on the global `PATH`: that pins a
/// toolset version machine-wide and puts Microsoft's `link.exe` ahead of every
/// other `link` on the system, which is its own long-running confusion.
#[cfg(windows)]
fn msvc_bin_dir() -> Option<PathBuf> {
    let range = cuda_host_config()
        .and_then(|header| fs::read_to_string(header).ok())
        .and_then(|header| parse_msvc_range(&header));
    let accepts = |ver: u32| range.is_none_or(|(low, high)| ver >= low && ver < high);

    // Already reachable — a Developer Command Prompt, or someone's own PATH.
    // Left alone unless CUDA demonstrably refuses it. A banner that will not
    // parse is left alone too: overriding a deliberate choice on a guess is
    // worse than letting nvcc report the mismatch in its own words.
    if let Ok(out) = std::process::Command::new("cl.exe").output() {
        match parse_cl_banner(&String::from_utf8_lossy(&out.stderr)) {
            Some(ver) if !accepts(ver) => {}
            _ => return None,
        }
    }

    let pf86 = std::env::var("ProgramFiles(x86)")
        .unwrap_or_else(|_| r"C:\Program Files (x86)".to_string());
    let vswhere = Path::new(&pf86).join(r"Microsoft Visual Studio\Installer\vswhere.exe");
    let out = std::process::Command::new(vswhere)
        .args([
            "-all",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ])
        .output()
        .ok()?;

    // Every toolset of every installation that actually carries a `cl.exe`.
    let mut found: Vec<(u32, PathBuf)> = Vec::new();
    for root in String::from_utf8_lossy(&out.stdout).lines() {
        let root = root.trim();
        if root.is_empty() {
            continue;
        }
        let Ok(entries) = fs::read_dir(Path::new(root).join(r"VC\Tools\MSVC")) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(ver) = path
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(toolset_msc_ver)
            else {
                continue;
            };
            let bin = path.join(r"bin\Hostx64\x64");
            if bin.join("cl.exe").is_file() {
                found.push((ver, bin));
            }
        }
    }
    found.sort_by_key(|(ver, _)| *ver);

    // Newest toolset CUDA accepts. Falling back to the newest present when
    // none qualifies is no worse than choosing blindly, and it keeps the
    // failure honest: nvcc names the version mismatch, where an empty result
    // would fail with "cl.exe not in PATH" and send the reader hunting for a
    // compiler that is sitting right there.
    found
        .iter()
        .rev()
        .find(|(ver, _)| accepts(*ver))
        .or_else(|| found.last())
        .map(|(_, bin)| bin.clone())
}

#[cfg(not(windows))]
fn msvc_bin_dir() -> Option<std::path::PathBuf> {
    None
}

/// Put `cl.exe` within nvcc's reach, if it is not already.
///
/// Applied to the child process only. Editing the build's own `PATH` would
/// leak into every other tool it shells out to, for a requirement that belongs
/// to one of them.
fn with_host_compiler(cmd: &mut std::process::Command) {
    let Some(bin) = msvc_bin_dir() else { return };
    let path = std::env::var_os("PATH").unwrap_or_default();
    let mut dirs = vec![bin];
    dirs.extend(std::env::split_paths(&path));
    if let Ok(joined) = std::env::join_paths(dirs) {
        cmd.env("PATH", joined);
    }
}

/// Host-compiler selection: the pure halves of [`msvc_bin_dir`].
///
/// Every fixture here is real text — the guard as CUDA 12.9 and 13.1 ship it,
/// and the banner `cl.exe` 14.44 actually prints — because the whole point of
/// this code is agreeing with two programs whose output nobody controls.
#[cfg(test)]
mod host_compiler_tests {
    use super::*;

    /// The guard, verbatim from `v12.9/include/crt/host_config.h`. The lines
    /// around it also mention `_MSC_VER` and must not be mistaken for it.
    const CUDA_129: &str = r#"
#if defined(_MSC_VER)
#if _MSC_VER < 1910 || _MSC_VER >= 1950
#error -- unsupported Microsoft Visual Studio version!
#elif _MSC_VER >= 1910 && _MSC_VER < 1910
#error -- unsupported!
#endif
#if _MSC_VER >= 1500
#endif
"#;

    /// CUDA 13.1 raises the floor and keeps the ceiling.
    const CUDA_131: &str = "#if _MSC_VER < 1920 || _MSC_VER >= 1950\n";

    /// A quoted include is a dependency whatever follows its closing quote —
    /// a trailing comment hid `moe_live.cuh` from the launcher's hash, so a
    /// struct layout change rebuilt the kernels but not the launcher.
    #[test]
    fn an_include_with_a_trailing_comment_is_still_a_dependency() {
        assert_eq!(
            include_target(r#"#include "moe_live.cuh"       // the grouped launch's workers"#),
            Some("moe_live.cuh")
        );
        assert_eq!(include_target(r#"#include "../kernel.cuh""#), Some("../kernel.cuh"));
        assert_eq!(include_target(r#"  #include   "a/b.cuh" /* x */"#), Some("a/b.cuh"));
        assert_eq!(include_target("#include <cuda.h>"), None);
        assert_eq!(include_target("#include <cuda.h> // \"quoted\""), None);
        assert_eq!(include_target("// #include \"commented_out.cuh\""), None);
        assert_eq!(include_target("int x = 0;"), None);
    }

    #[test]
    fn a_toolset_directory_maps_to_the_version_cudas_guard_tests() {
        assert_eq!(toolset_msc_ver("14.44.35207"), Some(1944));
        assert_eq!(toolset_msc_ver("14.51.36231"), Some(1951));
        assert_eq!(toolset_msc_ver("14.16.27023"), Some(1916));
        assert_eq!(toolset_msc_ver("14.0"), Some(1900));
        // No published mapping — reported as unknown rather than guessed.
        assert_eq!(toolset_msc_ver("15.0.1"), None);
        assert_eq!(toolset_msc_ver("Auxiliary"), None);
    }

    #[test]
    fn the_range_is_read_from_the_guard_and_not_from_its_neighbours() {
        assert_eq!(parse_msvc_range(CUDA_129), Some((1910, 1950)));
        assert_eq!(parse_msvc_range(CUDA_131), Some((1920, 1950)));
        // A one-sided test is not the guard; a header without one says nothing.
        assert_eq!(parse_msvc_range("#if _MSC_VER >= 1500\n"), None);
        assert_eq!(parse_msvc_range("nothing here\n"), None);
    }

    #[test]
    fn the_cl_banner_yields_the_same_number_as_its_toolset_directory() {
        let banner = "Microsoft (R) C/C++ Optimizing Compiler Version 19.44.35228 for x64\n\
                      Copyright (C) Microsoft Corporation.  All rights reserved.";
        assert_eq!(parse_cl_banner(banner), Some(1944));
        // The build number moves independently of the toolset directory, so
        // 19.44.35228 and 14.44.35207 must still agree on 1944.
        assert_eq!(parse_cl_banner(banner), toolset_msc_ver("14.44.35207"));
        assert_eq!(parse_cl_banner("usage: cl [ option... ]"), None);
    }

    /// The machine this was written on: VS 2026's 14.51 installed beside VS
    /// 2022's 14.44, with CUDA accepting `[1910, 1950)`. Newest loses; newest
    /// *acceptable* wins. Picking by `-latest` is what broke the build.
    #[test]
    fn the_newest_acceptable_toolset_wins_over_the_newest_one() {
        let (low, high) = parse_msvc_range(CUDA_129).expect("guard parses");
        let mut installed = [
            toolset_msc_ver("14.51.36231").unwrap(),
            toolset_msc_ver("14.44.35207").unwrap(),
            toolset_msc_ver("14.29.30133").unwrap(),
        ];
        installed.sort();

        let accepts = |ver: u32| ver >= low && ver < high;
        assert_eq!(installed.iter().rev().find(|v| accepts(**v)), Some(&1944));
        // The newest present is precisely the one CUDA refuses.
        assert_eq!(installed.last(), Some(&1951));
        assert!(!accepts(1951));
    }

    /// With no guard to read, nothing is ruled out — the newest present is
    /// chosen, which is what this did before it learned to read the guard.
    #[test]
    fn an_unreadable_guard_rules_nothing_out() {
        let range = parse_msvc_range("no guard here");
        let accepts = |ver: u32| range.is_none_or(|(low, high)| ver >= low && ver < high);
        assert!(accepts(1951));
        assert!(accepts(1944));
    }
}

/// The cache trusts an artifact only if it is no older than its sources, on top
/// of a matching hash — see [`artifact_is_fresh`] for the stale kernel that a
/// hash-only check let through.
///
/// Every fixture is real files on disk with explicit modification times, and
/// every assertion is on the resulting file state or the boolean it produces.
#[cfg(test)]
mod cache_freshness_tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, SystemTime};

    /// A fresh directory under the system temp dir, removed on drop. Built on
    /// `std` because this file is `include!`d by both the build script and the
    /// `kernel_tool` binary, and the binary's test target does not link the
    /// crate's dev-dependencies.
    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "candle-kernels-cache-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Write `contents` to `path` and stamp its modification time.
    fn write_at(path: &Path, contents: &[u8], mtime: SystemTime) {
        fs::write(path, contents).unwrap();
        let f = fs::OpenOptions::new().write(true).open(path).unwrap();
        f.set_modified(mtime).unwrap();
    }

    fn t0() -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000)
    }

    fn later(secs: u64) -> SystemTime {
        t0() + Duration::from_secs(secs)
    }

    #[test]
    fn an_object_older_than_a_source_is_stale() {
        let dir = TestDir::new();
        let src = dir.path().join("k.cuh");
        let obj = dir.path().join("k.o");
        write_at(&obj, b"old object", t0());
        write_at(&src, b"edited source", later(60));
        assert!(!artifact_is_fresh(&obj, &[src]));
    }

    #[test]
    fn an_object_built_after_every_source_is_fresh() {
        let dir = TestDir::new();
        let a = dir.path().join("a.cu");
        let b = dir.path().join("b.cuh");
        let obj = dir.path().join("k.o");
        write_at(&a, b"a", t0());
        write_at(&b, b"b", later(10));
        write_at(&obj, b"object", later(20));
        assert!(artifact_is_fresh(&obj, &[a, b]));
    }

    /// One newer include among many older ones makes the object stale: the
    /// newest source decides, not the first.
    #[test]
    fn the_newest_source_decides() {
        let dir = TestDir::new();
        let old = dir.path().join("old.cuh");
        let new = dir.path().join("new.cuh");
        let obj = dir.path().join("k.o");
        write_at(&old, b"old", t0());
        write_at(&obj, b"object", later(30));
        write_at(&new, b"new", later(90));
        assert!(!artifact_is_fresh(&obj, &[old, new]));
    }

    #[test]
    fn equal_modification_times_count_as_fresh() {
        let dir = TestDir::new();
        let src = dir.path().join("k.cu");
        let obj = dir.path().join("k.o");
        write_at(&src, b"src", later(5));
        write_at(&obj, b"object", later(5));
        assert!(artifact_is_fresh(&obj, &[src]));
    }

    /// A missing artifact or a missing source both read as stale: a spurious
    /// rebuild is cheap, a spurious hit is a wrong kernel.
    #[test]
    fn missing_metadata_is_stale() {
        let dir = TestDir::new();
        let src = dir.path().join("k.cu");
        let obj = dir.path().join("k.o");
        write_at(&src, b"src", t0());
        assert!(!artifact_is_fresh(&obj, std::slice::from_ref(&src)));
        write_at(&obj, b"object", later(1));
        assert!(!artifact_is_fresh(
            &obj,
            &[src, dir.path().join("deleted.cuh")]
        ));
    }

    /// **The poisoned state itself:** an old object beside a sidecar carrying the
    /// current hash. The hash matches, so the pair used to read as a hit.
    #[test]
    fn a_relabelled_stale_object_is_not_a_staged_hit() {
        let dir = TestDir::new();
        let src = dir.path().join("k.cu");
        write_at(&src, b"edited source", later(100));
        let staged = dir.path().join("staged");
        fs::create_dir(&staged).unwrap();
        write_at(&staged.join("k.o"), b"compiled before the edit", t0());
        write_at(&staged.join("k.o.sha256"), b"abc123", later(200));

        assert!(!is_staged_kernel_valid(
            &staged,
            "k",
            "abc123",
            std::slice::from_ref(&src)
        ));

        // The same pair with the object rebuilt after the edit is a hit.
        write_at(&staged.join("k.o"), b"compiled after the edit", later(150));
        assert!(is_staged_kernel_valid(
            &staged,
            "k",
            "abc123",
            std::slice::from_ref(&src)
        ));
        // And a different hash is still a miss however fresh the object.
        assert!(!is_staged_kernel_valid(&staged, "k", "other", &[src]));
    }

    #[test]
    fn a_stale_object_is_refused_and_nothing_is_written() {
        let dir = TestDir::new();
        let build = dir.path().join("build");
        let staged = dir.path().join("staged");
        fs::create_dir(&build).unwrap();
        fs::create_dir(&staged).unwrap();
        let src = dir.path().join("k.cu");
        write_at(&src, b"edited source", later(100));
        write_at(&build.join("k.o"), b"compiled before the edit", t0());

        let err = save_to_staged_cache(&build, &staged, "k", "abc123", &[src])
            .expect_err("a stale object must not be stamped");
        assert!(err.to_string().contains("older than the sources"), "{err}");
        assert!(!staged.join("k.o").exists());
        assert!(!staged.join("k.o.sha256").exists());
    }

    #[test]
    fn a_missing_object_is_an_error_not_a_silent_skip() {
        let dir = TestDir::new();
        let build = dir.path().join("build");
        let staged = dir.path().join("staged");
        fs::create_dir(&build).unwrap();
        fs::create_dir(&staged).unwrap();
        let src = dir.path().join("k.cu");
        write_at(&src, b"src", t0());

        let err = save_to_staged_cache(&build, &staged, "k", "abc123", &[src])
            .expect_err("nvcc success without an object is a failure");
        assert!(err.to_string().contains("does not exist"), "{err}");
    }

    #[test]
    fn a_fresh_object_is_copied_byte_for_byte_and_labelled_with_the_hash() {
        let dir = TestDir::new();
        let build = dir.path().join("build");
        let staged = dir.path().join("staged");
        fs::create_dir(&build).unwrap();
        fs::create_dir(&staged).unwrap();
        let src = dir.path().join("k.cu");
        write_at(&src, b"src", t0());
        write_at(&build.join("k.o"), b"\x7fELF fresh object", later(50));

        save_to_staged_cache(&build, &staged, "k", "abc123", &[src]).unwrap();
        assert_eq!(fs::read(staged.join("k.o")).unwrap(), b"\x7fELF fresh object");
        assert_eq!(fs::read(staged.join("k.o.sha256")).unwrap(), b"abc123");
    }

    /// One kernel `k.cu` in a group, its source edited at `later(100)`.
    fn one_kernel_group(dir: &Path) -> ArchiveGroup {
        write_at(&dir.join("k.cu"), b"edited source", later(100));
        ArchiveGroup {
            name: "g".to_string(),
            kernels: vec!["k.cu".to_string()],
            compile_args: Vec::new(),
            include_dirs: Vec::new(),
        }
    }

    /// **The archive that looked fresh:** re-linked after the edit, so newer
    /// than the source, from a staged object compiled before it. The archive's
    /// own time passes; the object behind it is what fails.
    #[test]
    fn an_archive_relinked_from_a_stale_object_is_not_fresh() {
        let dir = TestDir::new();
        let group = one_kernel_group(dir.path());
        let staged = dir.path().join("staged");
        fs::create_dir(&staged).unwrap();
        write_at(&staged.join("k.o"), b"compiled before the edit", t0());
        write_at(&staged.join("k.o.sha256"), b"h", later(200));
        write_at(&dir.path().join("libg.a.gz"), b"relinked archive", later(210));
        write_at(&dir.path().join("libg.a.sha256"), b"agg", later(210));
        let hashes = [("k.cu".to_string(), "h".to_string())];
        let sources = group_sources(&group, dir.path()).unwrap();

        assert!(
            is_archive_cache_valid("g", dir.path(), "agg", &sources),
            "the archive alone reads as fresh: it is newer than the source"
        );
        assert!(!staged_objects_are_fresh(&group, &hashes, &staged, dir.path()).unwrap());
    }

    #[test]
    fn an_archive_over_fresh_or_absent_objects_is_fresh() {
        let dir = TestDir::new();
        let group = one_kernel_group(dir.path());
        let staged = dir.path().join("staged");
        fs::create_dir(&staged).unwrap();
        let hashes = [("k.cu".to_string(), "h".to_string())];

        // No staged directory contents: the archive stands on its own hash.
        assert!(staged_objects_are_fresh(&group, &hashes, &staged, dir.path()).unwrap());

        write_at(&staged.join("k.o"), b"compiled after the edit", later(150));
        write_at(&staged.join("k.o.sha256"), b"h", later(160));
        assert!(staged_objects_are_fresh(&group, &hashes, &staged, dir.path()).unwrap());

        // A present object with the wrong hash is stale however new it is.
        let other = [("k.cu".to_string(), "other".to_string())];
        assert!(!staged_objects_are_fresh(&group, &other, &staged, dir.path()).unwrap());
    }

    #[test]
    fn an_archive_older_than_its_sources_is_not_valid() {
        let dir = TestDir::new();
        let src = dir.path().join("k.cu");
        write_at(&src, b"edited source", later(100));
        write_at(&dir.path().join("libg.a.gz"), b"archive", t0());
        write_at(&dir.path().join("libg.a.sha256"), b"h1", later(200));

        assert!(!is_archive_cache_valid(
            "g",
            dir.path(),
            "h1",
            std::slice::from_ref(&src)
        ));

        write_at(&dir.path().join("libg.a.gz"), b"archive", later(150));
        assert!(is_archive_cache_valid(
            "g",
            dir.path(),
            "h1",
            std::slice::from_ref(&src)
        ));
        assert!(!is_archive_cache_valid("g", dir.path(), "h2", &[src]));
    }
}
