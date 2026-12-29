//! FFI bindings for simple CUDA kernels.
//!
//! Each submodule provides dispatcher functions with enum-based type selection,
//! reducing 100s of FFI bindings to clean single-function APIs.
//!
//! ## Example
//! ```rust,ignore
//! use candle_kernels::simple::binary::{run_binary_op, BinaryOp, BinaryDType};
//! run_binary_op(BinaryOp::Add as i32, BinaryDType::F32 as i32, ...);
//! ```

// Core operations
pub mod affine;
pub mod binary;
pub mod cast;
pub mod conv;
pub mod fast_exp;
pub mod fill;
pub mod indexing;
pub mod reduce;
pub mod sort;
pub mod ternary;
pub mod unary;

// Fused activation kernels
pub mod fused_silu_mul;

// Sampling and misc operations
pub mod multinomial;
pub mod quantized;
pub mod repeat_penalty;

// Index mutation ops
pub mod add_at_indices;
pub mod div_at_indices;
pub mod mul_at_indices;
pub mod sub_at_indices;
pub mod sub_at_indices_with_values;

// Unified scatter operation dispatcher (combines add/sub/mul/div_at_indices)
pub mod scatter_op;

// Fused MoE gather and weighted scatter-add kernels
pub mod moe_bucketize;
pub mod moe_scatter;
// A gated shared expert's MoE output folded into the residual: sigmoid, multiply,
// add and residual add in one launch
pub mod moe_shared_residual;

// Fused MoE router epilogue: score → +bias → top-k → normalize in one launch
pub mod router_topk;

// R16 KV gather: single-kernel replacement for per-chunk memcpy_dtov
pub mod gather_r16_kv;

// Format-agnostic indexed row gather, including from CUDA-registered host
// memory — lets a tensor stay in the GGUF mmap instead of occupying VRAM
pub mod gather_rows;

/// Token-embedding lookup from a quantized table resident in VRAM: gather,
/// dequantize and replicate across residual streams in one launch.
pub mod embed_gather_dequant;

/// An image's rows of Q and K turned in place by their place in the image.
pub mod image_rope_rows;

/// A signed layer's part of every token's version-2 provenance signature:
/// signs at the model's places, level bits and head RMS, one launch for every
/// (block, signed layer).
pub mod prov_sig_layer;

/// A live probe's version-2 int8 rows, Q or K at its signed layers, read in
/// place from its R16 blocks.
pub mod prov_probe_rows;

// KV tier-migration scatter/gather (kv_pack / kv_unpack primitive)
pub mod kv_migrate;

// The warm lift's scatter: one pinned ring slot, read in place, into its
// destination arena slots (docs/warm_lift.md)
pub mod warm_lift;

// Fletcher-32 KV-chunk golden checksum: GPU-side integrity hash, one launch for
// a whole plan of quantized chunks, leaving the KV data on the device
pub mod fletcher32;

// The CPU expert pool's handoff, device side alone: ring a mapped doorbell,
// spin on a mapped answer, n round trips in one launch
pub mod handoff_ping;

// The CPU class's input rows out to the pool's mapped row ring, then its doorbell
pub mod moe_cpu_export;

// Fused Sinkhorn (doubly-stochastic) normalization of the mHC combine matrix:
// one launch replaces the ~120 tiny host-orchestrated ops per sub-block per layer
pub mod bdp;
pub mod hyper_mhc;
/// The PLE block's fused gate and conv (Qwen3.8-Flash-Next).
pub mod ple_fused;
/// PLE gathered-row dequant (the qwen4exp n-gram transfer's receive half).
pub mod ple_gather_dequant;
// QSA block selection: indexer scores → the per-query packed entry list the
// paged attention kernels read.
pub mod qsa_hits;
pub mod qsa_index_append;
pub mod qsa_page_place;
pub mod qsa_rope_rows;
pub mod qsa_score_paged;
/// The shadow scan: what the indexer would have read of a sequence's unloaded
/// pool.
pub mod qsa_shadow;
pub mod qsa_topk;
// The Gated Residual's fused pre-mix / combine (Qwen3.8-Flash-Next).
pub mod gr_hyper;
pub mod sinkhorn;
/// W4A16 → Q4_KO expert repack (the qwen4exp import path).
pub mod w4a16_repack;

// Fused compressed-corpus hot-cache gather: assembles a decode wave's selected
// gallery rows into one contiguous block, replacing per-region index_select+cat
pub mod corpus_gather;

// Fused compressor group pool: per-channel softmax over the pooling axis plus
// the weighted sum, replacing candle's seven-launch unfused softmax chain on
// every compressor emit (prefill fleet, decode wave, reference and seal alike)
pub mod compressor_pool;

// Fused Indexer score reduction: relu + per-head weight + sum over heads + the
// padding mask, for both batched two-stage selectors (decode and prefill)
pub mod indexer_score;

// Compressed-index expansion: each slot's {offset, count} broadcast into its row
// of the decode path's comp_idx matrix, in one descriptor-driven launch
pub mod comp_idx;

// Batched row scatter: many (source run → destination offset) copies in one
// launch, driven by a descriptor table — the corpus-gallery append across every
// session of a wave
pub mod rows_scatter;

// The launch error pending on the calling thread, taken and cleared: what a
// step of many launches reads after itself, so its failure is its own.
pub mod launch_error;

// F32 rows × weightᵀ for a few rows: one block per output column, K cut across
// its threads — the QSA indexer's projections at decode and verify width
pub mod f32_rows_matmul;

// One content hash per KV slot over the bands its block tables name, folded
// commutatively so block scheduling cannot change the result — the integrity
// primitive the compaction boundaries compare across
pub mod kv_hash;

// KvHead record construction on the device: one grid-strided launch per batch, band
// addresses computed from an arena extent table rather than serialized on the host
pub mod kv_record_fill;

// Whole arenas that moved, followed in every resident KvHead record: one launch adds
// each arena's difference to the band addresses that lay inside it
pub mod kv_record_rebase;

// The gap quantize's destination claim: each band's slot in its class's leased
// stack by prefix count, the destination records the convert reads, and the
// mapped summary and completion word the host catches up from
pub mod kv_gap_claim;

// NVTX3 range shim, so an nsys trace names the pipeline span that launched each
// kernel (header-only NVTX3; nothing to link against)
pub mod nvtx;

// In-place finiteness/range statistics: folds NaN count, Inf count and the
// finite min/max of a tensor into a preallocated device slot, allocating
// nothing and reading nothing back
pub mod tensor_assert;
