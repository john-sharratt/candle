//! Offline KV-cache format-selection analysis tests.
//!
//! These tests load real KV cache dumps and run a CPU implementation of the
//! per-block cosine-distance format-selection algorithm.
//!
//! Data files (both live at candle-nn/src/kv_cache/chunked/tests/data/):
//!   kv_cache_r16_dump.bin — Qwen3-30B-A3B v4 dump (K + V + Q captured in R16 mode).
//!                           Preferred for Q-relevance threshold scaling.
//!   qwen3-kv-data.bin     — Qwen3-30B-A3B v3 dump (K + V only, no Q; fallback).
//!   llama-kv-data.bin     — Llama-3.2-3B  (diversity baseline, sequential tokens).
//!
//! If a file is absent it is silently skipped.  To regenerate:
//!
//!   # v4 R16 dump (preferred — includes Q vectors):
//!   cargo test --release --features cuda --lib --package candle-transformers \
//!     quantized_qwen3_moe::tests::kv_dump::test_dump_r16_kvq_data -- --ignored --nocapture
//!
//!   # v3 float dump (fallback — K + V only):
//!   cargo test --release --features cuda --lib --package candle-transformers \
//!     quantized_qwen3_moe::tests::kv_dump::test_dump_kv_cache_data -- --ignored --nocapture
//!
//!   # Llama dump:
//!   cargo test --release --features cuda --lib --package candle-transformers \
//!     quantized_llama::tests::kv_dump::test_dump_kv_cache_data -- --ignored --nocapture

// Offline analysis harness: loop indices are compression LEVELS and histogram
// buckets fed to scoring functions, report strings are assembled by hand to a
// fixed column layout, and the tuple returns mirror the raw stat vectors rather
// than modelling a domain type. Rewriting any of it to iterator/format idiom
// would obscure the tabulation this file exists to produce.
#![allow(
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::too_many_arguments,
    clippy::identity_op,
    clippy::useless_vec,
    clippy::useless_format,
    clippy::print_literal,
    clippy::manual_is_multiple_of,
    clippy::manual_repeat_n,
    clippy::same_item_push,
    clippy::iter_cloned_collect,
    clippy::filter_next,
    clippy::map_flatten,
    clippy::len_zero,
    clippy::empty_line_after_doc_comments
)]

#[cfg(feature = "cuda")]
use crate::kv_cache::arena_table::N_PALETTE;

use super::{candidate_formats, make_synthetic_batch, CHUNK_SIZE};
#[cfg(feature = "cuda")]
use super::{dim_major_blocks, token_major_bands};
#[cfg(feature = "cuda")]
use crate::kv_cache::chunked::sampled_selection::PagedSelectionGpuInputs;
#[allow(unused_imports)]
use crate::kv_cache::chunked::sampled_selection::{
    cpu_palette4_reduce, cpu_parallel_kernel_map, cpu_parallel_kernel_range,
    k_threshold_scaled_rust, model_compression_from_surface, sample_error_surface,
    sample_error_surface_cpu, select_smallest_passing, KvErrorThresholdFactors, SampleFormat,
    SampleSide, DEFAULT_CALIBRATION_ARENA_CHUNKS, DEFAULT_REPORT_ARENA_CHUNKS, ERROR_MARGIN_ABS,
    LLAMA_KV_FACTORS, PRODUCTION_K_QREL_HIGH_THRESHOLDS as K_QREL_HIGH_THRESHOLDS,
    PRODUCTION_K_QREL_LOW_THRESHOLDS as K_QREL_LOW_THRESHOLDS, PRODUCTION_LEVEL_TIER as LEVEL_TIER,
    PRODUCTION_V_QREL_HIGH_THRESHOLDS, PRODUCTION_V_QREL_LOW_THRESHOLDS, QWEN3_MOE_KV_FACTORS,
    SELECT_BLOCK,
};

const COSINE_THRESHOLDS: [f32; 11] = [
    0.0001, 0.0002, 0.0005, 0.0010, 0.0020, 0.0050, 0.0100, 0.0200, 0.0500, 0.1000, 0.2000,
];

const K_MAGWEIGHT_THRESHOLDS: [f32; 11] = K_QREL_HIGH_THRESHOLDS;

const V_COSINE_THRESHOLDS_PROPOSED: [f32; 11] = PRODUCTION_V_QREL_HIGH_THRESHOLDS;

use crate::kv_cache::chunked::tests::dump_reader::{load_dump, ChunkData};
use crate::kv_cache::chunked::CompressionPolicy;
use crate::kv_cache::{KvFormat, QuantFormat};
use half::f16;
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
type GpuSelector = PagedSelectionGpuInputs;

#[cfg(not(feature = "cuda"))]
struct GpuSelector;

/// v4 R16 dump — includes Q vectors for proper Q-relevance threshold scaling.
const QWEN3_KVQ_DUMP_REL_PATH: &str = "src/kv_cache/chunked/tests/data/kv_cache_r16_dump.bin";

/// v3 float dump — K + V only, used as fallback when the R16 dump is absent.
const QWEN3_DUMP_REL_PATH: &str = "src/kv_cache/chunked/tests/data/qwen3-kv-data.bin";

const LLAMA_DUMP_REL_PATH: &str = "src/kv_cache/chunked/tests/data/llama-kv-data.bin";

/// The end-of-test calibration sweep is only used to propose updated thresholds,
/// so it runs on a representative evenly spaced subset rather than the full dump.
const CALIBRATION_SAMPLE_CHUNKS: usize = 8;

/// Fast-path sample sizes for the heavy offline report tests.
const TABLE_SAMPLE_CHUNKS: usize = 28;

const GPU_MATCH_SAMPLE_CHUNKS: usize = 48;

const QPROJ_SAMPLE_CHUNKS: usize = 48;

const THRESHOLD_SWEEP_CHUNKS: usize = 12;

const THRESHOLD_SWEEP_STEPS: usize = 24;

const THRESHOLD_GRID_STEPS: usize = 8;

// Shared projection tests reuse the central sampled-selection format enum
// and the legacy comparison threshold ladder from the main module.
type BlockFormat = SampleFormat;

// Tests

fn dump_path_for(rel: &str) -> Option<std::path::PathBuf> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

fn dump_path() -> Option<std::path::PathBuf> {
    // Prefer the v4 R16 dump (includes Q vectors); fall back to v3 float dump.
    dump_path_for(QWEN3_KVQ_DUMP_REL_PATH).or_else(|| dump_path_for(QWEN3_DUMP_REL_PATH))
}

// Threshold sweep for K/V error margin optimization

/// Sweep a single threshold across all blocks for one side (K or V),
/// using the given candidate list. Returns (bpe, snr_db, nrmse, cos_p95).
fn evenly_sampled_chunks(chunks: &[ChunkData], target_chunks: usize) -> Vec<ChunkData> {
    let target_chunks = target_chunks.max(1);
    if chunks.len() <= target_chunks {
        return chunks
            .iter()
            .map(|chunk| ChunkData {
                layer_idx: chunk.layer_idx,
                block_idx: chunk.block_idx,
                token_start: chunk.token_start,
                k: chunk.k.clone(),
                v: chunk.v.clone(),
                q: chunk.q.clone(),
            })
            .collect();
    }
    let last = chunks.len() - 1;
    let mut sampled = Vec::with_capacity(target_chunks);
    let mut prev_idx = None;
    for i in 0..target_chunks {
        let idx = if target_chunks <= 1 {
            0
        } else {
            i * last / (target_chunks - 1)
        };
        if prev_idx != Some(idx) {
            let chunk = &chunks[idx];
            sampled.push(ChunkData {
                layer_idx: chunk.layer_idx,
                block_idx: chunk.block_idx,
                token_start: chunk.token_start,
                k: chunk.k.clone(),
                v: chunk.v.clone(),
                q: chunk.q.clone(),
            });
            prev_idx = Some(idx);
        }
    }
    sampled
}

// R16 dump (v4) validation: K, V, Q sanity checks

/// Path to the R16 dump, relative to this crate's root.
const R16_DUMP_REL_PATH: &str = "src/kv_cache/chunked/tests/data/kv_cache_r16_dump.bin";

fn r16_dump_path() -> Option<std::path::PathBuf> {
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let p = base.join(R16_DUMP_REL_PATH);
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

/// Helper: compute basic stats for a float slice.
fn stats(data: &[f32]) -> (f32, f32, f32, f32, usize, usize, usize) {
    let n = data.len() as f32;
    let mean = data.iter().sum::<f32>() / n;
    let min = data.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let variance = data.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / n;
    let std_dev = variance.sqrt();
    let nan_count = data.iter().filter(|x| x.is_nan()).count();
    let inf_count = data.iter().filter(|x| x.is_infinite()).count();
    let zero_count = data.iter().filter(|&&x| x == 0.0).count();
    (mean, std_dev, min, max, nan_count, inf_count, zero_count)
}

mod format_select;
mod q_subspace;
mod qproj_cpu;
mod round_trips;
mod selection_pass;
mod tests_attention_error;
mod tests_calibration;
mod tests_candidate_curve;
#[cfg(feature = "cuda")]
mod tests_cuda_match;
mod tests_curve;
mod tests_qproj_k;
mod tests_r16_dump;
#[cfg(feature = "cuda")]
mod tests_r16_qproj;
mod tests_smoke;
mod tests_statistics;
mod tests_sweep;

use format_select::*;
use q_subspace::*;
use qproj_cpu::*;
use round_trips::*;
use selection_pass::*;
use tests_curve::*;
