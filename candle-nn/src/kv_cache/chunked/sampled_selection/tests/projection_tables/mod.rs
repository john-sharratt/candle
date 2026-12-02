//! Offline KV-cache format-selection analysis tests.
//!
//! These tests load binary dumps produced by the two dump tools and run a CPU
//! implementation of the per-block cosine-distance format-selection algorithm.
//!
//! Data files (relative to candle-nn crate root):
//!   `src/kv_cache/chunked/tests/data/qwen3-kv-data.bin`  — Qwen3-30B-A3B
//!   `src/kv_cache/chunked/tests/data/llama-kv-data.bin`   — Llama-3.2-3B
//!
//! If both files are absent the tests are silently skipped, so they never
//! block a clean-room CI build.  To produce the files, run:
//!
//!   cargo test --release --features cuda --lib --package candle-transformers \
//!     quantized_qwen3_moe::tests::test_dump_kv_cache_data -- --ignored --nocapture
//!   cargo test --release --features cuda --lib --package candle-transformers \
//!     quantized_llama::tests::test_dump_kv_cache_data -- --ignored --nocapture

use crate::kv_cache::chunked::sampled_selection::{
    cpu_parallel_kernel_map, cpu_parallel_kernel_range, qrel_threshold,
    DEFAULT_CALIBRATION_ARENA_CHUNKS, DEFAULT_REPORT_ARENA_CHUNKS, ERROR_MARGIN_ABS,
    PRODUCTION_K_QREL_GAMMAS as K_QREL_GAMMAS,
    PRODUCTION_K_QREL_HIGH_THRESHOLDS as K_QREL_HIGH_THRESHOLDS,
    PRODUCTION_K_QREL_LOW_THRESHOLDS as K_QREL_LOW_THRESHOLDS, PRODUCTION_LEVEL_TIER as LEVEL_TIER,
    PRODUCTION_V_QREL_GAMMAS as V_QREL_GAMMAS,
    PRODUCTION_V_QREL_HIGH_THRESHOLDS as V_QREL_HIGH_THRESHOLDS,
    PRODUCTION_V_QREL_LOW_THRESHOLDS as V_QREL_LOW_THRESHOLDS, QREL_HIGH_PERCENTILE, SELECT_BLOCK,
};
use crate::kv_cache::chunked::tests::dump_reader::{load_dump, ChunkData};

const K_MAGWEIGHT_THRESHOLDS: [f32; 11] = K_QREL_HIGH_THRESHOLDS;

const V_COSINE_THRESHOLDS_PROPOSED: [f32; 11] = V_QREL_HIGH_THRESHOLDS;

use crate::kv_cache::arena_table::N_PALETTE;
#[cfg(feature = "cuda")]
use crate::kv_cache::chunked::sampled_selection::PagedSelectionGpuInputs;
use crate::kv_cache::chunked::sampled_selection::{cpu_palette4_reduce, SampleFormat};
use crate::kv_cache::chunked::CompressionPolicy;
use crate::kv_cache::{KvFormat, QuantFormat};
use half::f16;
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
type GpuSelector = PagedSelectionGpuInputs;

#[cfg(not(feature = "cuda"))]
struct GpuSelector;

/// Paths to the pre-generated binary dumps, relative to this crate's root.
const QWEN3_DUMP_REL_PATH: &str = "src/kv_cache/chunked/tests/data/qwen3-kv-data.bin";

const LLAMA_DUMP_REL_PATH: &str = "src/kv_cache/chunked/tests/data/llama-kv-data.bin";

/// The end-of-test calibration sweep is only used to propose updated thresholds,
/// so it runs on a representative evenly spaced subset rather than the full dump.
const CALIBRATION_SAMPLE_CHUNKS: usize = 8;

// Compression-level threshold table
//
// Mirrors the threshold table used by the CUDA `select_kv_format` kernel.
// Index = compression_level (0–9). Lower threshold = more selective (less
// aggressive quantisation). Higher threshold = more permissive (more blocks
// get quantised to the lowest-fidelity format).
const COSINE_THRESHOLDS: [f32; 11] = [
    0.0001, // C0: near-lossless
    0.0002, // C1
    0.0005, // C2
    0.0010, // C3
    0.0020, // C4
    0.0050, // C5
    0.0100, // C6
    0.0200, // C7
    0.0500, // C8
    0.1000, // C9: maximum compression
    0.2000, // C10: V-push (2× C9)
];

// Tests

/// Return path to the Qwen3 dump file, or None if absent.
fn dump_path() -> Option<std::path::PathBuf> {
    dump_path_for(QWEN3_DUMP_REL_PATH)
}

/// Return the absolute path for a dump file given its crate-relative path, or None if absent.
fn dump_path_for(rel: &str) -> Option<std::path::PathBuf> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    if p.exists() {
        Some(p)
    } else {
        None
    }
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

mod tests_smoke;
mod block_format;
mod round_trips;
mod format_select;
mod selection_pass;
mod qproj_cpu;
mod q_subspace;
mod tests_statistics;
mod tests_curve;
#[cfg(feature = "cuda")]
mod tests_cuda_match;
#[cfg(feature = "cuda")]
mod tests_r16_qproj;
mod tests_attention_error;
mod tests_sweep;
mod tests_candidate_curve;
mod tests_r16_dump;
mod tests_qproj_k;

use tests_smoke::*;
use block_format::*;
use round_trips::*;
use format_select::*;
use selection_pass::*;
use qproj_cpu::*;
use q_subspace::*;
use tests_statistics::*;
use tests_curve::*;
use tests_cuda_match::*;
use tests_r16_qproj::*;
use tests_attention_error::*;
use tests_sweep::*;
use tests_candidate_curve::*;
use tests_r16_dump::*;
use tests_qproj_k::*;
