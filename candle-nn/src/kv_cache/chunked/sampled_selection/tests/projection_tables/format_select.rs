//! block distances and the CPU format selection they drive.
//!
//! The CPU reference selection: `cosine_distance`, `normalized_l2_distance` and
//! `magnitude_weighted_distance` measure a block's error;
//! `select_best_passing_format`, `select_format_from_candidates(_k)` and
//! `apply_error_margin_block` pick the most aggressive format inside a
//! threshold; `level_candidates` takes each level's list from the production
//! profile; and the tag mappings translate the kernel's format tags.

use super::*;

/// Compute cosine distance between original and reconstructed values.
/// Returns a value in [0, 1]: 0 = identical, 1 = orthogonal / opposite.
/// Matches CUDA `cosine_loss`: uses sqrtf(a)*sqrtf(b), clamp cos_sim to [0,1].
///
/// Accumulates per-element products then reduces via a binary tree matching
/// the CUDA `__shfl_xor_sync` pattern (offsets 16, 8, 4, 2, 1).  This
/// ensures the floating-point addition order is identical, producing
/// bit-identical sums despite IEEE 754 non-associativity.
pub(super) fn cosine_distance(orig: &[f32; SELECT_BLOCK], recon: &[f32; SELECT_BLOCK]) -> f32 {
    // Per-lane products (matches __fmul_rn in CUDA)
    let mut dot_arr = [0.0f32; SELECT_BLOCK];
    let mut nx2_arr = [0.0f32; SELECT_BLOCK];
    let mut nr2_arr = [0.0f32; SELECT_BLOCK];
    for i in 0..SELECT_BLOCK {
        dot_arr[i] = orig[i] * recon[i];
        nx2_arr[i] = orig[i] * orig[i];
        nr2_arr[i] = recon[i] * recon[i];
    }

    // XOR tree reduction (matches __shfl_xor_sync offsets 16, 8, 4, 2, 1)
    fn shfl_xor_tree_sum(vals: &mut [f32; SELECT_BLOCK]) {
        let mut offset = SELECT_BLOCK / 2; // 16
        while offset > 0 {
            for i in 0..SELECT_BLOCK {
                let partner = i ^ offset;
                if partner > i {
                    let sum = vals[i] + vals[partner];
                    let sum2 = vals[partner] + vals[i];
                    vals[i] = sum;
                    vals[partner] = sum2;
                }
            }
            offset >>= 1;
        }
    }
    shfl_xor_tree_sum(&mut dot_arr);
    shfl_xor_tree_sum(&mut nx2_arr);
    shfl_xor_tree_sum(&mut nr2_arr);

    let dot = dot_arr[0];
    let norm_x2 = nx2_arr[0];
    let norm_r2 = nr2_arr[0];

    if norm_x2 == 0.0 {
        return 0.0;
    }
    if norm_r2 == 0.0 {
        return 1.0;
    }
    let cos_sim = dot / (norm_x2.sqrt() * norm_r2.sqrt());
    let cos_sim = cos_sim.clamp(0.0, 1.0);
    1.0 - cos_sim
}

pub(super) fn normalized_l2_distance(orig: &[f32; SELECT_BLOCK], recon: &[f32; SELECT_BLOCK]) -> f32 {
    const EPS: f32 = 1.0e-8;
    let mut err2 = 0.0f32;
    let mut norm_x2 = 0.0f32;
    for i in 0..SELECT_BLOCK {
        let diff = orig[i] - recon[i];
        err2 += diff * diff;
        norm_x2 += orig[i] * orig[i];
    }
    if norm_x2 <= EPS {
        return 0.0;
    }
    err2 / (norm_x2 + EPS)
}

/// Magnitude-weighted error metric for K blocks.
///
/// Σ(K - K̂)² · K² / Σ(K²)
///
/// Upweights errors in high-magnitude dimensions — the ones carrying name
/// identity, gender signal, and other features that dominate Q·K dot products.
/// A block where error is concentrated in the top-magnitude elements scores
/// much higher than under cosine distance; uniform error scores about the same.
pub(super) fn magnitude_weighted_distance(orig: &[f32; SELECT_BLOCK], recon: &[f32; SELECT_BLOCK]) -> f32 {
    // Per-lane products in f32, matching GPU __fmul_rn calls.
    let mut werr_arr = [0.0f32; SELECT_BLOCK];
    let mut nx2_arr = [0.0f32; SELECT_BLOCK];
    for i in 0..SELECT_BLOCK {
        let e = orig[i] - recon[i];
        werr_arr[i] = (e * e) * (orig[i] * orig[i]);
        nx2_arr[i] = orig[i] * orig[i];
    }

    // XOR-tree reduction matching GPU __shfl_xor_sync pattern.
    fn shfl_xor_tree_sum(vals: &mut [f32; SELECT_BLOCK]) {
        let mut offset = SELECT_BLOCK / 2;
        while offset > 0 {
            for i in 0..SELECT_BLOCK {
                let partner = i ^ offset;
                if partner > i {
                    let sum = vals[i] + vals[partner];
                    let sum2 = vals[partner] + vals[i];
                    vals[i] = sum;
                    vals[partner] = sum2;
                }
            }
            offset >>= 1;
        }
    }
    shfl_xor_tree_sum(&mut werr_arr);
    shfl_xor_tree_sum(&mut nx2_arr);

    let weighted_err = werr_arr[0];
    let norm_x2 = nx2_arr[0];

    if norm_x2 == 0.0 {
        return 0.0;
    }
    weighted_err / norm_x2
}

pub(super) fn select_best_passing_format(
    block: &[f32; SELECT_BLOCK],
    candidates: &[BlockFormat],
    threshold: f32,
    is_key: bool,
) -> BlockFormat {
    let mut ordered_cands: Vec<BlockFormat> = candidates.iter().copied().collect();
    if ordered_cands.is_empty() {
        return BlockFormat::F16;
    }
    ordered_cands.sort_by(|a, b| {
        a.bits_per_elem()
            .partial_cmp(&b.bits_per_elem())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.table_index().cmp(&b.table_index()))
    });

    let default_fmt = *ordered_cands.first().unwrap_or(&BlockFormat::F16);
    let mut best_passing: Option<(BlockFormat, f32)> = None;
    let mut least_error: Option<(BlockFormat, f32)> = None;

    for fmt in ordered_cands {
        let dist = if matches!(fmt, BlockFormat::F16 | BlockFormat::BF16) {
            0.0
        } else {
            let recon = fmt.apply_quant(block);
            if is_key {
                let recon_adj = apply_error_margin_block(block, &recon, ERROR_MARGIN_ABS);
                magnitude_weighted_distance(block, &recon_adj)
            } else {
                normalized_l2_distance(block, &recon)
            }
        };

        let better_least_error = match least_error {
            Some((best_fmt, best_dist)) => {
                dist < best_dist
                    || (dist == best_dist
                        && (fmt.bits_per_elem() < best_fmt.bits_per_elem()
                            || (fmt.bits_per_elem() == best_fmt.bits_per_elem()
                                && fmt.table_index() < best_fmt.table_index())))
            }
            None => true,
        };
        if better_least_error {
            least_error = Some((fmt, dist));
        }

        if dist <= threshold {
            let better = match best_passing {
                Some((best_fmt, best_dist)) => {
                    let fmt_bpe = fmt.bits_per_elem();
                    let best_bpe = best_fmt.bits_per_elem();
                    fmt_bpe < best_bpe
                        || (fmt_bpe == best_bpe
                            && (dist < best_dist
                                || (dist == best_dist
                                    && fmt.table_index() < best_fmt.table_index())))
                }
                None => true,
            };
            if better {
                best_passing = Some((fmt, dist));
            }
        }
    }

    best_passing
        .or(least_error)
        .map(|(fmt, _)| fmt)
        .unwrap_or(default_fmt)
}

/// K-specific format selection using magnitude-weighted distance.
pub(super) fn select_format_from_candidates_k(
    block: &[f32; SELECT_BLOCK],
    candidates: &[BlockFormat],
    threshold: f32,
) -> BlockFormat {
    select_best_passing_format(block, candidates, threshold, true)
}

/// Select the most aggressive format whose normalized L2 error is within `threshold`.
/// Returns `BF16` if no candidate passes (V uses BF16 as full-precision format).
pub(super) fn select_format(block: &[f32; SELECT_BLOCK], threshold: f32) -> BlockFormat {
    select_format_with_error(block, threshold).0
}

/// Like select_format but also returns the achieved normalized L2 error.
pub(super) fn select_format_with_error(block: &[f32; SELECT_BLOCK], threshold: f32) -> (BlockFormat, f32) {
    for &(fmt, round_trip) in CANDIDATES {
        let recon = round_trip(block);
        let dist = normalized_l2_distance(block, &recon);
        if dist <= threshold {
            return (fmt, dist);
        }
    }
    (BlockFormat::BF16, 0.0)
}

// Redesigned threshold curve  — test-driven specification

/// Proposed replacement for COSINE_THRESHOLDS.
///
/// Key observations driving the redesign:
///
///   1. ZERO-PAD FLOOR (18.8% free)
///      The partial last chunk (token_start=96) covers positions 96–127 but only
///      8 tokens were generated; positions 104–127 are genuinely zero.  These
///      768 zero blocks per chunk (75% of the last chunk) always pass Q2_0 at
///      cosine_distance=0.  They account for the permanent 18.8% Q2_0 floor and
///      do NOT represent real activation data.
///
///   2. Q4_0 CLIFF IN THE CURRENT CURVE
///      With the old thresholds 0.001–0.005 the Q4_0 fraction jumps from ~1%
///      to ~37% in one step.  The non-zero block Q4_0 distribution has mode
///      near 0.006; thresholds must span 0.002–0.016 to cover it evenly.
///
///   3. ATTENTION-SINK PROTECTION
///      Chunk with token_start=0 holds positions 0–31.  Positions 0–3 are known
///      attention sinks (100x+ mean attention weight per StreamingLLM / SinkCache
///      research).  A quantisation error there propagates to every subsequent
///      query.  Sink protection (threshold divisor) has been removed; all chunks
///      use the base threshold uniformly.
///
///   4. COMPRESSION CEILING
///      Current C9=0.10 stops before Q2_0 enters non-zero blocks.  Raising to
///      0.15 pushes ~30–40% of non-zero blocks to Q2_0, yielding 5.2–5.5× CR
///      while remaining above the empirical coherence floor (~8 dB SNR).
///
/// Tier design — empirically calibrated against the Q8_0 cosine-distance distribution:
///   K_mean = 0.000018  K_p95 = 0.000054  K_max ≈ 0.000099
///   V_mean = 0.000014  V_p95 = 0.000031  V_max ≈ 0.000099
///
///   C0–C2  quality   — thresholds inside Q8_0 distribution → BF16 backstop actively used
///                      C0: below V_mean (~70% BF16, true reference)
///                      C1: between mean and p95 (~30% BF16, near-lossless blend)
///                      C2: between p95 and max (~5% BF16, practical Q8_0 mode)
///   C3–C6  sweet     — 4 evenly-separated CR steps; SNR 17–36 dB
///   C7–C9  compress  — maximise CR; C7 threshold set at p95+0.006 for distribution headroom
/// K thresholds — magnitude-weighted distance metric.
///
/// Calibrated via binary search to produce the same per-head K BPE as the
/// previous cosine-distance thresholds.  The magnitude-weighted metric
/// Σ(K-K̂)²·K² / Σ(K²) upweights high-magnitude dimensions that carry
/// name/gender/entity identity signals, causing blocks with concentrated
/// error in those dims to be bumped to more conservative formats.
///
/// Note: thresholds are NOT monotonic across levels because each level has
/// a different candidate list. The resulting BPE is monotonically decreasing.
///
/// The actual threshold table and per-level candidate ladder are imported from
/// the shared production adaptive profile so the analysis harness cannot drift.

/// Format selection (sink protection removed; all chunks use the base threshold).
pub(super) fn select_format_sink_aware(
    block: &[f32; SELECT_BLOCK],
    base_threshold: f32,
    _token_start: usize,
) -> BlockFormat {
    select_format(block, base_threshold)
}

// CUDA kernel vs CPU model comparison test

/// Map a CUDA kernel format tag (integer) back to a [`BlockFormat`].
/// Codes match SELECT_FMT_* defines in select_kv_format.cuh (GgmlDType-aligned).
/// Returns `BlockFormat::F16` for any unknown tag.
#[cfg(feature = "cuda")]
pub(super) fn tag_to_block_format(tag: i32) -> BlockFormat {
    match tag {
        1 => BlockFormat::F16,    // SELECT_FMT_F16
        2 => BlockFormat::BF16,   // SELECT_FMT_BF16
        7 => BlockFormat::Q8_0,   // SELECT_FMT_Q8_0
        8 => BlockFormat::Q8_1,   // SELECT_FMT_Q8_1
        10 => BlockFormat::Q8_KS, // SELECT_FMT_Q8_KS
        15 => BlockFormat::Q4_0,  // SELECT_FMT_Q4_0
        16 => BlockFormat::Q4_1,  // SELECT_FMT_Q4_1
        18 => BlockFormat::Q4_KS, // SELECT_FMT_Q4_KS
        19 => BlockFormat::Q3_0,  // SELECT_FMT_Q3_0
        20 => BlockFormat::Q3_1,  // SELECT_FMT_Q3_1
        22 => BlockFormat::Q2_0,  // SELECT_FMT_Q2_0
        23 => BlockFormat::Q2_1,  // SELECT_FMT_Q2_1
        25 => BlockFormat::Q2_S,  // SELECT_FMT_Q2_S
        26 => BlockFormat::Q2_A,  // SELECT_FMT_Q2_A
        27 => BlockFormat::Q1_S,  // SELECT_FMT_Q1_S
        28 => BlockFormat::Q0_V,  // SELECT_FMT_Q0_V
        29 => BlockFormat::Q1_A,  // SELECT_FMT_Q1_A
        30 => BlockFormat::Q0_X,  // SELECT_FMT_Q0_X
        31 => BlockFormat::Q0_M2, // SELECT_FMT_Q0_M2
        32 => BlockFormat::Q0_M4, // SELECT_FMT_Q0_M4
        33 => BlockFormat::Q0,    // SELECT_FMT_Q0
        _ => BlockFormat::F16,    // unknown
    }
}

/// Format-ladder step distance: number of positions between two formats.
/// F16 and BF16 are both "float fallback" so distance between them is 0.
#[cfg(feature = "cuda")]
pub(super) fn ladder_distance(a: BlockFormat, b: BlockFormat) -> usize {
    let is_float = |f: BlockFormat| matches!(f, BlockFormat::F16 | BlockFormat::BF16);
    if is_float(a) && is_float(b) {
        return 0;
    }
    // Ordered least-aggressive → most-aggressive
    let rank = |f: BlockFormat| match f {
        BlockFormat::F16 | BlockFormat::BF16 => 0usize,
        BlockFormat::Q8_KS => 1,
        BlockFormat::Q8_1 => 2,
        BlockFormat::Q8_0 => 3,
        BlockFormat::Q4_KS => 4,
        BlockFormat::Q4_1 => 5,
        BlockFormat::Q4_0 => 6,
        BlockFormat::Q3_1 => 7,
        BlockFormat::Q3_0 => 10,
        BlockFormat::Q2_1 => 11,
        BlockFormat::Q2_A => 12,
        BlockFormat::Q2_S => 13,
        BlockFormat::Q2_0 => 14,
        BlockFormat::Q0_M4 => 15,
        BlockFormat::Q1_S => 16,
        BlockFormat::Q0_M2 => 17,
        BlockFormat::Q0_V => 18,
        BlockFormat::Q1_A => 19,
        BlockFormat::Q0_X => 20,
        BlockFormat::Q0 => 21,
    };
    rank(a).abs_diff(rank(b))
}

// New candidate-list compression curve model

/// Select the most aggressive format from a candidate list whose cosine distance
/// is within `threshold`.  Only evaluates quantized entries; float entries are
/// skipped.  Returns the selected `BlockFormat`, or the float fallback format
/// if no quantized candidate passes.
///
/// Candidates are sorted ascending by BPE (best compression first).  The first
/// format that passes the threshold is returned immediately — no need to
/// evaluate the rest since later candidates have equal or higher BPE.
/// Low-value error margin: absolute dead-zone (matches CUDA ERROR_MARGIN_ABS).
/// Subtracts a fixed dead-zone from per-element absolute error before computing
/// the loss metric, so near-zero values don't inflate relative error.

/// Apply dead-zone error margin to a reconstructed block.
/// For each element, shrinks |orig - recon| by `margin`, clamping at zero,
/// returning an adjusted recon that is closer to orig for small differences.
pub(super) fn apply_error_margin_block(
    orig: &[f32; SELECT_BLOCK],
    recon: &[f32; SELECT_BLOCK],
    margin: f32,
) -> [f32; SELECT_BLOCK] {
    let mut adj = [0.0f32; SELECT_BLOCK];
    for i in 0..SELECT_BLOCK {
        let diff = orig[i] - recon[i];
        let abs_diff = diff.abs();
        let adj_diff = (abs_diff - margin).max(0.0);
        adj[i] = orig[i] - adj_diff.copysign(diff);
    }
    adj
}

pub(super) fn select_format_from_candidates(
    block: &[f32; SELECT_BLOCK],
    candidates: &[BlockFormat],
    threshold: f32,
) -> BlockFormat {
    select_best_passing_format(block, candidates, threshold, false)
}

pub(super) fn block_format_from_kv(fmt: KvFormat) -> BlockFormat {
    use BlockFormat::*;

    match fmt {
        KvFormat::Float(candle::DType::F16) => F16,
        KvFormat::Float(candle::DType::BF16) => BF16,
        KvFormat::Quantized(QuantFormat::Q8_KS) => Q8_KS,
        KvFormat::Quantized(QuantFormat::Q8_1) => Q8_1,
        KvFormat::Quantized(QuantFormat::Q8_0) => Q8_0,
        KvFormat::Quantized(QuantFormat::Q4_KS) => Q4_KS,
        KvFormat::Quantized(QuantFormat::Q4_1) => Q4_1,
        KvFormat::Quantized(QuantFormat::Q4_0) => Q4_0,
        KvFormat::Quantized(QuantFormat::Q3_1) => Q3_1,
        KvFormat::Quantized(QuantFormat::Q3_0) => Q3_0,
        KvFormat::Quantized(QuantFormat::Q2_1) => Q2_1,
        KvFormat::Quantized(QuantFormat::Q2_A) => Q2_A,
        KvFormat::Quantized(QuantFormat::Q2_S) => Q2_S,
        KvFormat::Quantized(QuantFormat::Q2_0) => Q2_0,
        KvFormat::Quantized(QuantFormat::Q1_S) => Q1_S,
        KvFormat::Quantized(QuantFormat::Q0_V) => Q0_V,
        KvFormat::Quantized(QuantFormat::Q1_A) => Q1_A,
        KvFormat::Quantized(QuantFormat::Q0_X) => Q0_X,
        KvFormat::Quantized(QuantFormat::Q0_M2) => Q0_M2,
        KvFormat::Quantized(QuantFormat::Q0_M4) => Q0_M4,
        KvFormat::Quantized(QuantFormat::Q0) => Q0,
        KvFormat::Quantized(QuantFormat::Q0_V) => Q0_V,
        KvFormat::Quantized(QuantFormat::Q1_A) => Q1_A,
        KvFormat::Quantized(QuantFormat::Q0_X) => Q0_X,
        KvFormat::Quantized(QuantFormat::Q0_M2) => Q0_M2,
        KvFormat::Quantized(QuantFormat::Q0_M4) => Q0_M4,
        other => panic!("unsupported production candidate in table harness: {other:?}"),
    }
}

#[cfg(feature = "cuda")]
pub(super) fn sample_format_from_block(fmt: BlockFormat) -> SampleFormat {
    match fmt {
        BlockFormat::F16 => SampleFormat::F16,
        BlockFormat::BF16 => SampleFormat::BF16,
        BlockFormat::Q8_KS => SampleFormat::Q8KS,
        BlockFormat::Q8_1 => SampleFormat::Q8_1,
        BlockFormat::Q8_0 => SampleFormat::Q8_0,
        BlockFormat::Q4_KS => SampleFormat::Q4KS,
        BlockFormat::Q4_1 => SampleFormat::Q4_1,
        BlockFormat::Q4_0 => SampleFormat::Q4_0,
        BlockFormat::Q3_1 => SampleFormat::Q3_1,
        BlockFormat::Q3_0 => SampleFormat::Q3_0,
        BlockFormat::Q2_1 => SampleFormat::Q2_1,
        BlockFormat::Q2_A => SampleFormat::Q2A,
        BlockFormat::Q2_S => SampleFormat::Q2S,
        BlockFormat::Q2_0 => SampleFormat::Q2_0,
        BlockFormat::Q1_S => SampleFormat::Q1S,
        BlockFormat::Q0 => SampleFormat::Q0,
        BlockFormat::Q0_V => SampleFormat::Q0_V,
        BlockFormat::Q1_A => SampleFormat::Q1_A,
        BlockFormat::Q0_X => SampleFormat::Q0_X,
        BlockFormat::Q0_M2 => SampleFormat::Q0_M2,
        BlockFormat::Q0_M4 => SampleFormat::Q0_M4,
    }
}

#[cfg(feature = "cuda")]
pub(super) fn block_format_from_sample(fmt: SampleFormat) -> BlockFormat {
    match fmt {
        SampleFormat::F16 => BlockFormat::F16,
        SampleFormat::BF16 => BlockFormat::BF16,
        SampleFormat::Q8KS => BlockFormat::Q8_KS,
        SampleFormat::Q8_1 => BlockFormat::Q8_1,
        SampleFormat::Q8_0 => BlockFormat::Q8_0,
        SampleFormat::Q4KS => BlockFormat::Q4_KS,
        SampleFormat::Q4_1 => BlockFormat::Q4_1,
        SampleFormat::Q4_0 => BlockFormat::Q4_0,
        SampleFormat::Q3_1 => BlockFormat::Q3_1,
        SampleFormat::Q3_0 => BlockFormat::Q3_0,
        SampleFormat::Q2_1 => BlockFormat::Q2_1,
        SampleFormat::Q2A => BlockFormat::Q2_A,
        SampleFormat::Q2S => BlockFormat::Q2_S,
        SampleFormat::Q2_0 => BlockFormat::Q2_0,
        SampleFormat::Q1S => BlockFormat::Q1_S,
        SampleFormat::Q0_V => BlockFormat::Q0_V,
        SampleFormat::Q0_M => BlockFormat::Q0_M,
        SampleFormat::Q0_X => BlockFormat::Q0_X,
        SampleFormat::Q0_M2 => BlockFormat::Q0_M2,
        SampleFormat::Q0_M4 => BlockFormat::Q0_M4,
        SampleFormat::Q0 => BlockFormat::Q0,
    }
}

/// Per-level candidate lists are sourced directly from the shared production profile.
pub(super) fn level_candidates() -> Vec<(Vec<BlockFormat>, Vec<BlockFormat>)> {
    (0..11)
        .map(|level| {
            let (k_candidates, v_candidates) =
                CompressionPolicy::production_candidates(level as u8);
            (
                k_candidates.into_iter().map(block_format_from_kv).collect(),
                v_candidates.into_iter().map(block_format_from_kv).collect(),
            )
        })
        .collect()
}
