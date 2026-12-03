//! one pass collecting block formats and quality, and the per-head reductions.
//!
//! `collect_formats_and_stats` assigns every block a format and gathers its
//! quality in one pass (`SelectionPassTiming`), with `collect_block_formats`
//! and `curve_level_stats_v2`; the reductions apply a worst case per chunk or
//! per head, or a palette of four, and `compute_quality_metrics` /
//! `compute_quality_w1_p4` score what each reduction leaves.

use super::*;

/// Collect per-level statistics using the new per-level candidate lists.
/// Returns [k_stats, v_stats] for each level.
#[allow(dead_code)]
pub(super) fn curve_level_stats_v2(
    chunks: &[ChunkData],
    num_blocks_per_chunk: usize,
    k_threshold: f32,
    v_threshold: f32,
    k_candidates: &[BlockFormat],
    v_candidates: &[BlockFormat],
) -> [CurveStat; 2] {
    let mut s: [CurveStat; 2] = Default::default();
    for chunk in chunks {
        for b in 0..num_blocks_per_chunk {
            let start = b * SELECT_BLOCK;
            let end = start + SELECT_BLOCK;

            // Sink-aware thresholds
            let kt = k_threshold;
            let vt = v_threshold;

            if end <= chunk.k.len() {
                let blk: [f32; SELECT_BLOCK] = chunk.k[start..end].try_into().unwrap();
                let fmt = select_format_from_candidates_k(&blk, k_candidates, kt);
                s[0].push(&blk, fmt);
            }
            if end <= chunk.v.len() {
                let blk: [f32; SELECT_BLOCK] = chunk.v[start..end].try_into().unwrap();
                let fmt = select_format_from_candidates(&blk, v_candidates, vt);
                s[1].push(&blk, fmt);
            }
        }
    }
    s
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SelectionPassTiming {
    pub(super) qrel_mask: Duration,
    pub(super) block_select: Duration,
    pub(super) stats_fold: Duration,
}

/// Combined: collects block-level format assignments AND quality stats in one pass.
/// Returns ([k_stats, v_stats], k_block_fmts, v_block_fmts).
/// This replaces calling both `curve_level_stats_v2` and `collect_block_formats` separately.
pub(super) fn collect_formats_and_stats(
    chunks: &[ChunkData],
    blocks_per_chunk: usize,
    k_threshold: f32,
    v_threshold: f32,
    k_high_threshold: f32,
    k_low_threshold: f32,
    v_high_threshold: f32,
    v_low_threshold: f32,
    k_candidates: &[BlockFormat],
    v_candidates: &[BlockFormat],
    q_relevance_split: Option<f32>,
    gpu_selector: Option<&GpuSelector>,
) -> (
    [CurveStat; 2],
    [CurveStat; 2],
    [CurveStat; 2],
    Vec<BlockFormat>,
    Vec<BlockFormat>,
    Vec<bool>,
    SelectionPassTiming,
) {
    let qrel_mask_start = Instant::now();
    let mut qrel_hi_mask = Vec::with_capacity(chunks.len() * blocks_per_chunk);
    for chunk in chunks {
        for b in 0..blocks_per_chunk {
            let start = b * SELECT_BLOCK;
            let end = start + SELECT_BLOCK;
            if end <= chunk.k.len() {
                let blk: [f32; SELECT_BLOCK] = chunk.k[start..end].try_into().unwrap();
                let is_high = if let Some(split) = q_relevance_split {
                    let rel = if let Some(q) = chunk.q.as_ref() {
                        if end <= q.len() {
                            let q_blk: [f32; SELECT_BLOCK] = q[start..end].try_into().unwrap();
                            cpu_block_relevance(&blk, &q_blk)
                        } else {
                            blk.iter().map(|&x| x * x).sum::<f32>() / SELECT_BLOCK as f32
                        }
                    } else {
                        blk.iter().map(|&x| x * x).sum::<f32>() / SELECT_BLOCK as f32
                    };
                    rel >= split
                } else {
                    false
                };
                qrel_hi_mask.push(is_high);
            }
        }
    }
    let qrel_mask_time = qrel_mask_start.elapsed();

    #[cfg(feature = "cuda")]
    if let Some(gpu) = gpu_selector {
        let k_sample_candidates: Vec<SampleFormat> = k_candidates
            .iter()
            .copied()
            .map(sample_format_from_block)
            .collect();
        let v_sample_candidates: Vec<SampleFormat> = v_candidates
            .iter()
            .copied()
            .map(sample_format_from_block)
            .collect();
        let select_start = Instant::now();
        let (k_selected, v_selected) = gpu
            .select_block_formats(
                &k_sample_candidates,
                &v_sample_candidates,
                k_high_threshold,
                k_low_threshold,
                v_high_threshold,
                v_low_threshold,
            )
            .expect("CUDA paged selection failed");
        let block_select_time = select_start.elapsed();

        let k_fmts: Vec<BlockFormat> = k_selected
            .into_iter()
            .map(block_format_from_sample)
            .collect();
        let v_fmts: Vec<BlockFormat> = v_selected
            .into_iter()
            .map(block_format_from_sample)
            .collect();

        let stats_fold_start = Instant::now();
        let mut s: [CurveStat; 2] = Default::default();
        let mut s_hi: [CurveStat; 2] = Default::default();
        let mut s_lo: [CurveStat; 2] = Default::default();
        let mut k_idx = 0usize;
        let mut v_idx = 0usize;

        for chunk in chunks {
            for b in 0..blocks_per_chunk {
                let start = b * SELECT_BLOCK;
                let end = start + SELECT_BLOCK;
                if end <= chunk.k.len() {
                    let blk: [f32; SELECT_BLOCK] = chunk.k[start..end].try_into().unwrap();
                    let fmt = k_fmts[k_idx];
                    let is_high = qrel_hi_mask.get(k_idx).copied().unwrap_or(false);
                    s[0].push(&blk, fmt);
                    if is_high {
                        s_hi[0].push(&blk, fmt);
                    } else {
                        s_lo[0].push(&blk, fmt);
                    }
                    k_idx += 1;
                }
                if end <= chunk.v.len() {
                    let blk: [f32; SELECT_BLOCK] = chunk.v[start..end].try_into().unwrap();
                    let fmt = v_fmts[v_idx];
                    let is_high = qrel_hi_mask.get(v_idx).copied().unwrap_or(false);
                    s[1].push(&blk, fmt);
                    if is_high {
                        s_hi[1].push(&blk, fmt);
                    } else {
                        s_lo[1].push(&blk, fmt);
                    }
                    v_idx += 1;
                }
            }
        }
        let stats_fold_time = stats_fold_start.elapsed();

        return (
            s,
            s_hi,
            s_lo,
            k_fmts,
            v_fmts,
            qrel_hi_mask,
            SelectionPassTiming {
                qrel_mask: qrel_mask_time,
                block_select: block_select_time,
                stats_fold: stats_fold_time,
            },
        );
    }

    let loop_start = Instant::now();
    let mut s: [CurveStat; 2] = Default::default();
    let mut s_hi: [CurveStat; 2] = Default::default();
    let mut s_lo: [CurveStat; 2] = Default::default();
    let mut k_fmts = Vec::with_capacity(chunks.len() * blocks_per_chunk);
    let mut v_fmts = Vec::with_capacity(chunks.len() * blocks_per_chunk);
    let mut qrel_idx = 0usize;
    for chunk in chunks {
        let kt_base = k_threshold;
        let vt_base = v_threshold;
        let kt_hi = k_high_threshold;
        let kt_lo = k_low_threshold;
        let vt_hi = v_high_threshold;
        let vt_lo = v_low_threshold;
        for b in 0..blocks_per_chunk {
            let start = b * SELECT_BLOCK;
            let end = start + SELECT_BLOCK;
            let mut qrel_bucket: Option<bool> = None;
            let mut q_relevance = 0.0f32;
            if end <= chunk.k.len() {
                let blk: [f32; SELECT_BLOCK] = chunk.k[start..end].try_into().unwrap();
                let is_high = qrel_hi_mask.get(qrel_idx).copied().unwrap_or(false);
                qrel_bucket = q_relevance_split.map(|_| is_high);
                if q_relevance_split.is_some() {
                    q_relevance = if let Some(q) = chunk.q.as_ref() {
                        if end <= q.len() {
                            let q_blk: [f32; SELECT_BLOCK] = q[start..end].try_into().unwrap();
                            cpu_block_relevance(&blk, &q_blk)
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                }
                let kt = if let Some(split) = q_relevance_split {
                    qrel_threshold(
                        kt_lo,
                        kt_hi,
                        q_relevance,
                        0.0,
                        split,
                        K_QREL_GAMMAS[level.min(10)],
                    )
                } else {
                    kt_base
                };
                let fmt = select_format_from_candidates_k(&blk, k_candidates, kt);
                s[0].push(&blk, fmt);
                if is_high {
                    s_hi[0].push(&blk, fmt);
                } else {
                    s_lo[0].push(&blk, fmt);
                }
                k_fmts.push(fmt);
                qrel_idx += 1;
            }
            if end <= chunk.v.len() {
                let blk: [f32; SELECT_BLOCK] = chunk.v[start..end].try_into().unwrap();
                let vt = if let Some(split) = q_relevance_split {
                    qrel_threshold(
                        vt_lo,
                        vt_hi,
                        q_relevance,
                        0.0,
                        split,
                        V_QREL_GAMMAS[level.min(10)],
                    )
                } else {
                    vt_base
                };
                let fmt = select_format_from_candidates(&blk, v_candidates, vt);
                s[1].push(&blk, fmt);
                if qrel_bucket.unwrap_or(false) {
                    s_hi[1].push(&blk, fmt);
                } else {
                    s_lo[1].push(&blk, fmt);
                }
                v_fmts.push(fmt);
            }
        }
    }
    let block_select_time = loop_start.elapsed();
    (
        s,
        s_hi,
        s_lo,
        k_fmts,
        v_fmts,
        qrel_hi_mask,
        SelectionPassTiming {
            qrel_mask: qrel_mask_time,
            block_select: block_select_time,
            stats_fold: Duration::default(),
        },
    )
}

pub(super) fn sweep_single_side(
    chunks: &[ChunkData],
    num_blocks_per_chunk: usize,
    threshold: f32,
    candidates: &[BlockFormat],
    is_key: bool,
) -> (f64, f64, f64, f64) {
    let mut stat = CurveStat::default();
    for chunk in chunks {
        let data = if is_key { &chunk.k } else { &chunk.v };
        let t = threshold;
        for b in 0..num_blocks_per_chunk {
            let start = b * SELECT_BLOCK;
            let end = start + SELECT_BLOCK;
            if end <= data.len() {
                let blk: [f32; SELECT_BLOCK] = data[start..end].try_into().unwrap();
                let fmt = if is_key {
                    select_format_from_candidates_k(&blk, candidates, t)
                } else {
                    select_format_from_candidates(&blk, candidates, t)
                };
                stat.push(&blk, fmt);
            }
        }
    }
    (stat.bpe(), stat.snr_db(), stat.nrmse(), stat.p95())
}

// Reduction granularity comparison: per-chunk vs per-chunk-head

/// Given per-block format selections, apply worst-case reduction at chunk
/// granularity (512 blocks → 1 format) and return the effective BPE.
pub(super) fn reduce_per_chunk(block_fmts: &[BlockFormat], blocks_per_chunk: usize) -> f64 {
    let mut total_bpe = 0.0f64;
    let mut total_blocks = 0usize;
    for chunk_fmts in block_fmts.chunks(blocks_per_chunk) {
        // Worst-case: highest table_index = most conservative
        let worst = chunk_fmts
            .iter()
            .max_by_key(|f| f.table_index())
            .copied()
            .unwrap_or(BlockFormat::F16);
        total_bpe += worst.bits_per_elem() as f64 * chunk_fmts.len() as f64;
        total_blocks += chunk_fmts.len();
    }
    if total_blocks > 0 {
        total_bpe / total_blocks as f64
    } else {
        16.0
    }
}

/// Given per-block format selections, apply worst-case reduction at
/// per-head granularity (128 blocks → 1 format per head) and return
/// the effective BPE.
pub(super) fn reduce_per_head(
    block_fmts: &[BlockFormat],
    blocks_per_chunk: usize,
    blocks_per_head: usize,
) -> f64 {
    reduce_per_head_with_dist(block_fmts, blocks_per_chunk, blocks_per_head).0
}

/// Apply worst-case-per-head reduction and return the effective format for each block.
pub(super) fn apply_worst_case_reduction(
    block_fmts: &[BlockFormat],
    blocks_per_chunk: usize,
    blocks_per_head: usize,
) -> Vec<BlockFormat> {
    let mut out = Vec::with_capacity(block_fmts.len());
    for chunk_fmts in block_fmts.chunks(blocks_per_chunk) {
        for head_fmts in chunk_fmts.chunks(blocks_per_head) {
            let worst = head_fmts
                .iter()
                .max_by_key(|f| f.table_index())
                .copied()
                .unwrap_or(BlockFormat::F16);
            out.extend(std::iter::repeat(worst).take(head_fmts.len()));
        }
    }
    out
}

/// Compute quality metrics (SNR, NRMSE, cos_p95) for a given set of blocks
/// using the specified effective formats (post-reduction).
#[allow(dead_code)]
pub(super) fn compute_quality_metrics(
    chunks: &[ChunkData],
    blocks_per_chunk: usize,
    effective_fmts: &[BlockFormat],
    is_key: bool,
) -> (f64, f64, f64) {
    // SNR, NRMSE, cos_p95
    let mut sig = 0.0f64;
    let mut noise = 0.0f64;
    let mut cos_dists: Vec<f32> = Vec::new();
    let mut blk_idx = 0usize;
    for chunk in chunks {
        let data = if is_key { &chunk.k } else { &chunk.v };
        for b in 0..blocks_per_chunk {
            let start = b * SELECT_BLOCK;
            let end = start + SELECT_BLOCK;
            if end <= data.len() && blk_idx < effective_fmts.len() {
                let blk: [f32; SELECT_BLOCK] = data[start..end].try_into().unwrap();
                let fmt = effective_fmts[blk_idx];
                let recon = fmt.apply_quant(&blk);
                let cd = cosine_distance(&blk, &recon);
                cos_dists.push(cd);
                for (&x, &xh) in blk.iter().zip(recon.iter()) {
                    sig += (x as f64) * (x as f64);
                    noise += ((x - xh) as f64) * ((x - xh) as f64);
                }
            }
            blk_idx += 1;
        }
    }
    let snr_db = if noise > 1e-30 {
        10.0 * (sig / noise).log10()
    } else {
        f64::INFINITY
    };
    let nrmse = if sig > 1e-30 {
        (noise / sig).sqrt()
    } else {
        0.0
    };
    cos_dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let cos_p95 = if cos_dists.len() > 0 {
        let idx = ((cos_dists.len() as f64) * 0.95) as usize;
        cos_dists[idx.min(cos_dists.len() - 1)] as f64
    } else {
        0.0
    };
    (snr_db, nrmse, cos_p95)
}

/// Compute quality metrics for BOTH worst-case and palette-4 reduction in a single pass.
/// Returns ((w1_snr, w1_nrmse, w1_cos_p95), (p4_snr, p4_nrmse, p4_cos_p95)).
/// This avoids iterating all blocks twice (once for w1, once for p4).
pub(super) fn compute_quality_w1_p4(
    chunks: &[ChunkData],
    blocks_per_chunk: usize,
    w1_fmts: &[BlockFormat],
    p4_fmts: &[BlockFormat],
    is_key: bool,
) -> ((f64, f64, f64), (f64, f64, f64)) {
    let mut w1_sig = 0.0f64;
    let mut w1_noise = 0.0f64;
    let mut w1_cos: Vec<f32> = Vec::new();
    let mut p4_sig = 0.0f64;
    let mut p4_noise = 0.0f64;
    let mut p4_cos: Vec<f32> = Vec::new();
    let mut blk_idx = 0usize;
    for chunk in chunks {
        let data = if is_key { &chunk.k } else { &chunk.v };
        for b in 0..blocks_per_chunk {
            let start = b * SELECT_BLOCK;
            let end = start + SELECT_BLOCK;
            if end <= data.len() && blk_idx < w1_fmts.len() {
                let blk: [f32; SELECT_BLOCK] = data[start..end].try_into().unwrap();
                // Signal power (same for both)
                let mut blk_sig = 0.0f64;
                for &x in blk.iter() {
                    blk_sig += (x as f64) * (x as f64);
                }
                w1_sig += blk_sig;
                p4_sig += blk_sig;

                let w1_fmt = w1_fmts[blk_idx];
                let p4_fmt = p4_fmts[blk_idx];

                // If both reductions give the same format, compute quant once
                if w1_fmt == p4_fmt {
                    let recon = w1_fmt.apply_quant(&blk);
                    let cd = cosine_distance(&blk, &recon);
                    w1_cos.push(cd);
                    p4_cos.push(cd);
                    let mut n = 0.0f64;
                    for (&x, &xh) in blk.iter().zip(recon.iter()) {
                        n += ((x - xh) as f64) * ((x - xh) as f64);
                    }
                    w1_noise += n;
                    p4_noise += n;
                } else {
                    // Different formats — compute both
                    let w1_recon = w1_fmt.apply_quant(&blk);
                    let w1_cd = cosine_distance(&blk, &w1_recon);
                    w1_cos.push(w1_cd);
                    for (&x, &xh) in blk.iter().zip(w1_recon.iter()) {
                        w1_noise += ((x - xh) as f64) * ((x - xh) as f64);
                    }
                    let p4_recon = p4_fmt.apply_quant(&blk);
                    let p4_cd = cosine_distance(&blk, &p4_recon);
                    p4_cos.push(p4_cd);
                    for (&x, &xh) in blk.iter().zip(p4_recon.iter()) {
                        p4_noise += ((x - xh) as f64) * ((x - xh) as f64);
                    }
                }
            }
            blk_idx += 1;
        }
    }
    let make_result = |sig: f64, noise: f64, mut cos: Vec<f32>| -> (f64, f64, f64) {
        let snr = if noise > 1e-30 {
            10.0 * (sig / noise).log10()
        } else {
            f64::INFINITY
        };
        let nrmse = if sig > 1e-30 {
            (noise / sig).sqrt()
        } else {
            0.0
        };
        cos.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p95 = if !cos.is_empty() {
            let idx = ((cos.len() as f64) * 0.95) as usize;
            cos[idx.min(cos.len() - 1)] as f64
        } else {
            0.0
        };
        (snr, nrmse, p95)
    };
    (
        make_result(w1_sig, w1_noise, w1_cos),
        make_result(p4_sig, p4_noise, p4_cos),
    )
}

/// Same as `reduce_per_head` but also returns format distribution counts
/// (number of HEADS assigned each format, indexed by `table_index()`).
pub(super) fn reduce_per_head_with_dist(
    block_fmts: &[BlockFormat],
    blocks_per_chunk: usize,
    blocks_per_head: usize,
) -> (f64, [usize; 16]) {
    let mut total_bpe = 0.0f64;
    let mut total_blocks = 0usize;
    let mut head_counts = [0usize; 16]; // indexed by table_index (0..16)
    for chunk_fmts in block_fmts.chunks(blocks_per_chunk) {
        for head_fmts in chunk_fmts.chunks(blocks_per_head) {
            let worst = head_fmts
                .iter()
                .max_by_key(|f| f.table_index())
                .copied()
                .unwrap_or(BlockFormat::F16);
            total_bpe += worst.bits_per_elem() as f64 * head_fmts.len() as f64;
            total_blocks += head_fmts.len();
            head_counts[worst.table_index()] += 1;
        }
    }
    let bpe = if total_blocks > 0 {
        total_bpe / total_blocks as f64
    } else {
        16.0
    };
    (bpe, head_counts)
}

#[cfg(feature = "cuda")]
pub(super) fn reduce_head_tags_with_dist(
    head_tags: &[BlockFormat],
    blocks_per_head: usize,
) -> (f64, [usize; 16]) {
    let mut total_bpe = 0.0f64;
    let mut head_counts = [0usize; 16];
    for &fmt in head_tags {
        total_bpe += fmt.bits_per_elem() as f64 * blocks_per_head as f64;
        head_counts[fmt.table_index()] += 1;
    }
    let total_blocks = head_tags.len() * blocks_per_head;
    let bpe = if total_blocks > 0 {
        total_bpe / total_blocks as f64
    } else {
        16.0
    };
    (bpe, head_counts)
}

#[cfg(feature = "cuda")]
pub(super) fn palette4_effective_bpe(block_fmts: &[BlockFormat], blocks_per_head: usize) -> f64 {
    let elems_per_block = SELECT_BLOCK as f64;
    let palette_overhead_bits = (blocks_per_head * 2 + 4 * 8) as f64;
    let mut total_bits = 0.0f64;
    let mut total_elems = 0.0f64;
    for head_fmts in block_fmts.chunks(blocks_per_head) {
        for &fmt in head_fmts {
            total_bits += fmt.bits_per_elem() as f64 * elems_per_block;
            total_elems += elems_per_block;
        }
        total_bits += palette_overhead_bits;
    }
    if total_elems > 0.0 {
        total_bits / total_elems
    } else {
        16.0
    }
}

/// Collect per-block format selections for one side (K or V) across all chunks.
pub(super) fn reduce_per_head_bucket_with_dist(
    block_fmts: &[BlockFormat],
    bucket_mask: &[bool],
    blocks_per_chunk: usize,
    blocks_per_head: usize,
) -> [usize; 16] {
    let mut head_counts = [0usize; 16];
    for (chunk_fmts, chunk_mask) in block_fmts
        .chunks(blocks_per_chunk)
        .zip(bucket_mask.chunks(blocks_per_chunk))
    {
        for (head_fmts, head_mask) in chunk_fmts
            .chunks(blocks_per_head)
            .zip(chunk_mask.chunks(blocks_per_head))
        {
            let mut worst: Option<BlockFormat> = None;
            for (&fmt, &in_bucket) in head_fmts.iter().zip(head_mask.iter()) {
                if in_bucket {
                    worst = Some(match worst {
                        Some(cur) if cur.table_index() >= fmt.table_index() => cur,
                        _ => fmt,
                    });
                }
            }
            if let Some(worst_fmt) = worst {
                head_counts[worst_fmt.table_index()] += 1;
            }
        }
    }
    head_counts
}

pub(super) fn collect_block_formats(
    chunks: &[ChunkData],
    blocks_per_chunk: usize,
    threshold: f32,
    candidates: &[BlockFormat],
    is_key: bool,
) -> Vec<BlockFormat> {
    let mut fmts = Vec::with_capacity(chunks.len() * blocks_per_chunk);
    for chunk in chunks {
        let data = if is_key { &chunk.k } else { &chunk.v };
        let q_data = chunk.q.as_ref();
        let t = threshold;
        for b in 0..blocks_per_chunk {
            let start = b * SELECT_BLOCK;
            let end = start + SELECT_BLOCK;
            if end <= data.len() {
                let blk_raw: [f32; SELECT_BLOCK] = data[start..end].try_into().unwrap();
                let blk: [f32; SELECT_BLOCK] =
                    std::array::from_fn(|i| f32_to_f16_to_f32(blk_raw[i]));
                let fmt = if is_key {
                    if let Some(q) = q_data {
                        if end <= q.len() {
                            let q_raw: [f32; SELECT_BLOCK] = q[start..end].try_into().unwrap();
                            let q_blk: [f32; SELECT_BLOCK] =
                                std::array::from_fn(|i| f32_to_f16_to_f32(q_raw[i]));
                            cpu_select_k_qproj(&blk, &q_blk, candidates, t, t, 0.0, 1.0, 1.0)
                        } else {
                            select_format_from_candidates_k(&blk, candidates, t)
                        }
                    } else {
                        select_format_from_candidates_k(&blk, candidates, t)
                    }
                } else {
                    select_format_from_candidates(&blk, candidates, t)
                };
                fmts.push(fmt);
            }
        }
    }
    fmts
}
