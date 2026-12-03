//! the CPU Q-relevance references and the R16 packing the kernel reads.
//!
//! The CPU reference for Q-relevance gating: `cpu_q_attn_weighted_loss` and
//! `cpu_block_relevance` as the kernel computes them, `cpu_select_k_qproj`
//! selecting K formats with them, `compute_q_relevance_split` for the
//! relevance signal's spread, and `pack_r16_blocks` / `pack_f16` laying K, Q
//! and V out as the R16 kernel reads them.

use super::*;

pub(super) fn compute_q_relevance_split(
    chunks: &[ChunkData],
    blocks_per_chunk: usize,
    quantile: f64,
) -> Option<f32> {
    let mut rels = Vec::new();
    for chunk in chunks {
        if let Some(q) = chunk.q.as_ref() {
            for b in 0..blocks_per_chunk {
                let start = b * SELECT_BLOCK;
                let end = start + SELECT_BLOCK;
                if end <= chunk.k.len() && end <= q.len() {
                    let k_blk: [f32; SELECT_BLOCK] = chunk.k[start..end].try_into().unwrap();
                    let q_blk: [f32; SELECT_BLOCK] = q[start..end].try_into().unwrap();
                    rels.push(cpu_block_relevance(&k_blk, &q_blk));
                }
            }
        }
    }
    if rels.is_empty() {
        for chunk in chunks {
            for b in 0..blocks_per_chunk {
                let start = b * SELECT_BLOCK;
                let end = start + SELECT_BLOCK;
                if end <= chunk.k.len() {
                    let k_blk: [f32; SELECT_BLOCK] = chunk.k[start..end].try_into().unwrap();
                    let energy = k_blk.iter().map(|&x| x * x).sum::<f32>() / SELECT_BLOCK as f32;
                    rels.push(energy);
                }
            }
        }
    }
    if rels.is_empty() {
        return None;
    }
    rels.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((rels.len() as f64 * quantile) as usize).min(rels.len() - 1);
    Some(rels[idx])
}

// CUDA vs CPU comparison — R16 K arenas with Q-projected K selection
//
// This test exercises the Q-attention-weighted K selection path in the CUDA
// kernel by feeding R16 K arenas (K+Q packed as F16) and F16 V arenas.
//
// The CPU reference computes the same per-element Q²-weighted error:
//   q_attn_weighted_loss = Σ(q² · (k - k̂)²) / Σ(q² · k²)
// and the same block relevance:
//   block_relevance = Σ(q² · k²) / Σ(k²)
// with two-sided gating: rel < lo → Q2_0, rel > hi → most conservative.
//
// K and Q values are F16-quantized before comparison to match the GPU's
// R16 block format (which stores both as half).

/// CPU per-element Q²-weighted K error, matching CUDA `q_attn_weighted_loss`.
/// Inputs should already be F16-truncated to match GPU precision.
#[allow(dead_code)]
pub(super) fn cpu_q_attn_weighted_loss(
    k_block: &[f32; SELECT_BLOCK],
    k_recon: &[f32; SELECT_BLOCK],
    q_block: &[f32; SELECT_BLOCK],
) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..SELECT_BLOCK {
        let q2 = (q_block[i] as f64) * (q_block[i] as f64);
        let e = (k_block[i] - k_recon[i]) as f64;
        num += q2 * e * e;
        den += q2 * (k_block[i] as f64) * (k_block[i] as f64);
    }
    if den == 0.0 {
        return 0.0;
    }
    (num / den) as f32
}

/// CPU block relevance, matching CUDA `block_relevance`.
#[allow(dead_code)]
pub(super) fn cpu_block_relevance(k_block: &[f32; SELECT_BLOCK], q_block: &[f32; SELECT_BLOCK]) -> f32 {
    let mut qk2 = 0.0f64;
    let mut k2 = 0.0f64;
    for i in 0..SELECT_BLOCK {
        let qi = q_block[i] as f64;
        let ki = k_block[i] as f64;
        qk2 += qi * qi * ki * ki;
        k2 += ki * ki;
    }
    if k2 == 0.0 {
        return 0.0;
    }
    (qk2 / k2) as f32
}

/// CPU Q-projected K format selection with two-sided relevance gating.
/// Returns chosen format for one 32-element K block.
#[allow(dead_code)]
pub(super) fn cpu_select_k_qproj(
    k_block: &[f32; SELECT_BLOCK],
    q_block: &[f32; SELECT_BLOCK],
    quant_candidates: &[BlockFormat],
    threshold_hi: f32,
    threshold_lo: f32,
    relevance_lo: f32,
    relevance_hi: f32,
    relevance_gamma: f32,
) -> BlockFormat {
    let fallback = quant_candidates
        .iter()
        .copied()
        .find(|f| !matches!(f, BlockFormat::F16 | BlockFormat::BF16))
        .unwrap_or(BlockFormat::F16);

    let amax = k_block.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let vmin = k_block.iter().cloned().fold(f32::INFINITY, f32::min);
    if amax == 0.0 && vmin >= 0.0 {
        return fallback;
    }

    let relevance = cpu_block_relevance(k_block, q_block);
    let threshold = qrel_threshold(
        threshold_lo,
        threshold_hi,
        relevance,
        relevance_lo,
        relevance_hi,
        relevance_gamma,
    );

    let mut best: Option<(BlockFormat, f32)> = None;
    for &fmt in quant_candidates {
        if matches!(fmt, BlockFormat::F16 | BlockFormat::BF16) {
            continue;
        }
        let recon = fmt.apply_quant(k_block);
        let recon_adj = apply_error_margin_block(k_block, &recon, ERROR_MARGIN_ABS);
        let err = cpu_q_attn_weighted_loss(k_block, &recon_adj, q_block);
        if err <= threshold {
            let better = match best {
                Some((best_fmt, best_err)) => {
                    let fmt_bpe = fmt.bits_per_elem();
                    let best_bpe = best_fmt.bits_per_elem();
                    fmt_bpe < best_bpe
                        || (fmt_bpe == best_bpe
                            && (err < best_err
                                || (err == best_err && fmt.table_index() < best_fmt.table_index())))
                }
                None => true,
            };
            if better {
                best = Some((fmt, err));
            }
        }
    }

    best.map(|(fmt, _)| fmt).unwrap_or(fallback)
}

/// Truncate f32 to F16 and back, matching the precision loss in R16 blocks.
#[allow(dead_code)]
pub(super) fn f32_to_f16_to_f32(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

/// Pack K and Q float data into R16 block format (byte buffer).
///
/// R16 block layout (128 bytes per 32-element block):
///   d[0..32]: K values as F16 (64 bytes)
///   q[0..32]: Q values as F16 (64 bytes)
///
/// Input data is [n_blocks * 32] f32 values.  Output is [n_blocks * 128] bytes.
#[allow(dead_code)]
pub(super) fn pack_r16_blocks(k_data: &[f32], q_data: &[f32]) -> Vec<u8> {
    assert_eq!(k_data.len(), q_data.len());
    assert!(k_data.len() % SELECT_BLOCK == 0);
    let n_blocks = k_data.len() / SELECT_BLOCK;
    let mut buf = vec![0u8; n_blocks * 128];
    for b in 0..n_blocks {
        let block_start = b * 128;
        for i in 0..SELECT_BLOCK {
            let k_f16 = f16::from_f32(k_data[b * SELECT_BLOCK + i]);
            let q_f16 = f16::from_f32(q_data[b * SELECT_BLOCK + i]);
            // d[i] at offset 0 + i*2
            buf[block_start + i * 2..block_start + i * 2 + 2].copy_from_slice(&k_f16.to_le_bytes());
            // q[i] at offset 64 + i*2
            buf[block_start + 64 + i * 2..block_start + 64 + i * 2 + 2]
                .copy_from_slice(&q_f16.to_le_bytes());
        }
    }
    buf
}

/// Pack V float data as F16 values.
#[allow(dead_code)]
pub(super) fn pack_f16(data: &[f32]) -> Vec<u8> {
    let mut buf = vec![0u8; data.len() * 2];
    for (i, &v) in data.iter().enumerate() {
        let h = f16::from_f32(v);
        buf[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
    }
    buf
}
