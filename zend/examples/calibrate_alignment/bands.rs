//! the K and Q band vectors read from the substrate's persisted chunks.
//!
//! The routing band's per-token K and Q vectors, read from the substrate's
//! persisted chunks: `kv_ggml` and `dequant_subband_k` decode a quantized
//! sub-band, `parse_r16_chunk` splits a lossless R16 chunk into Q and K, and
//! `read_token_bands` / `read_token_qk_bands` assemble the per-token vectors
//! over layers 24–40 that every section scores. `znorm` and `mean_band` pool
//! and normalise them.

use super::*;

// def window (full first block)

// ── KV dequant (the proven research-harness path) ──────────────────────────────
pub(super) fn kv_ggml(fmt: KvFormat) -> (GgmlDType, usize) {
    match fmt {
        KvFormat::Quantized(qf) => (
            (qf.to_ggml_dtype()),
            (ELEMS_PER_SUBBAND / qf.block_size()) * qf.bytes_per_block(),
        ),
        KvFormat::Float(dt) => {
            let (g, bpe) = match dt {
                DType::F32 => (GgmlDType::F32, 4),
                DType::BF16 => (GgmlDType::BF16, 2),
                _ => (GgmlDType::F16, 2),
            };
            (g, ELEMS_PER_SUBBAND * bpe)
        }
    }
}

pub(super) fn dequant_subband_k(bytes: &[u8], fmt: KvFormat) -> Option<Vec<f32>> {
    let (g, bsize) = kv_ggml(fmt);
    if g == GgmlDType::R16 {
        let mut out = vec![0.0f32; ELEMS_PER_SUBBAND];
        for d in 0..SUB {
            for t in 0..32 {
                let off = d * 128 + t * 2;
                out[t * SUB + d] = half::f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32();
            }
        }
        return Some(out);
    }
    if bytes.len() < bsize {
        return None;
    }
    let n_blocks = ELEMS_PER_SUBBAND / 32;
    let mut out = vec![0.0f32; ELEMS_PER_SUBBAND];
    match fmt.as_quant() {
        Some(candle_nn::kv_cache::QuantFormat::Q8_KS) => {
            let blocks = unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const BlockQ8_KS, n_blocks)
            };
            BlockQ8_KS::to_float(blocks, &mut out);
            Some(out)
        }
        Some(candle_nn::kv_cache::QuantFormat::Q4_KS) => {
            let blocks = unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const BlockQ4_KS, n_blocks)
            };
            BlockQ4_KS::to_float(blocks, &mut out);
            Some(out)
        }
        _ => {
            let qt = qtensor_from_ggml(g, &bytes[..bsize], vec![ELEMS_PER_SUBBAND], &Device::Cpu)
                .ok()?;
            qt.dequantize(&Device::Cpu)
                .ok()?
                .flatten_all()
                .ok()?
                .to_vec1::<f32>()
                .ok()
        }
    }
}

pub(super) fn extract_k_block(payload: &ChunkPayload) -> Option<Vec<f32>> {
    let mut off = 0usize;
    let mut k = vec![0.0f32; N_KV_HEAD * FLOATS_PER_HEAD];
    for h in 0..N_KV_HEAD {
        for p in 0..N_PAL {
            let kfmt = KvFormat::from_tag(*payload.k_formats.get(h * N_PAL + p)?)?;
            let (_, kbytes) = kv_ggml(kfmt);
            if off + kbytes > payload.kv_bytes.len() {
                return None;
            }
            let kf = dequant_subband_k(&payload.kv_bytes[off..off + kbytes], kfmt)?;
            for t in 0..32 {
                for d in 0..SUB {
                    k[h * FLOATS_PER_HEAD + p * ELEMS_PER_SUBBAND + t * SUB + d] = kf[t * SUB + d];
                }
            }
            off += kbytes;
            let vfmt = KvFormat::from_tag(*payload.v_formats.get(h * N_PAL + p)?)?;
            off += kv_ggml(vfmt).1;
        }
    }
    Some(k)
}

pub(super) fn token_k(kblock: &[f32], t_in: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; PER_LAYER_DIM];
    for h in 0..N_KV_HEAD {
        for p in 0..N_PAL {
            for dd in 0..SUB {
                out[h * HEAD_DIM + p * SUB + dd] =
                    kblock[h * FLOATS_PER_HEAD + p * ELEMS_PER_SUBBAND + t_in * SUB + dd];
            }
        }
    }
    out
}

/// Per-token band vectors over the routing band (L24–40): `[token] = 8192-dim`.
pub(super) fn read_token_bands(
    persistence: &mut SubstratePersistence,
    substrate: &Substrate,
    stream_id: StreamId,
    n_tok: usize,
) -> Option<Vec<Vec<f32>>> {
    let chunks = persistence.read_stream_chunks(substrate, stream_id).ok()?;
    let n_chunks = chunks.len();
    if n_chunks == 0 || n_chunks % N_LAYERS != 0 {
        return None;
    }
    let cpl = n_chunks / N_LAYERS;
    let mut by_idx: HashMap<u64, &ChunkPayload> = HashMap::with_capacity(n_chunks);
    for (ci, p) in &chunks {
        by_idx.insert(*ci, p);
    }
    let band = BAND_HI - BAND_LO;
    let mut out = vec![vec![0.0f32; band * PER_LAYER_DIM]; n_tok];
    for (lpos, l) in (BAND_LO..BAND_HI).enumerate() {
        for block in 0..cpl {
            let payload = by_idx.get(&((l * cpl + block) as u64))?;
            let kb = extract_k_block(payload)?;
            for t_in in 0..32 {
                let gt = block * 32 + t_in;
                if gt >= n_tok {
                    break;
                }
                let kv = token_k(&kb, t_in);
                out[gt][lpos * PER_LAYER_DIM..(lpos + 1) * PER_LAYER_DIM].copy_from_slice(&kv);
            }
        }
    }
    Some(out)
}

// ── R16 Q/K extraction (quantization disabled → lossless probe blocks) ───────
// The R16 KV block is { f16 K[32] , f16 Q[32] } per (head,palette,dim), so a
// probe's chunks carry BOTH the key and the query. Mirrors
// `tool_provenance_research::parse_r16_chunk`.
pub(super) const K_SUBBAND_BYTES: usize = SUB * 128;

// 4096 (32 dims × {K[32]+Q[32]} f16)
pub(super) const V_SUBBAND_F16_BYTES: usize = 32 * SUB * 2;

// 2048 (probe V is F16)

/// Parse one R16 chunk's `kv_bytes` into `(q, k)` flat arrays, each in the same
/// `[head][palette][token][sub_dim]` order `token_k` reshapes. `None` if the blob
/// is not a full R16-K + F16-V chunk (e.g. a quantised def, not a probe).
pub(super) fn parse_r16_chunk(kv: &[u8]) -> Option<(Vec<f32>, Vec<f32>)> {
    let stride_hp = K_SUBBAND_BYTES + V_SUBBAND_F16_BYTES; // 6144
    if kv.len() < N_KV_HEAD * N_PAL * stride_hp {
        return None;
    }
    let f16 = |b: &[u8], o: usize| half::f16::from_le_bytes([b[o], b[o + 1]]).to_f32();
    let mut q = vec![0.0f32; N_KV_HEAD * FLOATS_PER_HEAD];
    let mut k = vec![0.0f32; N_KV_HEAD * FLOATS_PER_HEAD];
    for h in 0..N_KV_HEAD {
        for p in 0..N_PAL {
            let kbase = (h * N_PAL + p) * stride_hp;
            for d in 0..SUB {
                let blk = kbase + d * 128;
                for t in 0..32 {
                    let idx = h * FLOATS_PER_HEAD + p * ELEMS_PER_SUBBAND + t * SUB + d;
                    k[idx] = f16(kv, blk + t * 2);
                    q[idx] = f16(kv, blk + 64 + t * 2);
                }
            }
        }
    }
    Some((q, k))
}

/// Per-token band vectors for BOTH query and key over the routing band (L24–40):
/// `(q_bands, k_bands)`, each `[token] = 8192-d`. Probe (R16) streams only.
pub(super) fn read_token_qk_bands(
    persistence: &mut SubstratePersistence,
    substrate: &Substrate,
    stream_id: StreamId,
    n_tok: usize,
) -> Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
    let chunks = persistence.read_stream_chunks(substrate, stream_id).ok()?;
    let n_chunks = chunks.len();
    if n_chunks == 0 || n_chunks % N_LAYERS != 0 {
        return None;
    }
    let cpl = n_chunks / N_LAYERS;
    let mut by_idx: HashMap<u64, &ChunkPayload> = HashMap::with_capacity(n_chunks);
    for (ci, p) in &chunks {
        by_idx.insert(*ci, p);
    }
    let band = BAND_HI - BAND_LO;
    let mut q_out = vec![vec![0.0f32; band * PER_LAYER_DIM]; n_tok];
    let mut k_out = vec![vec![0.0f32; band * PER_LAYER_DIM]; n_tok];
    for (lpos, l) in (BAND_LO..BAND_HI).enumerate() {
        for block in 0..cpl {
            let payload = by_idx.get(&((l * cpl + block) as u64))?;
            let (qb, kb) = parse_r16_chunk(&payload.kv_bytes)?;
            for t_in in 0..32 {
                let gt = block * 32 + t_in;
                if gt >= n_tok {
                    break;
                }
                let qv = token_k(&qb, t_in);
                let kv = token_k(&kb, t_in);
                q_out[gt][lpos * PER_LAYER_DIM..(lpos + 1) * PER_LAYER_DIM].copy_from_slice(&qv);
                k_out[gt][lpos * PER_LAYER_DIM..(lpos + 1) * PER_LAYER_DIM].copy_from_slice(&kv);
            }
        }
    }
    Some((q_out, k_out))
}

/// Z-normalise a score vector → `(x − mean)/std`, so two channels can be blended
/// on a common scale (the §7 "per-query z-normalise each" fusion recipe).
pub(super) fn znorm(x: &[f32]) -> Vec<f32> {
    let n = x.len() as f32;
    if n == 0.0 {
        return Vec::new();
    }
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let std = var.sqrt().max(1e-6);
    x.iter().map(|v| (v - mean) / std).collect()
}

pub(super) fn mean_band(bands: &[Vec<f32>], range: std::ops::Range<usize>) -> Vec<f32> {
    let dim = bands.first().map(|b| b.len()).unwrap_or(0);
    let mut acc = vec![0.0f32; dim];
    let mut n = 0f32;
    for t in range {
        if t < bands.len() {
            for (a, x) in acc.iter_mut().zip(&bands[t]) {
                *a += x;
            }
            n += 1.0;
        }
    }
    if n > 0.0 {
        for x in acc.iter_mut() {
            *x /= n;
        }
    }
    acc
}

/// Mean-pool the bands of `idxs` (token indices) → one band vector.
pub(super) fn mean_of(bands: &[Vec<f32>], idxs: &[usize]) -> Vec<f32> {
    let dim = bands.first().map(|b| b.len()).unwrap_or(0);
    let mut acc = vec![0.0f32; dim];
    for &t in idxs {
        for (a, x) in acc.iter_mut().zip(&bands[t]) {
            *a += x;
        }
    }
    let n = idxs.len().max(1) as f32;
    for x in acc.iter_mut() {
        *x /= n;
    }
    acc
}
