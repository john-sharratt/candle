//! Queries against one cold chunk's keys, on the host, from the stored bands.
//!
//! A quantized K band is channel-oriented: one 32-element block per rank, the
//! block holding that rank's `CHUNK_SIZE` tokens under one scale `d_r` (and,
//! for the formats with one, a minimum `m_r`). Read back, a key is
//! `k[t, r] = (d_r · c[r, t] + m_r) / s`, `s` the band's outer scale, so a
//! query's logit against it is
//!
//! `q · k_t = Σ_r (q_r · d_r / s) · c[r, t] + Σ_r q_r · m_r / s`.
//!
//! **The block's scale folds into the query once a chunk**, and every token's
//! logit is then the stored integer codes times those per-rank weights, plus a
//! constant per chunk: no key is ever dequantized, transposed or laid back
//! into head dims. The query is laid into the chunk's palette order instead,
//! once a head. The formats the knowledge base is sealed in have this path
//! (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0); a band in any other format is read through
//! its codec (`cold_keys::stored_band`) and dotted as floats.
//!
//! The result is [`super::decode_cold_keys`] dotted with the queries, to float
//! rounding: the same values, summed in another order.

use candle::Result;
use half::f16;

use super::cold_keys::{stored_band, KBands};
use super::ColdChunk;
use crate::kv_cache::arena_table::{ArenaFormatTag, N_PALETTE};
use crate::CHUNK_SIZE;

/// A block format with a direct path: its bytes a block, and how its codes and
/// scales are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Direct {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
}

impl Direct {
    fn of(tag: ArenaFormatTag) -> Option<Self> {
        Some(match tag {
            ArenaFormatTag::Q4_0 => Self::Q4_0,
            ArenaFormatTag::Q4_1 => Self::Q4_1,
            ArenaFormatTag::Q5_0 => Self::Q5_0,
            ArenaFormatTag::Q5_1 => Self::Q5_1,
            ArenaFormatTag::Q8_0 => Self::Q8_0,
            _ => return None,
        })
    }

    fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
        }
    }

    /// One block's scale, minimum (0 for a format without one) and its 32
    /// integer codes, as ggml lays them.
    fn read(self, b: &[u8]) -> (f32, f32, [i32; CHUNK_SIZE]) {
        let half = |at: usize| f16::from_le_bytes([b[at], b[at + 1]]).to_f32();
        let mut c = [0i32; CHUNK_SIZE];
        let nibbles = |qs: &[u8], high: u32, offset: i32, c: &mut [i32; CHUNK_SIZE]| {
            for j in 0..16 {
                let h0 = (((high >> j) << 4) & 0x10) as i32;
                let h1 = ((high >> (j + 12)) & 0x10) as i32;
                c[j] = ((qs[j] & 0x0F) as i32 | h0) - offset;
                c[j + 16] = ((qs[j] >> 4) as i32 | h1) - offset;
            }
        };
        let word = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        match self {
            Self::Q8_0 => {
                for (j, x) in c.iter_mut().enumerate() {
                    *x = b[2 + j] as i8 as i32;
                }
                (half(0), 0.0, c)
            }
            Self::Q4_0 => {
                nibbles(&b[2..18], 0, 8, &mut c);
                (half(0), 0.0, c)
            }
            Self::Q4_1 => {
                nibbles(&b[4..20], 0, 0, &mut c);
                (half(0), half(2), c)
            }
            Self::Q5_0 => {
                nibbles(&b[6..22], word(2), 16, &mut c);
                (half(0), 0.0, c)
            }
            Self::Q5_1 => {
                nibbles(&b[8..24], word(4), 0, &mut c);
                (half(0), half(2), c)
            }
        }
    }
}

/// Every query's logit against every key of `chunk`'s window, `q · k` with no
/// temperature: `[n_kv_head][n_q][token_count]`. `queries` is
/// `[n_kv_head][n_q][head_dim]`, in the dims K was stored in.
pub fn cold_key_logits(
    chunk: &ColdChunk<'_>,
    n_kv_head: usize,
    head_dim: usize,
    queries: &[f32],
    n_q: usize,
) -> Result<Vec<f32>> {
    if queries.len() != n_kv_head * n_q * head_dim {
        candle::bail!(
            "cold_key_logits: {} query values for {n_kv_head} heads × {n_q} queries × {head_dim}",
            queries.len()
        );
    }
    let bands = KBands::of(chunk, n_kv_head, head_dim, "cold_key_logits")?;
    let (sub, start, count) = (bands.sub, bands.start, bands.count);
    let mut out = vec![0f32; n_kv_head * n_q * count];
    // The queries in palette order, `[palette][rank][query]`, reused per head.
    let mut laid = vec![0f32; head_dim * n_q];
    for h in 0..n_kv_head {
        let columns = KBands::columns(chunk, h, head_dim);
        for (d, &c) in columns.iter().enumerate() {
            for i in 0..n_q {
                laid[c as usize * n_q + i] = queries[(h * n_q + i) * head_dim + d];
            }
        }
        let head_out = &mut out[h * n_q * count..(h + 1) * n_q * count];
        for p in 0..N_PALETTE {
            let b = h * N_PALETTE + p;
            let tag = ArenaFormatTag::from_u8(chunk.k_fmt[b]);
            let bytes = &chunk.kv_bytes[bands.ranges[b].clone()];
            let inv = 1.0 / chunk.k_scale.get(b).copied().unwrap_or(1.0);
            let q_band = &laid[p * sub * n_q..(p + 1) * sub * n_q];
            match Direct::of(tag) {
                Some(fmt) => {
                    let size = fmt.block_bytes();
                    for r in 0..sub {
                        let (d, m, codes) = fmt.read(&bytes[r * size..(r + 1) * size]);
                        let window = &codes[start..start + count];
                        for i in 0..n_q {
                            let q = q_band[r * n_q + i] * inv;
                            let (w, lift) = (q * d, q * m);
                            let row = &mut head_out[i * count..(i + 1) * count];
                            for (x, &code) in row.iter_mut().zip(window) {
                                *x += w * code as f32 + lift;
                            }
                        }
                    }
                }
                None => {
                    // Token-major `[CHUNK_SIZE][sub]`.
                    let band = stored_band(bytes, tag, sub)?;
                    for r in 0..sub {
                        for i in 0..n_q {
                            let q = q_band[r * n_q + i] * inv;
                            let row = &mut head_out[i * count..(i + 1) * count];
                            for (t, x) in row.iter_mut().enumerate() {
                                *x += q * band[(start + t) * sub + r];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// How many of `chunk`'s K bands take the direct path, of all its bands.
pub fn cold_key_direct_bands(chunk: &ColdChunk<'_>) -> (usize, usize) {
    let direct = chunk
        .k_fmt
        .iter()
        .filter(|&&t| Direct::of(ArenaFormatTag::from_u8(t)).is_some())
        .count();
    (direct, chunk.k_fmt.len())
}

#[cfg(test)]
mod tests {
    use candle::quantized::{GgmlDType, QTensor};
    use candle::{Device, Tensor};

    use super::super::decode_cold_keys;
    use super::*;

    const N_KV_HEAD: usize = 2;
    const HEAD_DIM: usize = 128;
    const SUB: usize = HEAD_DIM / N_PALETTE;

    /// A deterministic spread of values in about ±4.
    fn value(seed: usize) -> f32 {
        let x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        (x % 2001) as f32 / 250.0 - 4.0
    }

    /// One band of `ggml`: rank-major `[SUB][CHUNK_SIZE]` values quantized as
    /// the palette seal writes them, a block per rank.
    fn band(ggml: GgmlDType, seed: usize) -> Vec<u8> {
        let v: Vec<f32> = (0..SUB * CHUNK_SIZE)
            .map(|i| value(seed * 7919 + i))
            .collect();
        let t = Tensor::from_vec(v, SUB * CHUNK_SIZE, &Device::Cpu).unwrap();
        QTensor::quantize(&t, ggml)
            .unwrap()
            .data()
            .unwrap()
            .into_owned()
    }

    /// A chunk image whose every K band is `k` and every V band Q8_0, with an
    /// outer scale per band and a palette map that moves dims between
    /// palettes.
    fn image(k: GgmlDType, k_tag: ArenaFormatTag) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>) {
        let mut kv = Vec::new();
        for b in 0..N_KV_HEAD * N_PALETTE {
            kv.extend(band(k, b));
            kv.extend(band(GgmlDType::Q8_0, 100 + b));
        }
        let fmt = vec![k_tag.as_u8(); N_KV_HEAD * N_PALETTE];
        // 2 bits a dim: dim d to palette (d + h) % 4.
        let mut pal = vec![0u8; N_KV_HEAD * HEAD_DIM / 4];
        for h in 0..N_KV_HEAD {
            for d in 0..HEAD_DIM {
                let p = ((d / SUB + h) % N_PALETTE) as u8;
                pal[h * HEAD_DIM / 4 + d / 4] |= p << (2 * (d % 4));
            }
        }
        let scale: Vec<f32> = (0..N_KV_HEAD * N_PALETTE)
            .map(|b| 0.5 + b as f32 * 0.25)
            .collect();
        (kv, fmt, pal, scale)
    }

    /// **Each direct format's logits are the decoded keys' dot products**, to
    /// float rounding, over a window of the chunk, under a palette map and
    /// outer scales: Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0.
    #[test]
    fn direct_logits_are_the_decoded_keys_dot_products() {
        let n_q = 3;
        let queries: Vec<f32> = (0..N_KV_HEAD * n_q * HEAD_DIM)
            .map(|i| value(31 + i))
            .collect();
        for (ggml, tag) in [
            (GgmlDType::Q4_0, ArenaFormatTag::Q4_0),
            (GgmlDType::Q4_1, ArenaFormatTag::Q4_1),
            (GgmlDType::Q5_0, ArenaFormatTag::Q5_0),
            (GgmlDType::Q5_1, ArenaFormatTag::Q5_1),
            (GgmlDType::Q8_0, ArenaFormatTag::Q8_0),
        ] {
            let (kv, fmt, pal, scale) = image(ggml, tag);
            let v_fmt = vec![ArenaFormatTag::Q8_0.as_u8(); N_KV_HEAD * N_PALETTE];
            let chunk = ColdChunk {
                offset: 5,
                token_count: 20,
                k_fmt: &fmt,
                v_fmt: &v_fmt,
                k_pal: &pal,
                v_pal: &pal,
                k_scale: &scale,
                v_scale: &scale,
                kv_bytes: &kv,
            };
            let got = cold_key_logits(&chunk, N_KV_HEAD, HEAD_DIM, &queries, n_q).unwrap();
            let keys = decode_cold_keys(&chunk, N_KV_HEAD, HEAD_DIM).unwrap();
            let count = 20;
            for h in 0..N_KV_HEAD {
                for i in 0..n_q {
                    for t in 0..count {
                        let q = &queries[(h * n_q + i) * HEAD_DIM..][..HEAD_DIM];
                        let k = &keys[(h * count + t) * HEAD_DIM..][..HEAD_DIM];
                        let want: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                        let have = got[(h * n_q + i) * count + t];
                        assert!(
                            (have - want).abs() <= 1e-3 * want.abs().max(1.0),
                            "{ggml:?} head {h} query {i} token {t}: {have} against {want}"
                        );
                    }
                }
            }
            assert_eq!(cold_key_direct_bands(&chunk), (8, 8));
        }
    }

    /// **An exact case is exact**: Q8_0 codes of whole numbers under a block
    /// scale of 1/16 and an outer scale of 2, a query of 2 on one dim: every
    /// product and sum is a short binary fraction, so the logit is the decoded
    /// key's value to the last bit.
    #[test]
    fn an_exact_q8_case_is_exact() {
        // One head, all four bands Q8_0 of codes `(t % 7) − 3` at d = 1/16.
        let mut kv = Vec::new();
        for _ in 0..N_PALETTE {
            for _ in 0..SUB {
                kv.extend(f16::from_f32(1.0 / 16.0).to_le_bytes());
                kv.extend((0..CHUNK_SIZE).map(|t| ((t % 7) as i8 - 3) as u8));
            }
            // V: zeros in Q8_0.
            kv.extend(vec![0u8; SUB * 34]);
        }
        let fmt = vec![ArenaFormatTag::Q8_0.as_u8(); N_PALETTE];
        let scale = [2.0f32; N_PALETTE];
        let chunk = ColdChunk {
            offset: 0,
            token_count: CHUNK_SIZE as u16,
            k_fmt: &fmt,
            v_fmt: &fmt,
            k_pal: &[],
            v_pal: &[],
            k_scale: &scale,
            v_scale: &scale,
            kv_bytes: &kv,
        };
        let mut q = vec![0f32; HEAD_DIM];
        q[3] = 2.0;
        let got = cold_key_logits(&chunk, 1, HEAD_DIM, &q, 1).unwrap();
        let want: Vec<f32> = (0..CHUNK_SIZE)
            .map(|t| 2.0 * ((t % 7) as f32 - 3.0) / 16.0 / 2.0)
            .collect();
        assert_eq!(got, want);
    }

    /// **A band in a format with no direct path is read through its codec**:
    /// F16 bands give the same logits as their decoded keys, and count as no
    /// direct band.
    #[test]
    fn a_float_band_is_read_through_its_codec() {
        let mut kv = Vec::new();
        for b in 0..N_PALETTE {
            for t in 0..CHUNK_SIZE {
                for r in 0..SUB {
                    kv.extend(f16::from_f32(value(b * 4096 + t * SUB + r)).to_le_bytes());
                }
            }
            kv.extend(vec![0u8; CHUNK_SIZE * SUB * 2]);
        }
        let fmt = vec![ArenaFormatTag::F16.as_u8(); N_PALETTE];
        let chunk = ColdChunk {
            offset: 2,
            token_count: 9,
            k_fmt: &fmt,
            v_fmt: &fmt,
            k_pal: &[],
            v_pal: &[],
            k_scale: &[],
            v_scale: &[],
            kv_bytes: &kv,
        };
        let q: Vec<f32> = (0..HEAD_DIM).map(|i| value(77 + i)).collect();
        let got = cold_key_logits(&chunk, 1, HEAD_DIM, &q, 1).unwrap();
        let keys = decode_cold_keys(&chunk, 1, HEAD_DIM).unwrap();
        for t in 0..9 {
            let want: f32 = q
                .iter()
                .zip(&keys[t * HEAD_DIM..(t + 1) * HEAD_DIM])
                .map(|(a, b)| a * b)
                .sum();
            assert!((got[t] - want).abs() <= 1e-3 * want.abs().max(1.0));
        }
        assert_eq!(cold_key_direct_bands(&chunk), (0, N_PALETTE));
    }

    /// **Queries of the wrong length are refused.**
    #[test]
    fn queries_of_the_wrong_length_are_refused() {
        let fmt = vec![ArenaFormatTag::F16.as_u8(); N_PALETTE];
        let chunk = ColdChunk {
            offset: 0,
            token_count: 1,
            k_fmt: &fmt,
            v_fmt: &fmt,
            k_pal: &[],
            v_pal: &[],
            k_scale: &[],
            v_scale: &[],
            kv_bytes: &[],
        };
        assert!(cold_key_logits(&chunk, 1, HEAD_DIM, &[0.0; 3], 1).is_err());
    }
}
