//! Queries against one cold chunk's keys, on the host, from the stored bands.
//!
//! A quantized K band is channel-oriented: one 32-element block per rank, the
//! block holding that rank's `CHUNK_SIZE` tokens under one scale `d_r` (and,
//! for the formats with one, a minimum `m_r`). Read back, a key is
//! `k[t, r] = (d_r · c[r, t] + m_r) / s`, `s` the band's outer scale.
//!
//! **A chunk's keys are widened in cache; the queries are read as they lie.**
//! A chunk holds `head_dim × CHUNK_SIZE` codes a head against `n_q × head_dim`
//! query values, and a call carries many queries. So each block's codes are
//! widened with their scale, minimum and outer scale straight into a
//! `[dim][token]` tile of the head's keys, each rank's row of 32 laid at the
//! dim the chunk's palette map gives it. The queries, in the dims K was stored
//! in, are then multiplied against the tile with no copy, no reorder and no
//! per-chunk weights. The tile is 32 KB at a head of 256 dims and stays in L1
//! while every query passes over it. The formats the knowledge base is sealed
//! in are widened a block at a time from their bytes (Q4_0, Q4_1, Q5_0, Q5_1,
//! Q8_0); a band in any other format is read through its codec
//! (`cold_keys::stored_band`).
//!
//! The product runs `B` queries at a time, the whole call compiled for AVX-512
//! and for AVX2 + FMA and chosen once a call. Both sum every logit over the
//! dims in order with fused multiply-adds, so they give the same bits; a CPU
//! with neither multiplies and adds apart. The result is
//! [`super::decode_cold_keys`] dotted with the queries, to float rounding.

use candle::Result;
use half::f16;

use super::cold_keys::{stored_band, KBands};
use super::ColdChunk;
use crate::kv_cache::arena_table::{ArenaFormatTag, N_PALETTE};
use crate::CHUNK_SIZE;

/// A block format read from its bytes: its bytes a block, and how its codes
/// and scales are read.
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

    /// One block widened into a tile row: `row[t] = (d · c[t] + m) · inv`,
    /// `inv` one over the band's outer scale.
    #[inline(always)]
    fn widen(self, b: &[u8], inv: f32, row: &mut [f32]) {
        let (d, m, c) = self.read(b);
        let (d, m) = (d * inv, m * inv);
        for (x, &code) in row.iter_mut().zip(&c) {
            *x = d * code as f32 + m;
        }
    }
}

/// `a · b + c`, fused to one rounding where `FUSED`.
#[inline(always)]
fn madd<const FUSED: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FUSED {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `acc[i][t] = Σ_d queries[i][d] · tile[d][t]`: `queries` is
/// `[n_q][dims]`, `tile` `[dims][CHUNK_SIZE]`, `acc` `[n_q][CHUNK_SIZE]`.
///
/// `B` queries at a time, their `B` rows of `CHUNK_SIZE` held in registers
/// across every dim, so each tile row loaded serves `B` queries; the queries
/// past the last whole block one at a time. Rows of a fixed `CHUNK_SIZE` so
/// the compiler unrolls and vectorises at whatever width the caller's target
/// features allow. Each sum runs over the dims in order whatever `B` is, so
/// every `B` gives the same bits.
#[inline(always)]
fn product<const B: usize, const FUSED: bool>(
    queries: &[f32],
    tile: &[f32],
    dims: usize,
    acc: &mut [f32],
) {
    let n_q = acc.len() / CHUNK_SIZE;
    let tile = &tile[..dims * CHUNK_SIZE];
    let whole = n_q / B * B;
    for (qb, ab) in queries[..whole * dims]
        .chunks_exact(B * dims)
        .zip(acc[..whole * CHUNK_SIZE].chunks_exact_mut(B * CHUNK_SIZE))
    {
        let mut a = [[0f32; CHUNK_SIZE]; B];
        for (d, row) in tile.chunks_exact(CHUNK_SIZE).enumerate() {
            let c: [f32; CHUNK_SIZE] = row.try_into().expect("a row of CHUNK_SIZE");
            for (k, ak) in a.iter_mut().enumerate() {
                let q = qb[k * dims + d];
                for t in 0..CHUNK_SIZE {
                    ak[t] = madd::<FUSED>(q, c[t], ak[t]);
                }
            }
        }
        for (ak, dst) in a.iter().zip(ab.chunks_exact_mut(CHUNK_SIZE)) {
            dst.copy_from_slice(ak);
        }
    }
    for (q, ai) in queries[whole * dims..n_q * dims]
        .chunks_exact(dims)
        .zip(acc[whole * CHUNK_SIZE..].chunks_exact_mut(CHUNK_SIZE))
    {
        let mut a = [0f32; CHUNK_SIZE];
        for (&qd, row) in q.iter().zip(tile.chunks_exact(CHUNK_SIZE)) {
            let c: [f32; CHUNK_SIZE] = row.try_into().expect("a row of CHUNK_SIZE");
            for t in 0..CHUNK_SIZE {
                a[t] = madd::<FUSED>(qd, c[t], a[t]);
            }
        }
        ai.copy_from_slice(&a);
    }
}

/// [`cold_key_logits_into`]'s working buffers, kept from one chunk to the
/// next so a run of chunks allocates once.
#[derive(Debug, Default)]
pub struct ColdLogitScratch {
    /// One head's keys widened, `[dim][token]`.
    tile: Vec<f32>,
    /// The queries' logits over the whole chunk, `[query][token]`.
    acc: Vec<f32>,
    /// Each palette column's dim, `[palette · rank]`.
    dim_of: Vec<usize>,
}

/// Every query's logit against every key of `chunk`'s window, `q · k` with no
/// temperature: `[n_kv_head][n_q][token_count]`, a new vector.
/// [`cold_key_logits_into`] with buffers of its own.
pub fn cold_key_logits(
    chunk: &ColdChunk<'_>,
    n_kv_head: usize,
    head_dim: usize,
    queries: &[f32],
    n_q: usize,
) -> Result<Vec<f32>> {
    let mut out = vec![0f32; n_kv_head * n_q * chunk.token_count as usize];
    cold_key_logits_into(
        chunk,
        n_kv_head,
        head_dim,
        queries,
        n_q,
        &mut ColdLogitScratch::default(),
        &mut out,
    )?;
    Ok(out)
}

/// Every query's logit against every key of `chunk`'s window, `q · k` with no
/// temperature, written to `out` as `[n_kv_head][n_q][token_count]`.
/// `queries` is `[n_kv_head][n_q][head_dim]`, in the dims K was stored in.
///
/// A head at a time: its keys widened into one `[dim][token]` tile, then
/// every query multiplied against it ([`product`]). The more queries a call
/// carries, the less each pays for the widening.
pub fn cold_key_logits_into(
    chunk: &ColdChunk<'_>,
    n_kv_head: usize,
    head_dim: usize,
    queries: &[f32],
    n_q: usize,
    scratch: &mut ColdLogitScratch,
    out: &mut [f32],
) -> Result<()> {
    if queries.len() != n_kv_head * n_q * head_dim {
        candle::bail!(
            "cold_key_logits: {} query values for {n_kv_head} heads × {n_q} queries × {head_dim}",
            queries.len()
        );
    }
    let bands = KBands::of(chunk, n_kv_head, head_dim, "cold_key_logits")?;
    if out.len() != n_kv_head * n_q * bands.count {
        candle::bail!(
            "cold_key_logits: {} logits for {n_kv_head} heads × {n_q} queries × {} keys",
            out.len(),
            bands.count
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: the CPU has AVX-512F and FMA, checked just above.
            return unsafe { logits_avx512(chunk, &bands, queries, n_q, scratch, out) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: the CPU has AVX2 and FMA, checked just above.
            return unsafe { logits_avx2(chunk, &bands, queries, n_q, scratch, out) };
        }
    }
    logits::<1, false>(chunk, &bands, queries, n_q, scratch, out)
}

/// Eight queries a block: sixteen of AVX-512's 32 registers for the rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn logits_avx512(
    chunk: &ColdChunk<'_>,
    bands: &KBands,
    queries: &[f32],
    n_q: usize,
    scratch: &mut ColdLogitScratch,
    out: &mut [f32],
) -> Result<()> {
    logits::<8, true>(chunk, bands, queries, n_q, scratch, out)
}

/// Two queries a block: eight of AVX2's 16 registers for the rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn logits_avx2(
    chunk: &ColdChunk<'_>,
    bands: &KBands,
    queries: &[f32],
    n_q: usize,
    scratch: &mut ColdLogitScratch,
    out: &mut [f32],
) -> Result<()> {
    logits::<2, true>(chunk, bands, queries, n_q, scratch, out)
}

/// [`cold_key_logits_into`]'s work, its arguments checked.
#[inline(always)]
fn logits<const B: usize, const FUSED: bool>(
    chunk: &ColdChunk<'_>,
    bands: &KBands,
    queries: &[f32],
    n_q: usize,
    scratch: &mut ColdLogitScratch,
    out: &mut [f32],
) -> Result<()> {
    let (sub, start, count) = (bands.sub, bands.start, bands.count);
    let head_dim = sub * N_PALETTE;
    let n_kv_head = chunk.k_fmt.len() / N_PALETTE;
    let ColdLogitScratch { tile, acc, dim_of } = scratch;
    tile.resize(head_dim * CHUNK_SIZE, 0.0);
    acc.resize(n_q * CHUNK_SIZE, 0.0);
    dim_of.resize(head_dim, 0);
    for h in 0..n_kv_head {
        for (d, &c) in KBands::columns(chunk, h, head_dim).iter().enumerate() {
            dim_of[c as usize] = d;
        }
        for p in 0..N_PALETTE {
            let b = h * N_PALETTE + p;
            let tag = ArenaFormatTag::from_u8(chunk.k_fmt[b]);
            let bytes = &chunk.kv_bytes[bands.ranges[b].clone()];
            let inv = 1.0 / chunk.k_scale.get(b).copied().unwrap_or(1.0);
            let dims = &dim_of[p * sub..(p + 1) * sub];
            match Direct::of(tag) {
                Some(fmt) => {
                    let size = fmt.block_bytes();
                    for (block, &d) in bytes.chunks_exact(size).zip(dims) {
                        fmt.widen(block, inv, &mut tile[d * CHUNK_SIZE..(d + 1) * CHUNK_SIZE]);
                    }
                }
                None => {
                    // Token-major `[CHUNK_SIZE][sub]`.
                    let band = stored_band(bytes, tag, sub)?;
                    for (r, &d) in dims.iter().enumerate() {
                        for t in 0..CHUNK_SIZE {
                            tile[d * CHUNK_SIZE + t] = band[t * sub + r] * inv;
                        }
                    }
                }
            }
        }
        product::<B, FUSED>(
            &queries[h * n_q * head_dim..(h + 1) * n_q * head_dim],
            tile,
            head_dim,
            acc,
        );
        let head_out = &mut out[h * n_q * count..(h + 1) * n_q * count];
        for (o, a) in head_out
            .chunks_exact_mut(count.max(1))
            .zip(acc.chunks_exact(CHUNK_SIZE))
        {
            o.copy_from_slice(&a[start..start + count]);
        }
    }
    Ok(())
}

/// How many of `chunk`'s K bands are widened from their bytes, of all its
/// bands.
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

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// **Each format's logits are the decoded keys' dot products**, to float
    /// rounding, over a window of the chunk, under a palette map and outer
    /// scales: Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0.
    #[test]
    fn direct_logits_are_the_decoded_keys_dot_products() {
        // Eleven: a whole block of eight and three more, or five of two and one.
        let n_q = 11;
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

    /// **Queries in blocks give the same bits as one at a time**, fused and
    /// apart: eleven queries' products in blocks of eight and of two, then the
    /// rest, against every query alone.
    #[test]
    fn blocked_products_are_the_single_products_bit_for_bit() {
        let n_q = 11;
        let queries: Vec<f32> = (0..n_q * HEAD_DIM).map(|i| value(5 + i)).collect();
        let tile: Vec<f32> = (0..HEAD_DIM * CHUNK_SIZE).map(|i| value(900 + i)).collect();
        let run = |f: fn(&[f32], &[f32], usize, &mut [f32])| {
            let mut acc = vec![f32::NAN; n_q * CHUNK_SIZE];
            f(&queries, &tile, HEAD_DIM, &mut acc);
            bits(&acc)
        };
        let fused = run(product::<1, true>);
        assert_eq!(run(product::<8, true>), fused);
        assert_eq!(run(product::<2, true>), fused);
        let apart = run(product::<1, false>);
        assert_eq!(run(product::<8, false>), apart);
        assert_eq!(run(product::<2, false>), apart);
    }

    /// **The logits written in place are the ones returned**, through one
    /// scratch reused over chunks of different windows, and an output of the
    /// wrong length is refused.
    #[test]
    fn logits_in_place_reuse_one_scratch() {
        let n_q = 5;
        let queries: Vec<f32> = (0..N_KV_HEAD * n_q * HEAD_DIM)
            .map(|i| value(61 + i))
            .collect();
        let (kv, fmt, pal, scale) = image(GgmlDType::Q4_1, ArenaFormatTag::Q4_1);
        let v_fmt = vec![ArenaFormatTag::Q8_0.as_u8(); N_KV_HEAD * N_PALETTE];
        let mut scratch = ColdLogitScratch::default();
        for (offset, count) in [(0u16, 32u16), (5, 20), (31, 1)] {
            let chunk = ColdChunk {
                offset,
                token_count: count,
                k_fmt: &fmt,
                v_fmt: &v_fmt,
                k_pal: &pal,
                v_pal: &pal,
                k_scale: &scale,
                v_scale: &scale,
                kv_bytes: &kv,
            };
            let want = cold_key_logits(&chunk, N_KV_HEAD, HEAD_DIM, &queries, n_q).unwrap();
            let mut got = vec![f32::NAN; want.len()];
            cold_key_logits_into(
                &chunk,
                N_KV_HEAD,
                HEAD_DIM,
                &queries,
                n_q,
                &mut scratch,
                &mut got,
            )
            .unwrap();
            assert_eq!(bits(&got), bits(&want));
            let mut short = vec![0f32; want.len() - 1];
            assert!(cold_key_logits_into(
                &chunk,
                N_KV_HEAD,
                HEAD_DIM,
                &queries,
                n_q,
                &mut scratch,
                &mut short
            )
            .is_err());
        }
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
