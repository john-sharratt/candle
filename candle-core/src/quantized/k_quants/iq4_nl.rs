//! The IQ4_NL block: llama.cpp's "4-bit non-linear" quant, the on-disk format of
//! the Qwen4 PLE n-gram table.
//!
//! A block holds 32 elements as one f16 scale and 16 packed nibbles indexing a
//! fixed 16-entry non-linear codebook. The layout is byte-identical to
//! [`BlockQ4_0`] — `{d: f16, qs: [u8; 16]}`, 18 bytes — and the nibble split is
//! the same (`qs[j] & 0xf` → position `j`, `qs[j] >> 4` → position `j + 16`); the
//! only difference from Q4_0 is that the nibble selects a codebook value rather
//! than `(q - 8)`. Wire-identical to llama.cpp `block_iq4_nl` (ggml file code 20),
//! so GGUF files decode to the same bits.
//!
//! Decode (`to_float`) reproduces `dequantize_row_iq4_nl` exactly: it is the
//! direction a GGUF read depends on and is bit-exact against ggml. Encode
//! (`from_float`) is candle's own nearest-codebook quantizer — IQ4_NL is never
//! written to disk here, only read — so it round-trips sensibly without
//! reproducing ggml's scale-search bit-for-bit.

use super::*;

/// IQ4_NL: 4-bit non-linear quant. 32 elements per block: one f16 scale + 16
/// packed nibbles indexing [`IQ4NL_KVALUES`]. Wire-identical to llama.cpp
/// `block_iq4_nl` (ggml file code 20) — see `ggml-common.h`.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIq4Nl {
    pub(crate) d: f16,
    pub(crate) qs: [u8; QK4_NL / 2],
}

const _: () = assert!(std::mem::size_of::<BlockIq4Nl>() == 18);

/// The IQ4_NL non-linear value table, verbatim from ggml's `kvalues_iq4nl`
/// (`ggml-common.h`). Asymmetric: the 16 entries run from -127 to 113, so a
/// nibble decodes to `d * IQ4NL_KVALUES[nibble]`.
pub(crate) const IQ4NL_KVALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Nearest codebook index for `x` under scale `d`, by absolute error. First-wins
/// ties on an ascending index scan (mirrors the structure of `best_index_mxfp4`).
#[inline]
pub(super) fn best_index_iq4nl(x: f32, d: f32) -> u8 {
    let mut best = 0usize;
    let mut best_err = (IQ4NL_KVALUES[0] as f32 * d - x).abs();
    for (i, &kv) in IQ4NL_KVALUES.iter().enumerate().take(16).skip(1) {
        let err = (kv as f32 * d - x).abs();
        if err < best_err {
            best = i;
            best_err = err;
        }
    }
    best as u8
}

impl GgmlType for BlockIq4Nl {
    const DTYPE: GgmlDType = GgmlDType::Iq4Nl;
    const BLCK_SIZE: usize = QK4_NL;
    type VecDotType = BlockQ8_0;

    // Mirrors ggml `dequantize_row_iq4_nl`: split-half nibble layout, codebook lookup
    // scaled by the f16 block scale. Bit-exact against llama.cpp.
    fn to_float(xs: &[Self], ys: &mut [f32]) {
        let qk = Self::BLCK_SIZE;
        let k = ys.len();
        debug_assert!(
            k.is_multiple_of(qk),
            "dequantize_row_iq4_nl: {k} is not divisible by {qk}"
        );
        let nb = k / qk;
        for i in 0..nb {
            let d = xs[i].d.to_f32();
            for j in 0..(qk / 2) {
                let x0 = IQ4NL_KVALUES[(xs[i].qs[j] & 0x0F) as usize] as f32;
                let x1 = IQ4NL_KVALUES[(xs[i].qs[j] >> 4) as usize] as f32;
                ys[i * qk + j] = x0 * d;
                ys[i * qk + j + qk / 2] = x1 * d;
            }
        }
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        let qk = Self::BLCK_SIZE;
        let k = xs.len();
        debug_assert!(k.is_multiple_of(qk), "{k} is not divisible by {qk}");
        debug_assert_eq!(ys.len(), k / qk, "size mismatch {} {} {}", k, ys.len(), qk);
        for (i, y) in ys.iter_mut().enumerate() {
            let xb = &xs[i * qk..(i + 1) * qk];
            // Scale so the block's largest magnitude maps onto the codebook's extreme
            // (|codebook| peaks at 127); a zero block decodes back to zero.
            let mut amax = 0f32;
            for &v in xb.iter() {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = amax / 127.0;
            y.d = f16::from_f32(d);
            if d == 0.0 {
                y.qs = [0u8; QK4_NL / 2];
                continue;
            }
            for j in 0..(qk / 2) {
                let lo = best_index_iq4nl(xb[j], d);
                let hi = best_index_iq4nl(xb[qk / 2 + j], d);
                y.qs[j] = lo | (hi << 4);
            }
        }
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(
            n.is_multiple_of(QK4_NL),
            "vec_dot_iq4_nl_q8_0: {n} is not divisible by {QK4_NL}"
        );
        // The codebook is integer-valued, so the dot reduces to an exact int32
        // accumulation scaled by the two per-block scales (mirrors vec_dot_q4_0_q8_0).
        let mut sumf = 0f32;
        for (xs, ys) in xs.iter().zip(ys.iter()) {
            let mut sum_i = 0i32;
            for j in 0..QK4_NL / 2 {
                let v0 = IQ4NL_KVALUES[(xs.qs[j] & 0x0F) as usize] as i32;
                let v1 = IQ4NL_KVALUES[(xs.qs[j] >> 4) as usize] as i32;
                sum_i += v0 * ys.qs[j] as i32 + v1 * ys.qs[j + QK4_NL / 2] as i32
            }
            sumf += sum_i as f32 * xs.d.to_f32() * f16::to_f32(ys.d)
        }
        sumf
    }
}
