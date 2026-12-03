//! quantize-and-dequantize round trips for every block format.
//!
//! A CPU round trip for each block format — `round_trip_q8_0` through
//! `round_trip_q3_1`, the attention-sink formats `round_trip_q8_ks` and
//! `round_trip_q4_ks`, and the FP8-scaled sub-4-bit ones over `encode_e4m3` /
//! `decode_e4m3` — so a block's error under a format is measured exactly as
//! the kernel would store it.

use super::*;

// CPU quantisation helpers

/// Quantize a 32-element block to Q8_0 (8-bit symmetric, one scale per block)
/// and dequantize back to f32. Returns the reconstructed values.
pub(super) fn round_trip_q8_0(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let amax = block.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    if amax == 0.0 {
        return [0.0f32; SELECT_BLOCK];
    }
    let scale = amax / 127.0;
    let inv_scale = 1.0 / scale;
    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let q = (x * inv_scale).round().clamp(-128.0, 127.0) as i8;
        out[i] = q as f32 * scale;
    }
    out
}

/// Quantize a 32-element block to BF16 (bfloat16) and dequantize back to f32.
/// Each element is rounded to the nearest representable BF16 value by
/// truncating the f32 mantissa from 23 bits to 7 bits.  Unlike the Qn_0
/// formats, BF16 applies no block scaling — each value is independently
/// encoded with its own exponent, preserving the full f32 dynamic range.
pub(super) fn round_trip_bf16(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let bits = x.to_bits();
        // Round-to-nearest-even: add rounding bias then mask to top 16 bits.
        let bias = 0x7FFFu32 + ((bits >> 16) & 1);
        out[i] = f32::from_bits(bits.wrapping_add(bias) & 0xFFFF_0000);
    }
    out
}

/// Quantize a 32-element block to Q4_0 (4-bit symmetric, GGML convention)
/// and dequantize back to f32.
///
/// Matches the CUDA `trial_rt_q4_0`: scale = amax/8, q ∈ [-8, 7].
pub(super) fn round_trip_q4_0(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let amax = block.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    if amax == 0.0 {
        return [0.0f32; SELECT_BLOCK];
    }
    let scale = amax / 8.0;
    let inv_scale = 1.0 / scale;
    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let q = (x * inv_scale).round().clamp(-8.0, 7.0) as i8;
        out[i] = q as f32 * scale;
    }
    out
}

/// Quantize a 32-element block to Q3_0 (3-bit symmetric, unsigned-centered, one scale per block)
/// and dequantize back to f32.
///
/// Matches the CUDA `trial_rt_q3_0`: levels 0–7 centered at 3.5, scale = amax/3.5.
pub(super) fn round_trip_q3_0(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let amax = block.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    if amax == 0.0 {
        return [0.0f32; SELECT_BLOCK];
    }
    let d = amax / 3.5;
    let id = 3.5 / amax;
    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let q = (x * id + 3.5).round().clamp(0.0, 7.0);
        out[i] = (q - 3.5) * d;
    }
    out
}

/// Quantize a 32-element block to Q2_0 (2-bit symmetric, unsigned-centered, one scale per block)
/// and dequantize back to f32.
///
/// Matches the CUDA `trial_rt_q2_0`: levels 0–3 centered at 1.5, scale = amax/1.5.
pub(super) fn round_trip_q2_0(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let amax = block.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    if amax == 0.0 {
        return [0.0f32; SELECT_BLOCK];
    }
    let d = amax / 1.5;
    let id = 1.5 / amax;
    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let q = (x * id + 1.5).round().clamp(0.0, 3.0);
        out[i] = (q - 1.5) * d;
    }
    out
}

/// Q8 with scale + sum (Q8_1): symmetric 8-bit — same quantization as Q8_0.
/// The "1" variant only differs in block metadata (stores sum for dot products).
/// Matches CUDA `trial_rt_q8_1`: d = amax/127, q = round(x/d) clamped [-128,127].
pub(super) fn round_trip_q8_1(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let amax = block.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    if amax == 0.0 {
        return [0.0f32; SELECT_BLOCK];
    }
    let d = amax / 127.0;
    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let q = (x / d).round().clamp(-128.0, 127.0);
        out[i] = q * d;
    }
    out
}

/// Q8 with attention-sink sub-block scaling (Q8_KS): A (0-3) and B (4-31)
/// sub-blocks with two-level scaling (coarse_d × uint8/255).
/// Matches CUDA `trial_rt_q8_ks` exactly.
pub(super) fn round_trip_q8_ks(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let amax_a = block[..4]
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0f32, f32::max);
    let amax_b = block[4..]
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0f32, f32::max);
    let amax = amax_a.max(amax_b);
    if amax == 0.0 {
        return [0.0f32; SELECT_BLOCK];
    }
    let coarse_d = amax / 127.0;
    let sa = (amax_a / amax * 255.0).round().clamp(1.0, 255.0);
    let sb = (amax_b / amax * 255.0).round().clamp(1.0, 255.0);

    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let s = if i < 4 { sa } else { sb };
        let actual_d = coarse_d * s / 255.0;
        if actual_d == 0.0 {
            out[i] = 0.0;
            continue;
        }
        let q = (x / actual_d).round().clamp(-127.0, 127.0);
        out[i] = q * actual_d;
    }
    out
}

/// Q4 with scale + min (Q4_1): asymmetric 4-bit — min-max scaling.
pub(super) fn round_trip_q4_1(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let vmin = block.iter().copied().fold(f32::INFINITY, f32::min);
    let vmax = block.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let range = vmax - vmin;
    if range == 0.0 {
        return [vmin; SELECT_BLOCK];
    }
    let scale = range / 15.0;
    let inv_scale = 1.0 / scale;
    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let q = ((x - vmin) * inv_scale).round().clamp(0.0, 15.0) as u8;
        out[i] = q as f32 * scale + vmin;
    }
    out
}

/// Q4 with attention-sink sub-block scaling (Q4_KS): A (0-3) and B (4-31)
/// sub-blocks with two-level scaling (coarse_d × uint8/255), range [-7,+7].
/// Matches CUDA `trial_rt_q4_ks` exactly.
pub(super) fn round_trip_q4_ks(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let amax_a = block[..4]
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0f32, f32::max);
    let amax_b = block[4..]
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0f32, f32::max);
    let amax = amax_a.max(amax_b);
    if amax == 0.0 {
        return [0.0f32; SELECT_BLOCK];
    }
    let coarse_d = amax / 7.0;
    let sa = (amax_a / amax * 255.0).round().clamp(1.0, 255.0);
    let sb = (amax_b / amax * 255.0).round().clamp(1.0, 255.0);

    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let s = if i < 4 { sa } else { sb };
        let actual_d = coarse_d * s / 255.0;
        if actual_d == 0.0 {
            out[i] = 0.0;
            continue;
        }
        let q = (x / actual_d).round().clamp(-7.0, 7.0);
        out[i] = q * actual_d;
    }
    out
}

// FP8 E4M3 encode/decode (matches candle-kernels fp8_e4m3_utils.cuh)

/// Portable frexpf: returns (frac, exp) such that val = frac * 2^exp, 0.5 <= |frac| < 1.0.
pub(super) fn frexpf_rs(val: f32) -> (f32, i32) {
    if val == 0.0 || val.is_nan() || val.is_infinite() {
        return (val, 0);
    }
    let bits = val.to_bits();
    let exp_bits = ((bits >> 23) & 0xFF) as i32;
    if exp_bits == 0 {
        // Subnormal — normalize first
        let normalized = val * (1u64 << 23) as f32;
        let nbits = normalized.to_bits();
        let nexp = ((nbits >> 23) & 0xFF) as i32;
        let frac = f32::from_bits((nbits & 0x807F_FFFF) | 0x3F00_0000);
        (frac, nexp - 126 - 23)
    } else {
        let frac = f32::from_bits((bits & 0x807F_FFFF) | 0x3F00_0000);
        (frac, exp_bits - 126)
    }
}

/// Encode f32 → E4M3 (1 sign + 4 exponent + 3 mantissa, bias 7, max 448).
pub(super) fn encode_e4m3(val: f32) -> u8 {
    if val == 0.0 {
        return 0;
    }
    let sign: u8 = if val < 0.0 { 1 } else { 0 };
    let val = val.abs();
    if val >= 448.0 {
        return (sign << 7) | (14 << 3) | 7;
    }
    let (frac, exp_raw) = frexpf_rs(val);
    let exp = exp_raw - 1;
    let mut biased_e = exp + 7;
    if biased_e <= 0 {
        let m = (val * 512.0).round().min(7.0) as u8;
        return (sign << 7) | m;
    }
    let mantissa = frac * 2.0 - 1.0;
    let mut m = (mantissa * 8.0).round() as i32;
    if m >= 8 {
        biased_e += 1;
        m = 0;
    }
    if biased_e >= 15 {
        return (sign << 7) | (14 << 3) | 7;
    }
    (sign << 7) | ((biased_e as u8) << 3) | ((m & 7) as u8)
}

/// Decode E4M3 → f32.
pub(super) fn decode_e4m3(val: u8) -> f32 {
    if val == 0 || val == 0x80 {
        return 0.0;
    }
    let s = (val >> 7) & 1;
    let e = ((val >> 3) & 0xF) as i32;
    let m = (val & 0x7) as f32;
    let result = if e == 0 {
        // Subnormal: m * 2^(-9)
        m * (2.0f32).powi(-9)
    } else if e == 15 && m != 0.0 {
        return 0.0; // NaN → 0
    } else {
        // Normal: (1 + m/8) * 2^(e-7)
        (1.0 + m * 0.125) * (2.0f32).powi(e - 7)
    };
    if s == 1 {
        -result
    } else {
        result
    }
}

// New-format round-trip helpers

/// Q0: constant block — all 32 elements reconstructed as the block mean,
/// round-tripped through E4M3 encoding.
pub(super) fn round_trip_q0(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    // Use XOR-tree reduction matching GPU __shfl_xor_sync pattern.
    let mut vals = *block;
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
    let mean = vals[0] * (1.0f32 / 32.0f32);
    let val = decode_e4m3(encode_e4m3(mean));
    [val; SELECT_BLOCK]
}

/// Q1_S: 1-bit sign + FP8 E4M3 scale.
/// Each element becomes +amax or -amax based on its sign.
pub(super) fn round_trip_q1_s(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let amax = block.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    if amax == 0.0 {
        return [0.0f32; SELECT_BLOCK];
    }
    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        out[i] = if x >= 0.0 { amax } else { -amax };
    }
    out
}

/// Q2_S: 2-bit symmetric + FP8 E4M3 scale.
/// Same quantization math as Q2_0 (scale stored as E4M3 in practice,
/// but the trial round-trip uses exact float scale).
pub(super) fn round_trip_q2_s(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let amax = block.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    if amax == 0.0 {
        return [0.0f32; SELECT_BLOCK];
    }
    let d = amax / 1.5;
    let id = 1.5 / amax;
    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let q = (x * id + 1.5).round().clamp(0.0, 3.0);
        out[i] = (q - 1.5) * d;
    }
    out
}

/// Q2_A: 2-bit asymmetric + FP8 E4M3 scale + FP8 bias.
/// Levels 0–3, min-max scaling with range/3 step.
pub(super) fn round_trip_q2_a(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let vmin = block.iter().copied().fold(f32::INFINITY, f32::min);
    let vmax = block.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let range = vmax - vmin;
    if range == 0.0 {
        return [vmin; SELECT_BLOCK];
    }
    let d = range / 3.0;
    let id = 3.0 / range;
    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let q = ((x - vmin) * id).round().clamp(0.0, 3.0);
        out[i] = q.mul_add(d, vmin); // matches GPU __fmaf_rn(q, d, vmin)
    }
    out
}

/// Q2_1: 2-bit asymmetric + F16 scale + F16 min.
/// Same quantization math as Q2_A (F16 vs E4M3 scale storage
/// differs only at the byte level, not in the trial round-trip).
pub(super) fn round_trip_q2_1(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let vmin = block.iter().copied().fold(f32::INFINITY, f32::min);
    let vmax = block.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let range = vmax - vmin;
    if range == 0.0 {
        return [vmin; SELECT_BLOCK];
    }
    let d = range / 3.0;
    let id = 3.0 / range;
    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let q = ((x - vmin) * id).round().clamp(0.0, 3.0);
        out[i] = q.mul_add(d, vmin); // matches GPU __fmaf_rn(q, d, vmin)
    }
    out
}

/// Q3_1: 3-bit asymmetric + F16 scale + F16 min.
/// Levels 0–7, min-max scaling with range/7 step.
pub(super) fn round_trip_q3_1(block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
    let vmin = block.iter().copied().fold(f32::INFINITY, f32::min);
    let vmax = block.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let range = vmax - vmin;
    if range == 0.0 {
        return [vmin; SELECT_BLOCK];
    }
    let d = range / 7.0;
    let id = 7.0 / range;
    let mut out = [0.0f32; SELECT_BLOCK];
    for (i, &x) in block.iter().enumerate() {
        let q = ((x - vmin) * id).round().clamp(0.0, 7.0);
        out[i] = q.mul_add(d, vmin); // matches GPU __fmaf_rn(q, d, vmin)
    }
    out
}
