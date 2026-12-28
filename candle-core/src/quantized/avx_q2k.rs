//! The Q2_K encoder's two searches in AVX2, eight lanes at a time.
//!
//! Each answers what its portable loop answers (`k_quants::q2_k_encode`), bit
//! for bit. The scale search runs eight groups of 16 values side by side, a
//! group a lane, so every group's sums are added in its own values' order; no
//! product and sum are fused, because the portable loop rounds both.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Values a group.
const GROUP: usize = 16;
/// Groups searched at once.
const LANES: usize = 8;

/// `v` rounded to the nearest whole number, halves away from zero, and held
/// within `0 ..= top`; a NaN is 0, as the cast to an integer makes it.
#[inline]
#[target_feature(enable = "avx2")]
fn rounded_within(v: __m256, top: __m256) -> __m256 {
    let sign = _mm256_set1_ps(-0.0);
    let whole = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(v);
    let rest = _mm256_andnot_ps(sign, _mm256_sub_ps(v, whole));
    let away = _mm256_or_ps(_mm256_and_ps(v, sign), _mm256_set1_ps(1.0));
    let step = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(rest, _mm256_set1_ps(0.5)), away);
    // `max` answers its second operand when the first is NaN.
    let floor = _mm256_max_ps(_mm256_add_ps(whole, step), _mm256_setzero_ps());
    _mm256_min_ps(floor, top)
}

/// Eight rows of eight, turned: row `i` of the answer is column `i` of `r`.
#[inline]
#[target_feature(enable = "avx2")]
fn turned(r: [__m256; LANES]) -> [__m256; LANES] {
    let mut pairs = [_mm256_setzero_ps(); LANES];
    for i in 0..4 {
        pairs[2 * i] = _mm256_unpacklo_ps(r[2 * i], r[2 * i + 1]);
        pairs[2 * i + 1] = _mm256_unpackhi_ps(r[2 * i], r[2 * i + 1]);
    }
    let mut fours = [_mm256_setzero_ps(); LANES];
    for i in 0..2 {
        let at = 4 * i;
        fours[at] = _mm256_shuffle_ps::<0x44>(pairs[at], pairs[at + 2]);
        fours[at + 1] = _mm256_shuffle_ps::<0xEE>(pairs[at], pairs[at + 2]);
        fours[at + 2] = _mm256_shuffle_ps::<0x44>(pairs[at + 1], pairs[at + 3]);
        fours[at + 3] = _mm256_shuffle_ps::<0xEE>(pairs[at + 1], pairs[at + 3]);
    }
    let mut out = [_mm256_setzero_ps(); LANES];
    for i in 0..4 {
        out[i] = _mm256_permute2f128_ps::<0x20>(fours[i], fours[i + 4]);
        out[i + 4] = _mm256_permute2f128_ps::<0x31>(fours[i], fours[i + 4]);
    }
    out
}

/// The scale and the negated minimum of each of the eight groups of `x`, its
/// codes `0 ..= nmax`, by at most `ntry` rounds of least squares.
#[target_feature(enable = "avx2")]
pub(super) fn scales_and_mins(
    nmax: i32,
    ntry: usize,
    x: &[f32; LANES * GROUP],
) -> ([f32; LANES], [f32; LANES]) {
    // `[value][group]`.
    let mut v = [_mm256_setzero_ps(); GROUP];
    for half in 0..2 {
        let mut rows = [_mm256_setzero_ps(); LANES];
        for (g, row) in rows.iter_mut().enumerate() {
            let from = &x[g * GROUP + half * LANES..][..LANES];
            // SAFETY: `from` is eight floats.
            *row = unsafe { _mm256_loadu_ps(from.as_ptr()) };
        }
        v[half * LANES..][..LANES].copy_from_slice(&turned(rows));
    }
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let top = _mm256_set1_ps(nmax as f32);
    let (mut min, mut max) = (v[0], v[0]);
    for &value in &v[1..] {
        min = _mm256_min_ps(min, value);
        max = _mm256_max_ps(max, value);
    }
    // A group of one value repeated is searched no further: scale 0, min 0.
    let varied = _mm256_cmp_ps::<_CMP_NEQ_UQ>(max, min);
    let mut min = _mm256_min_ps(min, zero);
    let mut iscale = _mm256_div_ps(top, _mm256_sub_ps(max, min));
    let mut scale = _mm256_div_ps(one, iscale);
    let mut codes = [zero; GROUP];
    let mut searching = varied;
    for _ in 0..ntry {
        if _mm256_movemask_ps(searching) == 0 {
            break;
        }
        let (mut sumlx, mut suml2, mut changed) = (zero, zero, zero);
        for (&value, code) in v.iter().zip(&mut codes) {
            let over = _mm256_sub_ps(value, min);
            let l = rounded_within(_mm256_mul_ps(iscale, over), top);
            changed = _mm256_or_ps(changed, _mm256_cmp_ps::<_CMP_NEQ_OQ>(l, *code));
            *code = l;
            sumlx = _mm256_add_ps(sumlx, _mm256_mul_ps(over, l));
            suml2 = _mm256_add_ps(suml2, _mm256_mul_ps(l, l));
        }
        let next_scale = _mm256_div_ps(sumlx, suml2);
        let mut sum = _mm256_set1_ps(-0.0);
        for (&value, &l) in v.iter().zip(&codes) {
            let left = _mm256_sub_ps(value, _mm256_mul_ps(next_scale, l));
            sum = _mm256_add_ps(sum, left);
        }
        let mean = _mm256_div_ps(sum, _mm256_set1_ps(GROUP as f32));
        let above = _mm256_cmp_ps::<_CMP_GT_OQ>(mean, zero);
        let next_min = _mm256_andnot_ps(above, mean);
        // A group whose codes stood still last round keeps what it had.
        scale = _mm256_blendv_ps(scale, next_scale, searching);
        min = _mm256_blendv_ps(min, next_min, searching);
        iscale = _mm256_blendv_ps(iscale, _mm256_div_ps(one, next_scale), searching);
        searching = _mm256_and_ps(searching, changed);
    }
    let (mut scales, mut mins) = ([0f32; LANES], [0f32; LANES]);
    let negated = _mm256_xor_ps(min, _mm256_set1_ps(-0.0));
    // SAFETY: each array is eight floats.
    unsafe {
        _mm256_storeu_ps(scales.as_mut_ptr(), _mm256_and_ps(scale, varied));
        _mm256_storeu_ps(mins.as_mut_ptr(), _mm256_and_ps(negated, varied));
    }
    (scales, mins)
}

/// The codes of one group: each value plus `dm`, over `d`, within `0 ..= 3`.
#[target_feature(enable = "avx2")]
pub(super) fn group_codes(x: &[f32; GROUP], d: f32, dm: f32, out: &mut [u8; GROUP]) {
    let (d, dm, top) = (_mm256_set1_ps(d), _mm256_set1_ps(dm), _mm256_set1_ps(3.0));
    // SAFETY: each half of `x` is eight floats.
    let (a, b) = unsafe {
        (
            _mm256_loadu_ps(x.as_ptr()),
            _mm256_loadu_ps(x[LANES..].as_ptr()),
        )
    };
    let code = |v| _mm256_cvtps_epi32(rounded_within(_mm256_div_ps(_mm256_add_ps(v, dm), d), top));
    let words = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(code(a), code(b)));
    let bytes = _mm_packus_epi16(
        _mm256_castsi256_si128(words),
        _mm256_extracti128_si256::<1>(words),
    );
    // SAFETY: `out` is sixteen bytes.
    unsafe { _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, bytes) };
}
