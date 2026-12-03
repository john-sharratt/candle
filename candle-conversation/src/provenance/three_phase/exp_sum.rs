//! A row's softmax sum, `Σ_t exp(x_t · s − off)`, and its largest value, at
//! the widest vectors the CPU has.
//!
//! The exponential is computed in lanes the compiler vectorises: `x · log₂e`
//! split into an integer `k` and a remainder `r` in ±ln2/2 (rounded through
//! the 1.5 · 2²³ shift, exact for every `k` in range), `e^r` by its Taylor
//! series to the seventh term, and `2^k` laid straight into the exponent
//! bits. Arguments below −87 are taken at −87, `e^−87 ≈ 1.6 × 10⁻³⁸`: a row's
//! sum always holds a term near 1 or is carried against one, so a term that
//! small never reaches the sum's last bit.

/// `log₂ e`.
const LOG2E: f32 = std::f32::consts::LOG2_E;
/// `ln 2` in two parts, the first exact in few bits, so `x − k · ln 2` loses
/// nothing for the `k` that occur.
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
/// `1.5 · 2²³`: added and taken away, it rounds a float to an integer.
const SHIFT: f32 = 12_582_912.0;
/// Lanes a pass; sixteen floats fill one AVX-512 register, two AVX2 ones.
const LANES: usize = 16;

/// `e^x`, for `x ≤ 88`, to about one part in 10⁷.
#[inline(always)]
fn exp_lane(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let shifted = x * LOG2E + SHIFT;
    let k = shifted - SHIFT;
    let bits = shifted.to_bits().wrapping_sub(SHIFT.to_bits()) as i32;
    let r = x - k * LN2_HI - k * LN2_LO;
    let p = 1.0
        + r * (1.0
            + r * (1.0 / 2.0
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r / 5040.0))))));
    p * f32::from_bits(((bits + 127) << 23) as u32)
}

#[inline(always)]
fn exp_sum_lanes(row: &[f32], s: f32, off: f32) -> f32 {
    let mut acc = [0f32; LANES];
    let (chunks, rest) = row.as_chunks::<LANES>();
    for c in chunks {
        for (a, &x) in acc.iter_mut().zip(c) {
            *a += exp_lane(x * s - off);
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for &x in rest {
        sum += exp_lane(x * s - off);
    }
    sum
}

#[inline(always)]
fn max_lanes(row: &[f32]) -> f32 {
    let mut acc = [f32::NEG_INFINITY; LANES];
    let (chunks, rest) = row.as_chunks::<LANES>();
    for c in chunks {
        for (a, &x) in acc.iter_mut().zip(c) {
            *a = if x > *a { x } else { *a };
        }
    }
    let mut m = acc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for &x in rest {
        m = m.max(x);
    }
    m
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn exp_sum_avx512(row: &[f32], s: f32, off: f32) -> f32 {
    exp_sum_lanes(row, s, off)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_sum_avx2(row: &[f32], s: f32, off: f32) -> f32 {
    exp_sum_lanes(row, s, off)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn max_avx512(row: &[f32]) -> f32 {
    max_lanes(row)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn max_avx2(row: &[f32]) -> f32 {
    max_lanes(row)
}

/// `Σ_t exp(row[t] · s − off)`.
pub fn exp_sum(row: &[f32], s: f32, off: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has AVX-512F, checked just above.
            return unsafe { exp_sum_avx512(row, s, off) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: the CPU has AVX2 and FMA, checked just above.
            return unsafe { exp_sum_avx2(row, s, off) };
        }
    }
    exp_sum_lanes(row, s, off)
}

/// `row`'s largest value; −∞ for an empty row.
pub fn row_max(row: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has AVX-512F, checked just above.
            return unsafe { max_avx512(row) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2, checked just above.
            return unsafe { max_avx2(row) };
        }
    }
    max_lanes(row)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The exponential is the library's to float rounding everywhere it is
    /// used**: `e^0` is 1 to the bit, and every argument from −87 to 1 in
    /// steps of 1/64 agrees with the library's to 2 × 10⁻⁷ relative.
    #[test]
    fn the_exponential_is_the_librarys_to_float_rounding() {
        assert_eq!(exp_lane(0.0), 1.0);
        for i in 0..=88 * 64 {
            let x = -87.0 + i as f32 / 64.0;
            let (got, want) = (exp_lane(x), x.exp());
            assert!(
                (got - want).abs() <= 2e-7 * want,
                "e^{x}: {got} against {want}"
            );
        }
    }

    /// **A row's sum and maximum are the plain loop's**, over rows of 0 to 40
    /// values (whole passes of 16 and remainders), at a temperature and an
    /// offset.
    #[test]
    fn sums_and_maxima_are_the_plain_loops() {
        for len in 0..=40 {
            let row: Vec<f32> = (0..len)
                .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.75)
                .collect();
            let (s, off) = (0.5, 3.0);
            let want: f32 = row.iter().map(|&x| (x * s - off).exp()).sum();
            let got = exp_sum(&row, s, off);
            assert!(
                (got - want).abs() <= 1e-6 * want.max(1e-30),
                "{len}: {got} against {want}"
            );
            let want_max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(row_max(&row), want_max, "{len}");
        }
    }
}
