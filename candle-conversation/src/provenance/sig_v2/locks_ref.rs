//! The phase-lock filter on the CPU (`docs/provenance_selection_v2.md` §5.3),
//! and a filtered map's features for the offline harnesses.
//!
//! - **Filter** ([`filter`]). At a pair at least [`HALF`] from every edge of
//!   its section's matrix, `f = max(0, (D − A) / 7)`: `D` the sum of the 7
//!   pairs on its diagonal, `A` on its anti-diagonal, each added from −3 to
//!   +3. Elsewhere 0. The fused lock kernel (`prov_lock_score.cu`) filters in
//!   this arithmetic and this order, so the two agree exactly; its score is
//!   `super::lock_score`'s.
//! - **Features** ([`features`]). A filtered map's peak (its largest `f`, the
//!   first in row order on a tie), the locked run through it, its longest
//!   locked run and its runs of [`LONG_RUN`] or more, a run being consecutive
//!   pairs along one diagonal with `f ≥ θ` — what the hit maps print.

/// Half the diagonal kernel: 7 pairs.
pub const HALF: usize = 3;

/// A locked run at least this long is a long run.
pub const LONG_RUN: usize = 8;

/// A filtered map's lock features.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LockFeatures {
    pub peak: f32,
    pub run_at_peak: u32,
    pub longest: u32,
    pub long_runs: u32,
}

/// The filtered matrix of a section's pairs `z` (`[t][i]`, `n_q` question
/// tokens).
pub fn filter(z: &[f32], n_q: usize) -> Vec<f32> {
    let n_t = z.len() / n_q.max(1);
    let at = |t: usize, i: usize| z[t * n_q + i];
    let mut f = vec![0.0f32; z.len()];
    if n_t <= 2 * HALF || n_q <= 2 * HALF {
        return f;
    }
    for t in HALF..n_t - HALF {
        for i in HALF..n_q - HALF {
            let (mut d, mut a) = (0.0f32, 0.0f32);
            for k in 0..=2 * HALF {
                d += at(t + k - HALF, i + k - HALF);
                a += at(t + HALF - k, i + k - HALF);
            }
            f[t * n_q + i] = ((d - a) / 7.0).max(0.0);
        }
    }
    f
}

/// A section's features from its filtered matrix `f` (`[t][i]`) and θ.
pub fn features(f: &[f32], n_q: usize, theta: f32) -> LockFeatures {
    let n_t = f.len() / n_q.max(1);
    let at = |t: usize, i: usize| f[t * n_q + i];
    // The peak: the largest f, the first in row order (question token, then
    // section token) on a tie.
    let (mut peak, mut pi, mut pt) = (0.0f32, 0usize, 0usize);
    for i in 0..n_q {
        for t in 0..n_t {
            if at(t, i) > peak {
                (peak, pi, pt) = (at(t, i), i, t);
            }
        }
    }
    let mut out = LockFeatures {
        peak,
        ..Default::default()
    };
    // Every diagonal, by its offset t − i.
    for off in -(n_q as isize - 1)..n_t as isize {
        let mut run = 0u32;
        let mut start = 0usize;
        let i0 = (-off).max(0) as usize;
        let mut i = i0;
        loop {
            let t = i as isize + off;
            let on = i < n_q && t >= 0 && (t as usize) < n_t && at(t as usize, i) >= theta;
            if on {
                if run == 0 {
                    start = i;
                }
                run += 1;
            } else {
                if run > 0 {
                    out.longest = out.longest.max(run);
                    out.long_runs += u32::from(run as usize >= LONG_RUN);
                    if peak > 0.0
                        && pt as isize - pi as isize == off
                        && (start..start + run as usize).contains(&pi)
                    {
                        out.run_at_peak = run;
                    }
                }
                run = 0;
                if i >= n_q || t >= n_t as isize {
                    break;
                }
            }
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An ordered run survives the filter and is found as one run; its
    /// mirror is not.** A 24 × 30 matrix (t × i) of zeros with a 16-pair
    /// line of ones down a diagonal.
    #[test]
    fn an_ordered_run_is_one_run() {
        let (n_t, n_q) = (24, 30);
        let mut z = vec![0.0f32; n_t * n_q];
        for k in 0..16 {
            z[(4 + k) * n_q + (6 + k)] = 1.0;
        }
        let f = filter(&z, n_q);
        // Mid-line: all 7 on the line, less the 1 the anti-diagonal shares.
        assert_eq!(f[11 * n_q + 13], 6.0 / 7.0);
        assert_eq!(f[11 * n_q + 14], 0.0);
        // At θ 0.8 only the pairs whose whole kernel lies on the line (6/7)
        // lock; the line's ends (5/7 and less) do not.
        let got = features(&f, n_q, 0.8);
        assert_eq!(
            got,
            LockFeatures {
                peak: 6.0 / 7.0,
                run_at_peak: 10,
                longest: 10,
                long_runs: 1,
            }
        );
        let mut m = vec![0.0f32; n_t * n_q];
        for k in 0..16 {
            m[(4 + k) * n_q + (25 - k)] = 1.0;
        }
        let f = filter(&m, n_q);
        assert_eq!(f.iter().copied().fold(0.0f32, f32::max), 1.0 / 7.0);
        assert_eq!(features(&f, n_q, 0.5).long_runs, 0);
    }
}
