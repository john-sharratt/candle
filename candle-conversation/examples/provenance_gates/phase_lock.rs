//! A probe's phase locks with one section: consecutive probe tokens agreeing
//! with consecutive section tokens (`docs/results/provenance_hit_maps_2026-12-01.md` §5).
//!
//! Every (probe token, section token) pair's agreement is taken over the
//! fold groups that carry the match (groups 1 and 2; group 0 agrees at
//! chance), each group standardised over the matrix and the two summed. A
//! diagonal filter keeps only ordered runs: the mean along a short diagonal
//! through a pair less the mean along the anti-diagonal through it, floored
//! at zero, so loud rows, loud columns and plain smoothness cancel. Both
//! means come from prefix sums along their diagonals, so the filter is
//! linear in the matrix. Pairs within the kernel's reach of an edge are left
//! out: the filter sees too little of them.
//!
//! The features a section is read by: its strongest filtered point, the
//! length of the locked run through that point, its longest locked run and
//! its count of long runs — a run being consecutive filtered pairs along one
//! diagonal above the matrix's own 99th percentile.

use candle_conversation::provenance::WideQSig;

/// Fold groups a signature folds its layers into.
const GROUPS: usize = 3;

/// The groups whose agreement carries the match.
const CARRYING: [usize; 2] = [1, 2];

/// Half the diagonal kernel's length: 7 tokens.
pub const HALF: usize = 3;

/// A run at least this long is a long run.
pub const LONG_RUN: usize = 8;

/// A section's phase locks with a probe.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Locks {
    /// The strongest filtered point.
    pub peak: f32,
    /// The locked run through it.
    pub run_at_peak: usize,
    /// The longest locked run.
    pub longest: usize,
    /// Locked runs of [`LONG_RUN`] or more.
    pub long_runs: usize,
}

/// The agreement of `a` and `b` over group `g`'s words.
fn group_agreement(a: &WideQSig, b: &WideQSig, g: usize) -> f32 {
    let per = a.words.len() / GROUPS;
    let r = g * per..(g + 1) * per;
    let differ: u32 = a.words[r.clone()]
        .iter()
        .zip(&b.words[r])
        .map(|(x, y)| (x ^ y).count_ones())
        .sum();
    1.0 - differ as f32 / (per * 64) as f32
}

/// The carrying groups' agreements over `probe` × `section`, each
/// standardised over the matrix, summed: row-major, `probe.len()` rows.
pub fn standardised(probe: &[WideQSig], section: &[WideQSig]) -> Vec<f32> {
    let n = probe.len() * section.len();
    let mut out = vec![0.0f32; n];
    let mut g_vals = vec![0.0f32; n];
    for g in CARRYING {
        let mut k = 0;
        for p in probe {
            for s in section {
                g_vals[k] = group_agreement(p, s, g);
                k += 1;
            }
        }
        let mean = g_vals.iter().sum::<f32>() / n.max(1) as f32;
        let var = g_vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n.max(1) as f32;
        let sd = var.sqrt().max(f32::EPSILON);
        for (o, v) in out.iter_mut().zip(&g_vals) {
            *o += (v - mean) / sd;
        }
    }
    out
}

/// The diagonal filter over `z` (`rows` × `cols`, row-major): at each pair
/// at least [`HALF`] from every edge, the mean of the `2·HALF + 1` pairs
/// along its diagonal less the mean along its anti-diagonal, floored at
/// zero; elsewhere zero.
pub fn filtered(z: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let at = |i: usize, j: usize| i * cols + j;
    // Prefix sums: `d` along down-right diagonals, `a` along down-left. A
    // prefix before the matrix's edge is zero.
    let mut d = vec![0.0f32; rows * cols];
    let mut a = vec![0.0f32; rows * cols];
    let up_left = |d: &[f32], i: usize, j: usize| (i > 0 && j > 0).then(|| d[at(i - 1, j - 1)]);
    let up_right =
        |a: &[f32], i: usize, j: usize| (i > 0 && j + 1 < cols).then(|| a[at(i - 1, j + 1)]);
    for i in 0..rows {
        for j in 0..cols {
            let v = z[at(i, j)];
            d[at(i, j)] = v + up_left(&d, i, j).unwrap_or(0.0);
            a[at(i, j)] = v + up_right(&a, i, j).unwrap_or(0.0);
        }
    }
    let mut out = vec![0.0f32; rows * cols];
    if rows <= 2 * HALF || cols <= 2 * HALF {
        return out;
    }
    let len = (2 * HALF + 1) as f32;
    for i in HALF..rows - HALF {
        for j in HALF..cols - HALF {
            // The diagonal (i-H, j-H) ..= (i+H, j+H), and the anti-diagonal
            // (i-H, j+H) ..= (i+H, j-H), each a prefix difference.
            let (top, left, right) = (i - HALF, j - HALF, j + HALF);
            let diag = d[at(i + HALF, right)] - up_left(&d, top, left).unwrap_or(0.0);
            let anti = a[at(i + HALF, left)] - up_right(&a, top, right).unwrap_or(0.0);
            out[at(i, j)] = ((diag - anti) / len).max(0.0);
        }
    }
    out
}

/// The 99th percentile of `f`'s interior pairs.
fn interior_p99(f: &[f32], rows: usize, cols: usize) -> f32 {
    let mut v: Vec<f32> = (HALF..rows.saturating_sub(HALF))
        .flat_map(|i| (HALF..cols.saturating_sub(HALF)).map(move |j| (i, j)))
        .map(|(i, j)| f[i * cols + j])
        .collect();
    if v.is_empty() {
        return f32::INFINITY;
    }
    let k = ((v.len() - 1) as f32 * 0.99) as usize;
    let (_, nth, _) = v.select_nth_unstable_by(k, f32::total_cmp);
    *nth
}

/// The locks in a filtered matrix.
pub fn locks_of(f: &[f32], rows: usize, cols: usize) -> Locks {
    if rows <= 2 * HALF || cols <= 2 * HALF {
        return Locks::default();
    }
    // A run is at or above the 99th percentile, and never at zero: a
    // matrix the filter left empty has no runs.
    let thr = interior_p99(f, rows, cols).max(f32::MIN_POSITIVE);
    let (mut peak, mut pi, mut pj) = (0.0f32, 0usize, 0usize);
    for i in HALF..rows - HALF {
        for j in HALF..cols - HALF {
            let v = f[i * cols + j];
            if v > peak {
                (peak, pi, pj) = (v, i, j);
            }
        }
    }
    let (mut longest, mut long_runs, mut run_at_peak) = (0usize, 0usize, 0usize);
    // Every diagonal, by its offset `j - i`.
    for offset in -(rows as isize)..cols as isize {
        let (mut run, mut start) = (0usize, 0usize);
        for i in 0..=rows {
            let j = i as isize + offset;
            let on = i < rows && j >= 0 && (j as usize) < cols && f[i * cols + j as usize] >= thr;
            if on {
                if run == 0 {
                    start = i;
                }
                run += 1;
            } else if run > 0 {
                longest = longest.max(run);
                long_runs += usize::from(run >= LONG_RUN);
                if pj as isize - pi as isize == offset && (start..start + run).contains(&pi) {
                    run_at_peak = run;
                }
                run = 0;
            }
        }
    }
    Locks {
        peak,
        run_at_peak,
        longest,
        long_runs,
    }
}

/// `probe`'s phase locks with `section`.
pub fn locks(probe: &[WideQSig], section: &[WideQSig]) -> Locks {
    let z = standardised(probe, section);
    let f = filtered(&z, probe.len(), section.len());
    locks_of(&f, probe.len(), section.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An ordered run survives the filter; its mirror does not.** A
    /// 24 × 30 matrix of zeros with a 16-pair line of ones down a diagonal
    /// filters to that line — at full strength on the 10 pairs whose whole
    /// kernel lies on it. The same line along an anti-diagonal leaves only
    /// the single crossings of other diagonals with it, at 1/7, each smeared
    /// along its diagonal no further than the kernel's 7: no long run.
    #[test]
    fn an_ordered_run_survives_and_its_mirror_does_not() {
        let (rows, cols) = (24, 30);
        let mut z = vec![0.0f32; rows * cols];
        for k in 0..16 {
            z[(4 + k) * cols + (6 + k)] = 1.0;
        }
        let f = filtered(&z, rows, cols);
        // Mid-line: all 7 of the diagonal on the line, and the centre the
        // anti-diagonal shares with it.
        assert_eq!(f[11 * cols + 13], 6.0 / 7.0);
        // Off the line by one column: nothing on its diagonal.
        assert_eq!(f[11 * cols + 14], 0.0);
        let l = locks_of(&f, rows, cols);
        assert_eq!(
            l,
            Locks {
                peak: 6.0 / 7.0,
                run_at_peak: 10,
                longest: 10,
                long_runs: 1,
            }
        );

        let mut m = vec![0.0f32; rows * cols];
        for k in 0..16 {
            m[(4 + k) * cols + (25 - k)] = 1.0;
        }
        let f = filtered(&m, rows, cols);
        assert_eq!(f.iter().copied().fold(0.0f32, f32::max), 1.0 / 7.0);
        let l = locks_of(&f, rows, cols);
        assert!(l.longest <= 2 * HALF + 1, "{l:?}");
        assert_eq!(l.long_runs, 0);
    }

    /// **A loud row and a loud column cancel**: they lie on the diagonal and
    /// the anti-diagonal alike.
    #[test]
    fn loud_rows_and_columns_cancel() {
        let (rows, cols) = (16, 16);
        let mut z = vec![0.0f32; rows * cols];
        for j in 0..cols {
            z[7 * cols + j] = 5.0;
        }
        for i in 0..rows {
            z[i * cols + 9] += 3.0;
        }
        assert!(filtered(&z, rows, cols).iter().all(|&v| v.abs() < 1e-5));
    }

    /// **Edges are left out**, and a matrix too small for the kernel has no
    /// locks.
    #[test]
    fn edges_are_left_out() {
        let z = vec![1.0f32; 6 * 6];
        assert!(filtered(&z, 6, 6).iter().all(|&v| v == 0.0));
        assert_eq!(locks_of(&z, 6, 6), Locks::default());
    }

    /// **The carrying groups are standardised and summed**; group 0 does not
    /// count.
    #[test]
    fn group_zero_does_not_count() {
        let sig = |w: [u64; 3]| WideQSig {
            n_heads: 3,
            words: w.to_vec(),
        };
        let probe = [sig([0, 0, 0])];
        // Group 0 differs everywhere; groups 1 and 2 agree with the first
        // section token and not the second.
        let section = [sig([u64::MAX, 0, 0]), sig([0, u64::MAX, u64::MAX])];
        let z = standardised(&probe, &section);
        assert_eq!(z, vec![2.0, -2.0]);
    }
}
