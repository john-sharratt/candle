//! The phase-lock score's variants the `lock-score` sweep compares
//! (`docs/results/provenance_hit_maps_2026-12-01.md` §7.5): ways to make the
//! three layers one, and a run's patch support. The score that won is
//! `sig_v2::lock_score`'s, which the fused kernel computes; these are the
//! alternatives it was measured against.

use candle_conversation::provenance::sig_v2::SIG_LAYERS;

/// How the layers' filtered values make one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Combine {
    /// The weakest layer: a stroke counts only where all three share it.
    Min,
    /// L15 required, the late layers as support: `min(f₀, ½(f₁ + f₂))`.
    FirstRequired,
    /// Their sum.
    Sum,
}

/// `x` (`[t][i]`, `n_q` question tokens) standardised by each question row's
/// mean and spread.
pub fn standardise(x: &[f32], n_q: usize, mean_sd: &[(f32, f32)]) -> Vec<f32> {
    x.iter()
        .enumerate()
        .map(|(k, &v)| {
            let (m, s) = mean_sd[k % n_q];
            (v - m) / s
        })
        .collect()
}

/// Each section token's column mean of `z` over every layer and question row:
/// `[t]`.
pub fn column_means(z: [&[f32]; SIG_LAYERS], n_q: usize) -> Vec<f32> {
    let n_t = z[0].len() / n_q.max(1);
    let per = (SIG_LAYERS * n_q).max(1) as f32;
    (0..n_t)
        .map(|t| {
            z.iter()
                .map(|zl| zl[t * n_q..(t + 1) * n_q].iter().sum::<f32>())
                .sum::<f32>()
                / per
        })
        .collect()
}

/// The layers' filtered values `f` made one under `how`.
pub fn combine(f: [&[f32]; SIG_LAYERS], how: Combine) -> Vec<f32> {
    (0..f[0].len())
        .map(|k| match how {
            Combine::Min => f[0][k].min(f[1][k]).min(f[2][k]),
            Combine::FirstRequired => f[0][k].min(0.5 * (f[1][k] + f[2][k])),
            Combine::Sum => f[0][k] + f[1][k] + f[2][k],
        })
        .collect()
}

/// A section's best ordered run.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Run {
    /// Its pairs' combined values, summed.
    pub sum: f32,
    /// Its pairs.
    pub len: u32,
    /// The mean column mean of the section tokens it crosses.
    pub patch: f32,
}

/// The best run of `w` (`[t][i]`, `n_q` question tokens) with its patch:
/// consecutive pairs along one diagonal, each at least `theta`, the largest
/// sum — the first in diagonal order on a tie.
pub fn best_run(w: &[f32], col_mean: &[f32], n_q: usize, theta: f32) -> Run {
    let n_t = w.len() / n_q.max(1);
    let mut best = Run::default();
    for d in 0..n_t + n_q.saturating_sub(1) {
        let (mut sum, mut len, mut patch) = (0f32, 0u32, 0f32);
        for i in 0..n_q {
            let Some(t) = (d + i).checked_sub(n_q - 1) else {
                continue;
            };
            if t >= n_t {
                break;
            }
            let v = w[t * n_q + i];
            if v >= theta {
                sum += v;
                len += 1;
                patch += col_mean[t];
                if sum > best.sum {
                    best = Run {
                        sum,
                        len,
                        patch: patch / len as f32,
                    };
                }
            } else {
                (sum, len, patch) = (0.0, 0, 0.0);
            }
        }
    }
    best
}

/// A run's evidence: its sum, lifted by its patch at weight `lambda`.
pub fn evidence(run: &Run, lambda: f32) -> f32 {
    run.sum * (1.0 + lambda * run.patch.max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The combines read the same three values three ways**: 3, 1, 2 is 1
    /// under the minimum, min(3, 1.5) = 1.5 with L15 required, 6 summed.
    #[test]
    fn the_combines_read_three_values_three_ways() {
        let (a, b, c) = ([3.0f32], [1.0f32], [2.0f32]);
        assert_eq!(combine([&a, &b, &c], Combine::Min), vec![1.0]);
        assert_eq!(combine([&a, &b, &c], Combine::FirstRequired), vec![1.5]);
        assert_eq!(combine([&a, &b, &c], Combine::Sum), vec![6.0]);
    }

    /// **Each value is standardised by its own row**: two rows, means 1 and
    /// 10, spreads 2 and 5.
    #[test]
    fn each_value_is_standardised_by_its_row() {
        let x = [3.0, 20.0, 1.0, 0.0];
        let z = standardise(&x, 2, &[(1.0, 2.0), (10.0, 5.0)]);
        assert_eq!(z, vec![1.0, 2.0, 0.0, -2.0]);
    }

    /// **A column mean is over every layer and every question row**: one
    /// section token, two rows, layer values 1+3, 2+2, 0+4: 12 over 6.
    #[test]
    fn a_column_mean_is_over_layers_and_rows() {
        let (a, b, c) = ([1.0f32, 3.0], [2.0f32, 2.0], [0.0f32, 4.0]);
        assert_eq!(column_means([&a, &b, &c], 2), vec![2.0]);
    }

    /// **The run's patch is the mean column mean under it**: a run of three
    /// along `t = i + 1` over columns 1, 2, 3 of means 1, 2, 3.
    #[test]
    fn a_runs_patch_is_the_columns_under_it() {
        let n_q = 3;
        let mut w = vec![0f32; 5 * n_q];
        w[n_q] = 2.0;
        w[2 * n_q + 1] = 3.0;
        w[3 * n_q + 2] = 4.0;
        let col: Vec<f32> = (0..5).map(|t| t as f32).collect();
        let r = best_run(&w, &col, n_q, 1.0);
        assert_eq!((r.sum, r.len, r.patch), (9.0, 3, 2.0));
    }

    /// **Evidence is the run's sum lifted by its patch**, a negative patch
    /// lifting nothing.
    #[test]
    fn evidence_is_the_sum_lifted_by_the_patch() {
        let r = Run {
            sum: 10.0,
            len: 4,
            patch: 0.5,
        };
        assert_eq!(evidence(&r, 2.0), 20.0);
        assert_eq!(evidence(&r, 0.0), 10.0);
        let low = Run { patch: -1.0, ..r };
        assert_eq!(evidence(&low, 2.0), 10.0);
    }
}
