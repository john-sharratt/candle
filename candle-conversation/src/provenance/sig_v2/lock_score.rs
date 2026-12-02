//! A section's phase-lock evidence for a question, on the CPU — the reference
//! the fused lock kernel is held to (`docs/results/provenance_hit_maps_2026-12-01.md`
//! §7.4, `docs/provenance_selection_v2.md` §5).
//!
//! From each signed layer's readings `x_l(t, i)` of section token `t` against
//! question token `i`:
//! 1. **Standardise per question row.** `z_l = (x_l − μ_{i,l}) / σ_{i,l}`, the
//!    row's statistics over the pool ([`RowStats`]). A question token that
//!    agrees with everything — the chat framing — reads near 0 everywhere.
//! 2. **Filter each layer for phase locks** (`locks_ref::filter`): a 7-pair
//!    diagonal less its anti-diagonal, floored at 0.
//! 3. **Combine the layers** ([`Combine`]): a lock all three layers share is the
//!    hit's mark, so the weakest layer is the default reading.
//! 4. **The best ordered run** ([`best_run`]): consecutive pairs along one
//!    diagonal with the combined value at least θ, scored by their sum. Its
//!    patch is the mean, over the section tokens it crosses, of each token's
//!    column mean of `z` (every layer, every question row).
//! 5. **Evidence**: `E = sum · (1 + λ · max(0, patch))`.

use super::params::SIG_LAYERS;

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

/// One question row's readings over a pool, summed for its mean and spread.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RowStats {
    pub sum: f64,
    pub sq: f64,
    pub n: u64,
}

impl RowStats {
    /// Fold one reading in.
    pub fn add(&mut self, x: f32) {
        let x = x as f64;
        self.sum += x;
        self.sq += x * x;
        self.n += 1;
    }

    /// Fold another's readings in.
    pub fn merge(&mut self, o: &RowStats) {
        self.sum += o.sum;
        self.sq += o.sq;
        self.n += o.n;
    }

    /// The mean and the standard deviation, never below `f32::EPSILON`.
    pub fn mean_sd(&self) -> (f32, f32) {
        let n = self.n.max(1) as f64;
        let mean = self.sum / n;
        let var = (self.sq / n - mean * mean).max(0.0);
        (mean as f32, (var.sqrt() as f32).max(f32::EPSILON))
    }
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

/// The best run of `w` (`[t][i]`, `n_q` question tokens): consecutive pairs
/// along one diagonal, each at least `theta`, the largest sum — the first in
/// diagonal order on a tie. A section with none has the empty run.
pub fn best_run(w: &[f32], col_mean: &[f32], n_q: usize, theta: f32) -> Run {
    let n_t = w.len() / n_q.max(1);
    let mut best = Run::default();
    // Diagonal `d = t − i + (n_q − 1)`, walked by increasing `i`.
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

    /// **A row's mean and spread are its readings'**: 1, 3 have mean 2 and
    /// spread 1; merged with 5 they are 3 and √(8/3).
    #[test]
    fn a_rows_mean_and_spread_are_its_readings() {
        let mut a = RowStats::default();
        a.add(1.0);
        a.add(3.0);
        assert_eq!(a.mean_sd(), (2.0, 1.0));
        let mut b = RowStats::default();
        b.add(5.0);
        a.merge(&b);
        let (m, s) = a.mean_sd();
        assert_eq!(m, 3.0);
        assert_eq!(s, (8.0f64 / 3.0).sqrt() as f32);
    }

    /// **Each value is standardised by its own row**: two rows, means 1 and
    /// 10, spreads 2 and 5.
    #[test]
    fn each_value_is_standardised_by_its_row() {
        let x = [3.0, 20.0, 1.0, 0.0];
        let z = standardise(&x, 2, &[(1.0, 2.0), (10.0, 5.0)]);
        assert_eq!(z, vec![1.0, 2.0, 0.0, -2.0]);
    }

    /// **The combines read the same three values three ways**: 3, 1, 2 is 1
    /// under the minimum, min(3, 1.5) = 1.5 with L15 required, 6 summed.
    #[test]
    fn the_combines_read_three_values_three_ways() {
        let (a, b, c) = ([3.0f32], [1.0f32], [2.0f32]);
        assert_eq!(combine([&a, &b, &c], Combine::Min), vec![1.0]);
        assert_eq!(combine([&a, &b, &c], Combine::FirstRequired), vec![1.5]);
        assert_eq!(combine([&a, &b, &c], Combine::Sum), vec![6.0]);
    }

    /// **A column mean is over every layer and every question row**: one
    /// section token, two rows, layer values 1+3, 2+2, 0+4: 12 over 6.
    #[test]
    fn a_column_mean_is_over_layers_and_rows() {
        let (a, b, c) = ([1.0f32, 3.0], [2.0f32, 2.0], [0.0f32, 4.0]);
        assert_eq!(column_means([&a, &b, &c], 2), vec![2.0]);
    }

    /// **The best run follows one diagonal while it holds θ.** A 5 × 3 map
    /// (`[t][i]`) with a run of three along `t = i + 1` (values 2, 3, 4) and a
    /// lone 6 off it: the run sums 9 over 3 pairs and beats the lone 6 until θ
    /// cuts the run below it.
    #[test]
    fn the_best_run_follows_one_diagonal() {
        let n_q = 3;
        let mut w = vec![0f32; 5 * n_q];
        w[n_q] = 2.0; // (t 1, i 0)
        w[2 * n_q + 1] = 3.0; // (t 2, i 1)
        w[3 * n_q + 2] = 4.0; // (t 3, i 2)
        w[4 * n_q] = 6.0; // (t 4, i 0): alone
        let col: Vec<f32> = (0..5).map(|t| t as f32).collect();
        let r = best_run(&w, &col, n_q, 1.0);
        assert_eq!((r.sum, r.len), (9.0, 3));
        assert_eq!(r.patch, (1.0 + 2.0 + 3.0) / 3.0);
        // At θ 3 the run breaks at its first pair: 3 + 4 = 7 still beats 6.
        let r = best_run(&w, &col, n_q, 3.0);
        assert_eq!((r.sum, r.len), (7.0, 2));
        // At θ 5 only the lone 6 holds.
        let r = best_run(&w, &col, n_q, 5.0);
        assert_eq!((r.sum, r.len, r.patch), (6.0, 1, 4.0));
        assert_eq!(best_run(&w, &col, n_q, 10.0), Run::default());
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
