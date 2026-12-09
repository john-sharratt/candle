//! A section's phase-lock score for a question, on the CPU — the reference
//! the fused lock kernel (`prov_lock_score.cu`) is held to, exactly
//! (`docs/provenance_selection_v2.md` §5,
//! `docs/results/provenance_hit_maps_2026-12-01.md` §7.5).
//!
//! From each signed layer's readings `x_l(t, i)` of section token `t` against
//! question token `i` (`super::dot::scaled`, both sides' magnitudes):
//! 1. **Level each reading by its row's spread** over the pool ([`RowStats`],
//!    [`levels`]): `y_l = round(x_l · k_l(i))`, `k_l(i) = (1 / σ_l(i)) ·`
//!    [`LEVEL`], clamped to ±[`LEVEL_MAX`] — the reading in 1/1024ths of a
//!    standard deviation, an integer. The row's mean is not subtracted: the
//!    filter adds each pair and subtracts its anti-diagonal partner in the
//!    same row, so a mean cancels.
//! 2. **Filter each layer for phase locks** ([`filter`]): at a pair at least
//!    3 from every edge, `f = max(0, D − A)`, `D` the 7 levels on its diagonal
//!    and `A` on its anti-diagonal; elsewhere 0.
//! 3. **The layers added** ([`summed`]): a lock held on every layer counts
//!    three times, one held on a single layer once.
//! 4. **The best run** ([`best_run`]): consecutive pairs along one diagonal,
//!    each at least [`THETA`], their values added; the largest sum is the
//!    section's score.
//!
//! Past the levels every step is integer arithmetic, exact in any order: the
//! kernel can add in whatever order its threads take and still agree to the
//! last unit.

use std::ops::Range;

use super::locks_ref::HALF;
use super::params::SIG_LAYERS;

/// Levels a standard deviation.
pub const LEVEL: f32 = 1024.0;

/// A level's magnitude, at most.
pub const LEVEL_MAX: i32 = 1 << 19;

/// A run's threshold on the layers' summed `D − A`: 2 standard deviations of
/// the mean over the filter's 7 pairs, `7 · 2 ·` [`LEVEL`] — the best of the
/// sweep over 0.5–5.7 on the tuning questions
/// (`docs/provenance_selection_v2.md` §5.4, §10.1).
pub const THETA: i32 = 7 * 2 * 1024;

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

/// A row's level factor from its spread: `(1 / σ) ·` [`LEVEL`].
pub fn level_factor(sd: f32) -> f32 {
    (1.0 / sd) * LEVEL
}

/// A reading's level under factor `k`: `round(x · k)`, ties to even, clamped
/// to ±[`LEVEL_MAX`].
pub fn level(x: f32, k: f32) -> i32 {
    let m = LEVEL_MAX as f32;
    (x * k).round_ties_even().clamp(-m, m) as i32
}

/// `x` (`[t][i]`, `n_q` question tokens) levelled by each question row's
/// spread `sd`.
pub fn levels(x: &[f32], n_q: usize, sd: &[f32]) -> Vec<i32> {
    let k: Vec<f32> = sd.iter().map(|&s| level_factor(s)).collect();
    x.iter()
        .enumerate()
        .map(|(j, &v)| level(v, k[j % n_q]))
        .collect()
}

/// The filtered levels of a section (`[t][i]`, `n_q` question tokens).
pub fn filter(y: &[i32], n_q: usize) -> Vec<i32> {
    let n_t = y.len() / n_q.max(1);
    let at = |t: usize, i: usize| y[t * n_q + i];
    let mut f = vec![0i32; y.len()];
    if n_t <= 2 * HALF || n_q <= 2 * HALF {
        return f;
    }
    for t in HALF..n_t - HALF {
        for i in HALF..n_q - HALF {
            let (mut d, mut a) = (0i32, 0i32);
            for k in 0..=2 * HALF {
                d += at(t + k - HALF, i + k - HALF);
                a += at(t + HALF - k, i + k - HALF);
            }
            f[t * n_q + i] = (d - a).max(0);
        }
    }
    f
}

/// The layers' filtered values made one: their sum.
pub fn summed(f: [&[i32]; SIG_LAYERS]) -> Vec<i32> {
    (0..f[0].len())
        .map(|k| f[0][k] + f[1][k] + f[2][k])
        .collect()
}

/// What a pair of value `v` adds to a run under its row's weight `w`:
/// `round(v · w)`, ties to even, as u32 (saturating) — the kernel's
/// `ls_weighted`.
pub fn weighted(v: i32, w: f32) -> u32 {
    (v as f32 * w).round_ties_even() as u32
}

/// Where a section's best run lies: its sum, the question rows it spans and
/// the section tokens beside them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunAt {
    pub sum: u32,
    pub rows: Range<usize>,
    pub tokens: Range<usize>,
}

/// The largest run of `w` (`[t][i]`, `n_q` question tokens) and where it
/// lies, a run being consecutive pairs along one diagonal each at least
/// `theta`, each adding its value under its row's weight `weights[i]`
/// ([`weighted`]), the sum held at `u32::MAX`. Of equal sums the first found
/// — the lowest diagonal, then the earliest row — is kept. A sum of 0 and
/// empty ranges when no pair reaches `theta`.
pub fn best_run_at(w: &[i32], n_q: usize, theta: i32, weights: &[f32]) -> RunAt {
    let n_t = w.len() / n_q.max(1);
    let mut best = RunAt::default();
    // Diagonal `d = t − i + (n_q − 1)`.
    for d in 0..n_t + n_q.saturating_sub(1) {
        let mut sum = 0u32;
        let mut from = (0usize, 0usize);
        for i in 0..n_q {
            let Some(t) = (d + i).checked_sub(n_q - 1) else {
                continue;
            };
            if t >= n_t {
                break;
            }
            let v = w[t * n_q + i];
            if v >= theta {
                if sum == 0 {
                    from = (i, t);
                }
                sum = sum.saturating_add(weighted(v, weights[i]));
                if sum > best.sum {
                    best = RunAt {
                        sum,
                        rows: from.0..i + 1,
                        tokens: from.1..t + 1,
                    };
                }
            } else {
                sum = 0;
            }
        }
    }
    best
}

/// The largest run sum of `w`: [`best_run_at`]'s sum.
pub fn best_run(w: &[i32], n_q: usize, theta: i32, weights: &[f32]) -> u32 {
    best_run_at(w, n_q, theta, weights).sum
}

/// Each question row of `w` (`[t][i]`, `n_q` question tokens): whether any
/// of its pairs reaches `theta`.
pub fn row_hits(w: &[i32], n_q: usize, theta: i32) -> Vec<bool> {
    let mut hit = vec![false; n_q];
    for (j, &v) in w.iter().enumerate() {
        if v >= theta {
            hit[j % n_q] = true;
        }
    }
    hit
}

/// The layers' filtered values of a section summed, from its readings `x`
/// (`[layer]` of `[t][i]`) and the question rows' spreads `sd` (`[layer]` of
/// `[i]`).
pub fn section_locks(x: [&[f32]; SIG_LAYERS], n_q: usize, sd: [&[f32]; SIG_LAYERS]) -> Vec<i32> {
    let f: Vec<Vec<i32>> = (0..SIG_LAYERS)
        .map(|l| filter(&levels(x[l], n_q, sd[l]), n_q))
        .collect();
    summed([&f[0], &f[1], &f[2]])
}

/// A section's score from its readings `x` (`[layer]` of `[t][i]`), the
/// question rows' spreads `sd` (`[layer]` of `[i]`) and their weights.
pub fn section_score(
    x: [&[f32]; SIG_LAYERS],
    n_q: usize,
    sd: [&[f32]; SIG_LAYERS],
    theta: i32,
    weights: &[f32],
) -> u32 {
    best_run(&section_locks(x, n_q, sd), n_q, theta, weights)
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
        assert_eq!(RowStats::default().mean_sd(), (0.0, f32::EPSILON));
    }

    /// **A level is the reading in 1/1024ths of its row's spread**, rounded
    /// to even and clamped: rows of spread 2 and 0.5.
    #[test]
    fn a_level_is_the_reading_over_its_rows_spread() {
        let x = [3.0, 1.0, -0.0009765625, 1.0e9];
        assert_eq!(levels(&x, 2, &[2.0, 0.5]), vec![1536, 2048, 0, LEVEL_MAX]);
        // 2.5 / 1024 of a spread of 1 is level 2.5: ties go to even.
        assert_eq!(level(2.5 / 1024.0, level_factor(1.0)), 2);
        assert_eq!(level(-1.0e9, 1.0), -LEVEL_MAX);
    }

    /// **An ordered line survives the filter and a row's mean cancels**: a
    /// 9 × 9 map with one line of 4s, then each row lifted by its own
    /// constant.
    #[test]
    fn a_line_survives_and_a_rows_mean_cancels() {
        let n = 9;
        let mut y = vec![0i32; n * n];
        for k in 0..n {
            y[k * n + k] = 4;
        }
        let f = filter(&y, n);
        // Mid-line: 7 on the line, less the 1 the anti-diagonal shares.
        assert_eq!(f[4 * n + 4], 24);
        assert_eq!(f[4 * n + 5], 0);
        let lifted: Vec<i32> = y
            .iter()
            .enumerate()
            .map(|(j, &v)| v + 1000 * (j % n) as i32)
            .collect();
        assert_eq!(filter(&lifted, n), f);
    }

    /// **The layers are added.**
    #[test]
    fn the_layers_are_added() {
        let (a, b, c) = ([3, 0], [1, 5], [2, 4]);
        assert_eq!(summed([&a, &b, &c]), vec![6, 9]);
    }

    /// **The best run follows one diagonal while it holds θ.** A 5 × 3 map
    /// (`[t][i]`) with a run of three along `t = i + 1` (values 2, 3, 4) and a
    /// lone 6 off it: the run sums 9 and beats the lone 6 until θ cuts the run
    /// below it.
    #[test]
    fn the_best_run_follows_one_diagonal() {
        let n_q = 3;
        let mut w = vec![0i32; 5 * n_q];
        w[n_q] = 2; // (t 1, i 0)
        w[2 * n_q + 1] = 3; // (t 2, i 1)
        w[3 * n_q + 2] = 4; // (t 3, i 2)
        w[4 * n_q] = 6; // (t 4, i 0): alone
        let ones = [1.0f32; 3];
        assert_eq!(best_run(&w, n_q, 1, &ones), 9);
        // At θ 3 the run breaks at its first pair: 3 + 4 = 7 still beats 6.
        assert_eq!(best_run(&w, n_q, 3, &ones), 7);
        assert_eq!(best_run(&w, n_q, 5, &ones), 6);
        assert_eq!(best_run(&w, n_q, 10, &ones), 0);
    }

    /// **A row's weight moves what a run adds, never whether a pair joins
    /// one.** The same map: row 0 at ×0.5 and rows 1 and 2 at ×1.25 make the
    /// run 1 + 4 + 5 = 10 (3.75 rounds to 4) and the lone 6 a 3. At θ 3 the
    /// unweighted 2 breaks the run as before, leaving 4 + 5. A weight of 0
    /// leaves a run unbroken and adds nothing: 2 + 0 + 4.
    #[test]
    fn a_rows_weight_moves_what_a_run_adds() {
        let n_q = 3;
        let mut w = vec![0i32; 5 * n_q];
        w[n_q] = 2;
        w[2 * n_q + 1] = 3;
        w[3 * n_q + 2] = 4;
        w[4 * n_q] = 6;
        let weights = [0.5f32, 1.25, 1.25];
        assert_eq!(best_run(&w, n_q, 1, &weights), 1 + 4 + 5);
        assert_eq!(best_run(&w, n_q, 3, &weights), 4 + 5);
        assert_eq!(best_run(&w, n_q, 1, &[1.0, 0.0, 1.0]), 6);
        assert_eq!(weighted(3, 1.25), 4);
        assert_eq!(weighted(5, 0.5), 2);
        assert_eq!(weighted(i32::MAX, 4.0), u32::MAX);
    }

    /// **The best run is found where it lies**: the run of 2, 3, 4 along
    /// `t = i + 1` spans rows 0 to 2 and tokens 1 to 3; at θ 3 it is rows 1
    /// and 2, tokens 2 and 3; at θ 5 the lone 6 at (t 4, i 0); nothing at 10.
    #[test]
    fn the_best_run_is_found_where_it_lies() {
        let n_q = 3;
        let mut w = vec![0i32; 5 * n_q];
        w[n_q] = 2;
        w[2 * n_q + 1] = 3;
        w[3 * n_q + 2] = 4;
        w[4 * n_q] = 6;
        let ones = [1.0f32; 3];
        let at = |theta| best_run_at(&w, n_q, theta, &ones);
        assert_eq!(
            at(1),
            RunAt {
                sum: 9,
                rows: 0..3,
                tokens: 1..4
            }
        );
        assert_eq!(
            at(3),
            RunAt {
                sum: 7,
                rows: 1..3,
                tokens: 2..4
            }
        );
        assert_eq!(
            at(5),
            RunAt {
                sum: 6,
                rows: 0..1,
                tokens: 4..5
            }
        );
        assert_eq!(at(10), RunAt::default());
    }

    /// **A row is hit where any of its pairs reaches θ.**
    #[test]
    fn a_row_is_hit_where_a_pair_reaches_theta() {
        // `[t][i]` of 3 tokens over 2 rows.
        let w = [1, 0, 5, 2, 0, 3];
        assert_eq!(row_hits(&w, 2, 3), vec![true, true]);
        assert_eq!(row_hits(&w, 2, 4), vec![true, false]);
        assert_eq!(row_hits(&w, 2, 9), vec![false, false]);
    }

    /// **A section's score is the steps composed**: a 12 × 9 section whose
    /// readings carry the same ordered line, at 7 spreads of 1, scores the
    /// line's three locked pairs with every layer's lock added; with one layer
    /// flat the other two still lock, and with two flat a single layer's
    /// lock still clears θ.
    #[test]
    fn a_sections_score_adds_its_layers() {
        let (n_t, n_q) = (12, 9);
        let mut line = vec![0.0f32; n_t * n_q];
        for k in 0..n_q {
            line[(k + 2) * n_q + k] = 7.0;
        }
        let ones = vec![1.0f32; n_q];
        // A pair on the line levels to 7168; D − A = 6 · 7168 = 43008 a layer
        // at the three interior pairs (rows 3 to 5).
        assert_eq!(
            section_score(
                [&line, &line, &line],
                n_q,
                [&ones, &ones, &ones],
                THETA,
                &ones
            ),
            3 * 3 * 43_008
        );
        let flat = vec![0.0f32; n_t * n_q];
        assert_eq!(
            section_score(
                [&line, &flat, &line],
                n_q,
                [&ones, &ones, &ones],
                THETA,
                &ones
            ),
            3 * 2 * 43_008
        );
        assert_eq!(
            section_score(
                [&flat, &flat, &line],
                n_q,
                [&ones, &ones, &ones],
                THETA,
                &ones
            ),
            3 * 43_008
        );
        assert_eq!(
            section_score(
                [&flat, &flat, &flat],
                n_q,
                [&ones, &ones, &ones],
                THETA,
                &ones
            ),
            0
        );
    }
}
