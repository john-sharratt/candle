//! How common each question row's lock is, and the weight that follows
//! (`docs/provenance_selection_v2.md` §5.7).
//!
//! A row is common where it reaches θ in many sections that cannot all be
//! what the question asks about — framing a question shares with every other
//! of its kind, the crate it names or the request for the callers. The count
//! launch (`run_prov_lock_count`) counts the sections of a fixed sample of the
//! pool each row reaches θ in, and each row is weighted `(count + 1)^(−β)`,
//! renormalised so a question's rows the filter reaches average 1: a run over
//! every row adds what it did unweighted, a run over common rows less, one
//! over rare rows more. β = 0 is the lock unweighted.

use super::locks_ref::HALF;

/// The sections of the pool a row's hits are counted in.
pub const LOCK_SAMPLE: usize = 512;

/// How strongly a common row is weighted down: `(count + 1)^(−β)`.
pub const LOCK_BETA: f64 = 0.0;

/// The sample of a pool of `n` sections: `k` of them spread evenly, `⌊j · n /
/// k⌋` for each `j < k`, or every section when there are no more than `k`.
pub fn sample_sections(n: usize, k: usize) -> Vec<i32> {
    if n <= k {
        return (0..n as i32).collect();
    }
    (0..k).map(|j| (j * n / k) as i32).collect()
}

/// Each of `n_rows` rows' sample sections hit, from the count launch's flags
/// (`[row][sample]`, `n_sample` a row). An empty sample — an empty pool —
/// counts 0 for every row.
pub fn hit_counts(hits: &[u8], n_rows: usize, n_sample: usize) -> Vec<u32> {
    (0..n_rows)
        .map(|r| {
            hits[r * n_sample..(r + 1) * n_sample]
                .iter()
                .map(|&h| h as u32)
                .sum()
        })
        .collect()
}

/// Each row's weight from its count: within each question (`q_rows` rows
/// each, back to back), the rows the filter reaches — `HALF` from either end
/// — weighted `(count + 1)^(−beta)` over their mean; every other row 1.
pub fn row_weights(counts: &[u32], q_rows: &[usize], beta: f64) -> Vec<f32> {
    let mut out = vec![1.0f32; counts.len()];
    let mut row0 = 0;
    for &n in q_rows {
        if n > 2 * HALF {
            let inner = row0 + HALF..row0 + n - HALF;
            let raw: Vec<f64> = counts[inner.clone()]
                .iter()
                .map(|&c| (c as f64 + 1.0).powf(-beta))
                .collect();
            let mean = raw.iter().sum::<f64>() / raw.len() as f64;
            for (o, r) in out[inner].iter_mut().zip(&raw) {
                *o = (r / mean) as f32;
            }
        }
        row0 += n;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The sample is spread evenly**, and a small pool is sampled whole.
    #[test]
    fn the_sample_is_spread_evenly() {
        assert_eq!(sample_sections(10, 4), vec![0, 2, 5, 7]);
        assert_eq!(sample_sections(3, 8), vec![0, 1, 2]);
        assert_eq!(sample_sections(0, 8), Vec::<i32>::new());
    }

    /// **A row's count is its sample sections hit.**
    #[test]
    fn a_rows_count_is_its_sections_hit() {
        assert_eq!(hit_counts(&[1, 0, 1, 0, 0, 0], 2, 3), vec![2, 0]);
    }

    /// **An empty sample counts 0 for every row, and every row weighs 1.** A
    /// sampled pool reads as before: two rows over three sections count 2 and
    /// 0. Over an empty pool the sample is empty and the launch's flags are
    /// none: a question of 8 rows counts 0 on each, and at β 1 each of the
    /// rows the filter reaches weighs `(0 + 1)^(−1)` over a mean of 1, so all
    /// 8 weigh 1.
    #[test]
    fn an_empty_sample_counts_zero_for_every_row() {
        assert_eq!(hit_counts(&[1, 0, 1, 0, 0, 0], 2, 3), vec![2, 0]);
        let sample = sample_sections(0, LOCK_SAMPLE);
        assert_eq!(sample.len(), 0);
        let counts = hit_counts(&[], 8, sample.len());
        assert_eq!(counts, vec![0u32; 8]);
        assert_eq!(row_weights(&counts, &[8], 1.0), vec![1.0f32; 8]);
    }

    /// **The rare rows rise and the common fall, averaging 1.** A question of
    /// 8 rows reaches rows 3 and 4, counted 0 and 3: at β 1 they weigh 1 and
    /// 1/4 raw, mean 5/8, so 1.6 and 0.4; at β 0 every row is 1. A question of
    /// 2 rows the filter does not reach keeps 1.
    #[test]
    fn rare_rows_rise_and_common_rows_fall() {
        let counts = [9, 9, 9, 0, 3, 9, 9, 9, 5, 5];
        let w = row_weights(&counts, &[8, 2], 1.0);
        assert_eq!(
            w,
            vec![
                1.0,
                1.0,
                1.0,
                (1.0f64 / 0.625) as f32,
                (0.25f64 / 0.625) as f32,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0
            ]
        );
        assert_eq!(row_weights(&counts, &[8, 2], 0.0), vec![1.0f32; 10]);
    }
}
