//! A section's runs whole (`docs/provenance_selection_v2.md` §5.8): every
//! maximal run of its summed locks, each with the value of every pair on it,
//! so a run can be scored again offline under another formula — row weights,
//! a capped length, its rarity — without the readings.

use std::cmp::Reverse;
use std::ops::Range;

/// One maximal run: the question rows and section tokens it spans, and each
/// pair's summed lock along it, row by row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Run {
    pub rows: Range<usize>,
    pub tokens: Range<usize>,
    pub values: Vec<i32>,
}

impl Run {
    /// The run's unweighted sum.
    pub fn sum(&self) -> u64 {
        self.values.iter().map(|&v| v as u64).sum()
    }
}

/// Every maximal run of `w` (`[t][i]`, `n_q` question tokens): consecutive
/// pairs along one diagonal each at least `theta`, by diagonal and then row.
pub fn runs(w: &[i32], n_q: usize, theta: i32) -> Vec<Run> {
    let n_t = w.len() / n_q.max(1);
    let mut out = Vec::new();
    // Diagonal `d = t − i + (n_q − 1)`.
    for d in 0..n_t + n_q.saturating_sub(1) {
        let mut open: Option<Run> = None;
        for i in 0..n_q {
            let Some(t) = (d + i).checked_sub(n_q - 1) else {
                continue;
            };
            if t >= n_t {
                break;
            }
            let v = w[t * n_q + i];
            if v >= theta {
                let run = open.get_or_insert_with(|| Run {
                    rows: i..i,
                    tokens: t..t,
                    values: Vec::new(),
                });
                run.rows.end = i + 1;
                run.tokens.end = t + 1;
                run.values.push(v);
            } else if let Some(run) = open.take() {
                out.push(run);
            }
        }
        out.extend(open);
    }
    out
}

/// The best `k` of `runs` by sum whose question rows overlap none better,
/// best first; of equal sums the earlier kept.
pub fn top_distinct(mut runs: Vec<Run>, k: usize) -> Vec<Run> {
    runs.sort_by_key(|r| Reverse(r.sum()));
    let mut out: Vec<Run> = Vec::with_capacity(k);
    for run in runs {
        if out.len() == k {
            break;
        }
        if out
            .iter()
            .all(|o| run.rows.end <= o.rows.start || o.rows.end <= run.rows.start)
        {
            out.push(run);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 5 × 3 map (`[t][i]`): a run of 2, 3, 4 along `t = i + 1`, a lone 6
    /// at (t 4, i 0), and a lone 5 at (t 0, i 2).
    fn map() -> Vec<i32> {
        let n_q = 3;
        let mut w = vec![0i32; 5 * n_q];
        w[n_q] = 2;
        w[2 * n_q + 1] = 3;
        w[3 * n_q + 2] = 4;
        w[4 * n_q] = 6;
        w[2] = 5;
        w
    }

    /// **Every maximal run is found whole**, by diagonal: the lone 5 on the
    /// lowest diagonal, the run of three, the lone 6; at θ 3 the run loses
    /// its first pair.
    #[test]
    fn every_maximal_run_is_found_whole() {
        let run = |rows: Range<usize>, tokens: Range<usize>, values: Vec<i32>| Run {
            rows,
            tokens,
            values,
        };
        assert_eq!(
            runs(&map(), 3, 1),
            vec![
                run(2..3, 0..1, vec![5]),
                run(0..3, 1..4, vec![2, 3, 4]),
                run(0..1, 4..5, vec![6]),
            ]
        );
        assert_eq!(
            runs(&map(), 3, 3),
            vec![
                run(2..3, 0..1, vec![5]),
                run(1..3, 2..4, vec![3, 4]),
                run(0..1, 4..5, vec![6]),
            ]
        );
    }

    /// **The best runs keep to rows no better one holds**: the run of three
    /// (9) covers every row, so nothing else joins it; at θ 3 the run of two
    /// (7, rows 1 and 2) leaves row 0 to the lone 6.
    #[test]
    fn the_best_runs_keep_to_their_own_rows() {
        let sums = |rs: Vec<Run>| rs.iter().map(Run::sum).collect::<Vec<_>>();
        assert_eq!(sums(top_distinct(runs(&map(), 3, 1), 3)), vec![9]);
        assert_eq!(sums(top_distinct(runs(&map(), 3, 3), 3)), vec![7, 6]);
        assert_eq!(sums(top_distinct(runs(&map(), 3, 3), 1)), vec![7]);
    }
}
