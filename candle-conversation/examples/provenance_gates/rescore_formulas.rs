//! The phase-1 formulas `rescore` sweeps (`docs/provenance_selection_v2.md`
//! §5.8), each a computation over a question's dumped rows and candidate
//! runs:
//! - **row weights**: which question tokens count — the model's Q magnitude,
//!   the rows the best files' runs share, the token's rarity in the pool, the
//!   sample count;
//! - **run shape**: what a run adds — its sum, its best window of a length, a
//!   diminishing sum, its mean times a capped length, the rarity of the rows
//!   it covers;
//! - **join**: how a file takes its runs — its best, its best few on
//!   different rows, its best section and a share of its second;
//! - **exact**: the rarity of the file's longest exact token match, added in
//!   standard deviations across the candidates.

use std::cmp::Ordering;

use crate::rescore_data::{File, Question, Run};

/// The rows a run can cover: those the filter reaches.
const HALF: usize = 3;

/// Which question tokens count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Weights {
    Flat,
    /// `(Q magnitude)^γ`: the mean of the row's six scales, or one layer's
    /// two.
    Scale {
        gamma: f32,
        layer: Option<usize>,
    },
    /// `(1 + runs of the best k files covering the row)^(−β)`.
    Coverage {
        k: usize,
        beta: f32,
    },
    /// `(the token's rarity in the pool)^γ`.
    Rarity {
        gamma: f32,
    },
    /// `(1 + the row's sample count)^(−β)`.
    Count {
        beta: f32,
    },
}

/// What a run adds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    Sum,
    /// Its best window of this many pairs.
    Cap(usize),
    /// Its pairs, largest first, the k-th times `ρ^k`.
    Decay(f32),
    /// Its mean pair times its length, at most this many.
    MeanLen(usize),
    /// The rarity of the rows it covers, its values unread.
    Rarity,
}

/// How a file takes its runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Join {
    Best,
    /// Its best this many runs on rows none better holds, added.
    Runs(usize),
    /// Its best section's best run, and this share of its second section's.
    Second(f32),
}

/// One formula.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Formula {
    pub weights: Weights,
    pub shape: Shape,
    pub join: Join,
    /// The exact match's rarity added at this many of its standard
    /// deviations for one of the lock's.
    pub exact: f32,
}

impl Formula {
    pub const RAW: Formula = Formula {
        weights: Weights::Flat,
        shape: Shape::Sum,
        join: Join::Best,
        exact: 0.0,
    };
}

/// Each row's rarity in the pool, `ln(pool / (df + 1))`, at least 0.01.
pub fn rarities(q: &Question) -> Vec<f32> {
    q.rows
        .iter()
        .map(|r| (q.pool as f32 / (r.df as f32 + 1.0)).ln().max(0.01))
        .collect()
}

/// `raw` over its mean on the rows the filter reaches; 1 on every other row.
pub fn normalised(raw: &[f32]) -> Vec<f32> {
    let n = raw.len();
    let mut out = vec![1.0f32; n];
    if n <= 2 * HALF {
        return out;
    }
    let inner = HALF..n - HALF;
    let mean = raw[inner.clone()].iter().sum::<f32>() / inner.len() as f32;
    if mean > 0.0 {
        for i in inner {
            out[i] = raw[i] / mean;
        }
    }
    out
}

/// The best run of a file's best section.
fn best_run(f: &File) -> Option<&Run> {
    f.sections
        .iter()
        .max_by_key(|s| s.score)
        .and_then(|s| s.runs.first())
}

/// Each row's weight under `w`.
pub fn row_weights(q: &Question, w: Weights) -> Vec<f32> {
    let raw: Vec<f32> = match w {
        Weights::Flat => return vec![1.0; q.rows.len()],
        Weights::Scale { gamma, layer } => q
            .rows
            .iter()
            .map(|r| {
                let s = match layer {
                    Some(l) => (r.scales[2 * l] + r.scales[2 * l + 1]) / 2.0,
                    None => r.scales.iter().sum::<f32>() / 6.0,
                };
                s.max(1e-6).powf(gamma)
            })
            .collect(),
        Weights::Coverage { k, beta } => {
            let mut by_score: Vec<&File> = q.files.iter().collect();
            by_score.sort_by_key(|f| f.rank);
            let mut covered = vec![0u32; q.rows.len()];
            for f in by_score.into_iter().take(k) {
                if let Some(run) = best_run(f) {
                    for c in &mut covered[run.rows.0..run.rows.1] {
                        *c += 1;
                    }
                }
            }
            covered
                .iter()
                .map(|&c| (1.0 + c as f32).powf(-beta))
                .collect()
        }
        Weights::Rarity { gamma } => rarities(q).iter().map(|r| r.powf(gamma)).collect(),
        Weights::Count { beta } => q
            .rows
            .iter()
            .map(|r| (1.0 + r.count as f32).powf(-beta))
            .collect(),
    };
    normalised(&raw)
}

/// What `run` adds under row weights `w` and `shape`.
pub fn run_score(run: &Run, w: &[f32], rarity: &[f32], shape: Shape) -> f64 {
    let wv: Vec<f64> = run
        .values
        .iter()
        .enumerate()
        .map(|(k, &v)| v as f64 * w[run.rows.0 + k] as f64)
        .collect();
    match shape {
        Shape::Sum => wv.iter().sum(),
        Shape::Cap(l) => {
            let l = l.min(wv.len()).max(1);
            wv.windows(l)
                .map(|x| x.iter().sum::<f64>())
                .fold(0.0, f64::max)
        }
        Shape::Decay(rho) => {
            let mut s = wv.clone();
            s.sort_by(|a, b| b.partial_cmp(a).unwrap_or(Ordering::Equal));
            s.iter()
                .enumerate()
                .map(|(k, v)| v * (rho as f64).powi(k as i32))
                .sum()
        }
        Shape::MeanLen(l) => {
            let mean = wv.iter().sum::<f64>() / wv.len().max(1) as f64;
            mean * wv.len().min(l) as f64
        }
        Shape::Rarity => rarity[run.rows.0..run.rows.1]
            .iter()
            .map(|&r| r as f64)
            .sum(),
    }
}

/// A file's lock under `w`, `shape` and `join`.
pub fn file_score(f: &File, w: &[f32], rarity: &[f32], shape: Shape, join: Join) -> f64 {
    match join {
        Join::Best => f
            .sections
            .iter()
            .flat_map(|s| &s.runs)
            .map(|r| run_score(r, w, rarity, shape))
            .fold(0.0, f64::max),
        Join::Runs(m) => {
            let mut all: Vec<(f64, (usize, usize))> = f
                .sections
                .iter()
                .flat_map(|s| &s.runs)
                .map(|r| (run_score(r, w, rarity, shape), r.rows))
                .collect();
            all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
            let mut kept: Vec<(usize, usize)> = Vec::new();
            let mut sum = 0.0;
            for (s, rows) in all {
                if kept.len() == m {
                    break;
                }
                if kept.iter().all(|k| rows.1 <= k.0 || k.1 <= rows.0) {
                    kept.push(rows);
                    sum += s;
                }
            }
            sum
        }
        Join::Second(lambda) => {
            let mut per: Vec<f64> = f
                .sections
                .iter()
                .map(|s| {
                    s.runs
                        .iter()
                        .map(|r| run_score(r, w, rarity, shape))
                        .fold(0.0, f64::max)
                })
                .collect();
            per.sort_by(|a, b| b.partial_cmp(a).unwrap_or(Ordering::Equal));
            per.first().copied().unwrap_or(0.0) + lambda as f64 * per.get(1).copied().unwrap_or(0.0)
        }
    }
}

/// A file's exact match: the rarity of the rows of its sections' longest.
pub fn exact_score(f: &File, rarity: &[f32]) -> f64 {
    f.sections
        .iter()
        .map(|s| {
            rarity[s.exact.0..s.exact.1]
                .iter()
                .map(|&r| r as f64)
                .sum::<f64>()
        })
        .fold(0.0, f64::max)
}

/// `x` in standard deviations from its mean.
fn standardised(x: &[f64]) -> Vec<f64> {
    let n = x.len().max(1) as f64;
    let mean = x.iter().sum::<f64>() / n;
    let sd = (x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n)
        .sqrt()
        .max(1e-12);
    x.iter().map(|v| (v - mean) / sd).collect()
}

/// Each candidate file's score under `fm`, and each one's exact score.
pub fn scores(q: &Question, fm: Formula) -> (Vec<f64>, Vec<f64>) {
    let w = row_weights(q, fm.weights);
    let rarity = rarities(q);
    let lock: Vec<f64> = q
        .files
        .iter()
        .map(|f| file_score(f, &w, &rarity, fm.shape, fm.join))
        .collect();
    let exact: Vec<f64> = q.files.iter().map(|f| exact_score(f, &rarity)).collect();
    if fm.exact == 0.0 {
        return (lock, exact);
    }
    let (zl, ze) = (standardised(&lock), standardised(&exact));
    let joined = zl
        .iter()
        .zip(&ze)
        .map(|(l, e)| l + fm.exact as f64 * e)
        .collect();
    (joined, exact)
}

/// The best answer's rank among `score`, from 1: one more than the files
/// scoring strictly above it. `None` when no candidate answers.
pub fn answer_rank(q: &Question, score: &[f64]) -> Option<usize> {
    let best = q
        .files
        .iter()
        .zip(score)
        .filter(|(f, _)| f.answer)
        .map(|(_, &s)| s)
        .fold(f64::NEG_INFINITY, f64::max);
    if best == f64::NEG_INFINITY {
        return None;
    }
    Some(score.iter().filter(|&&s| s > best).count() + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rescore_data::{Row, Section};

    fn row(df: u32) -> Row {
        Row {
            scales: [1.0; 6],
            count: 0,
            df,
        }
    }

    fn file(answer: bool, rank: usize, runs: Vec<Run>) -> File {
        File {
            answer,
            score: 0,
            rank,
            sections: vec![Section {
                score: 1,
                runs,
                exact: (0, 0),
            }],
        }
    }

    /// **Weights average 1 on the rows the filter reaches**: 8 rows, the
    /// reached rows 3 and 4 raw 1 and 3, so 0.5 and 1.5; the rest 1.
    #[test]
    fn weights_average_one_where_the_filter_reaches() {
        assert_eq!(
            normalised(&[9.0, 9.0, 9.0, 1.0, 3.0, 9.0, 9.0, 9.0]),
            vec![1.0, 1.0, 1.0, 0.5, 1.5, 1.0, 1.0, 1.0]
        );
    }

    /// **A run's shapes**: values 1, 4, 2 on rows 3 to 5 at weight 1 sum to
    /// 7; the best window of two is 6; decayed by ½ it is 4 + 1 + 0.25;
    /// its mean times a length of at most two is 14/3.
    #[test]
    fn a_runs_shapes() {
        let run = Run {
            rows: (3, 6),
            values: vec![1, 4, 2],
        };
        let w = vec![1.0f32; 9];
        let r = vec![0.5f32; 9];
        assert_eq!(run_score(&run, &w, &r, Shape::Sum), 7.0);
        assert_eq!(run_score(&run, &w, &r, Shape::Cap(2)), 6.0);
        assert_eq!(run_score(&run, &w, &r, Shape::Decay(0.5)), 5.25);
        assert_eq!(run_score(&run, &w, &r, Shape::MeanLen(2)), 14.0 / 3.0);
        assert_eq!(run_score(&run, &w, &r, Shape::Rarity), 1.5);
    }

    /// **A file's best runs on their own rows are added**: runs of 5 (rows
    /// 3 to 5), 4 (rows 4 to 6, overlapping) and 3 (rows 6 to 7).
    #[test]
    fn a_files_runs_on_their_own_rows_add() {
        let f = file(
            false,
            1,
            vec![
                Run {
                    rows: (3, 5),
                    values: vec![5],
                },
                Run {
                    rows: (4, 6),
                    values: vec![4],
                },
                Run {
                    rows: (6, 7),
                    values: vec![3],
                },
            ],
        );
        let w = vec![1.0f32; 10];
        assert_eq!(file_score(&f, &w, &w, Shape::Sum, Join::Best), 5.0);
        assert_eq!(file_score(&f, &w, &w, Shape::Sum, Join::Runs(2)), 8.0);
    }

    /// **Rows the best files' runs share weigh less**: two top files both
    /// cover rows 3 and 4 with pairs of 3, the answer row 5 alone with a 4;
    /// at β 1 rows 3 and 4 weigh 0.6 and row 5 1.8, so the answer's 7.2
    /// outscores their 3.6, where unweighted their 6 beat its 4.
    #[test]
    fn rows_the_best_files_share_weigh_less() {
        let run = |a: usize, b: usize, v: i32| Run {
            rows: (a, b),
            values: vec![v; b - a],
        };
        let q = Question {
            id: "q".into(),
            rows: (0..9).map(|_| row(0)).collect(),
            files: vec![
                file(false, 1, vec![run(3, 5, 3)]),
                file(false, 2, vec![run(3, 5, 3)]),
                file(true, 3, vec![run(5, 6, 4)]),
            ],
            pool: 100,
        };
        let fm = Formula {
            weights: Weights::Coverage { k: 2, beta: 1.0 },
            ..Formula::RAW
        };
        let (s, _) = scores(&q, fm);
        assert_eq!(answer_rank(&q, &s), Some(1));
        assert_eq!(answer_rank(&q, &scores(&q, Formula::RAW).0), Some(3));
    }
}
