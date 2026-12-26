//! How alike two recorded windows are: production's own reading, or each token of
//! one against its best match in the other, which reads more and costs more.

use candle_conversation::provenance::three_phase::likeness::{mean_row, Windows};
use candle_conversation::provenance::three_phase::run::Captured;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Reading {
    /// Each token of one against its best match in the other.
    Tokens,
    /// One's mean row against the other's.
    Pooled,
}

/// Every window against every other, rows the probe's, from 0 to 1.
pub struct Matrix {
    n: usize,
    values: Vec<f32>,
}

impl Matrix {
    /// How alike `probe` is to each of `others`.
    pub fn among(&self, probe: usize, others: &[usize]) -> Vec<f32> {
        others
            .iter()
            .map(|&o| self.values[probe * self.n + o])
            .collect()
    }
}

/// A window's rows as unit vectors, the mean of all windows' taken away.
fn unit_rows(windows: &[Captured]) -> (Vec<Vec<f32>>, usize) {
    let raw: Vec<Vec<Vec<f32>>> = windows
        .iter()
        .map(|w| {
            w.rows
                .iter()
                .map(|r| mean_row(std::slice::from_ref(r)))
                .collect()
        })
        .collect();
    let dim = raw.iter().flatten().map(Vec::len).next().unwrap_or(0);
    let rows = raw.iter().map(Vec::len).sum::<usize>().max(1) as f32;
    let mut shared = vec![0f32; dim];
    for row in raw.iter().flatten() {
        for (m, x) in shared.iter_mut().zip(row) {
            *m += x / rows;
        }
    }
    let unit = raw
        .into_iter()
        .map(|w| {
            w.into_iter()
                .flat_map(|row| {
                    let v: Vec<f32> = row.iter().zip(&shared).map(|(x, m)| x - m).collect();
                    let length = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                    v.into_iter().map(move |x| x / length)
                })
                .collect()
        })
        .collect();
    (unit, dim)
}

fn alike(a: &[f32], b: &[f32], dim: usize) -> f32 {
    let rows = a.len() / dim;
    a.chunks_exact(dim)
        .map(|x| {
            b.chunks_exact(dim)
                .map(|y| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>())
                .fold(f32::MIN, f32::max)
        })
        .sum::<f32>()
        / rows.max(1) as f32
}

pub fn matrix(windows: &[Captured], reading: Reading) -> Matrix {
    let n = windows.len();
    if reading == Reading::Pooled {
        let means: Vec<Vec<f32>> = windows.iter().map(|w| mean_row(&w.rows)).collect();
        let stored = Windows::new(&means);
        let values = (0..n).flat_map(|i| stored.between(i)).collect();
        return Matrix { n, values };
    }
    let (unit, dim) = unit_rows(windows);
    let values = (0..n)
        .into_par_iter()
        .flat_map_iter(|i| {
            let row: Vec<f32> = (0..n)
                .map(|j| match i == j {
                    true => 0.0,
                    false => alike(&unit[i], &unit[j], dim),
                })
                .collect();
            let mut sorted: Vec<f32> = row
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(_, &x)| x)
                .collect();
            sorted.sort_by(f32::total_cmp);
            let mid = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
            let span = (sorted.last().copied().unwrap_or(1.0) - mid).max(1e-6);
            row.into_iter()
                .map(|x| ((x - mid) / span).clamp(0.0, 1.0))
                .collect::<Vec<_>>()
        })
        .collect();
    Matrix { n, values }
}
