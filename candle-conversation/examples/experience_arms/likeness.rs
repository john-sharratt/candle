//! How alike two recorded windows are, by the signature rows phase 1 reads: each
//! token of one against its best match in the other, less what any two windows
//! share.

use candle_conversation::provenance::three_phase::run::Captured;
use rayon::prelude::*;

/// Every window against every other, rows the probe's, from 0 to 1: 1 for its
/// closest, 0 for its median and below.
pub struct Matrix {
    n: usize,
    values: Vec<f32>,
}

impl Matrix {
    pub fn at(&self, probe: usize, other: usize) -> f32 {
        self.values[probe * self.n + other]
    }
}

/// A window's rows as unit vectors, the mean of all windows' taken away.
fn vectors(windows: &[Captured]) -> (Vec<Vec<f32>>, usize) {
    let raw: Vec<Vec<Vec<f32>>> = windows
        .iter()
        .map(|w| {
            w.rows
                .iter()
                .map(|r| {
                    r.values
                        .iter()
                        .zip(&r.scales)
                        .flat_map(|(v, s)| {
                            let per = v.len() / s.len().max(1);
                            v.iter()
                                .enumerate()
                                .map(move |(i, &x)| f32::from(x) * s[i / per.max(1)])
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let dim = raw.iter().flatten().map(Vec::len).next().unwrap_or(0);
    let rows = raw.iter().map(Vec::len).sum::<usize>().max(1) as f32;
    let mut mean = vec![0f32; dim];
    for row in raw.iter().flatten() {
        for (m, x) in mean.iter_mut().zip(row) {
            *m += x / rows;
        }
    }
    let unit = raw
        .into_iter()
        .map(|w| {
            w.into_iter()
                .flat_map(|row| {
                    let v: Vec<f32> = row.iter().zip(&mean).map(|(x, m)| x - m).collect();
                    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                    v.into_iter().map(move |x| x / norm)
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

/// How two windows are read against each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Reading {
    /// Each token of one against its best match in the other.
    Tokens,
    /// One's mean row against the other's.
    Pooled,
}

/// Each window's mean row, a unit vector.
fn pooled(unit: &[Vec<f32>], dim: usize) -> Vec<Vec<f32>> {
    unit.iter()
        .map(|w| {
            let mut v = vec![0f32; dim];
            for row in w.chunks_exact(dim) {
                for (a, x) in v.iter_mut().zip(row) {
                    *a += x;
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            v.iter().map(|x| x / norm).collect()
        })
        .collect()
}

pub fn matrix(windows: &[Captured], reading: Reading) -> Matrix {
    let (mut unit, dim) = vectors(windows);
    if reading == Reading::Pooled {
        unit = pooled(&unit, dim);
    }
    let n = unit.len();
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
            let top = sorted.last().copied().unwrap_or(1.0);
            let span = (top - mid).max(1e-6);
            row.into_iter()
                .map(|x| ((x - mid) / span).clamp(0.0, 1.0))
                .collect::<Vec<_>>()
        })
        .collect();
    Matrix { n, values }
}
