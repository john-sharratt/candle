//! How alike a question is to the windows of stored conversations: the mean of
//! each one's signature rows, less what every window shares, compared by angle.
//!
//! A window is 64 tokens of one reasoning. Its rows' mean says what that
//! reasoning was about; what all windows have in common — the way a reasoning
//! reads whatever it is about — is taken away first, or everything resembles
//! everything.

use rayon::prelude::*;

use crate::provenance::ProbeRows;

/// The mean of `rows`, each value at its scale, every layer end to end. Empty for
/// no rows.
pub fn mean_row(rows: &[ProbeRows]) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::new();
    for r in rows {
        let mut at = 0;
        for (values, scales) in r.values.iter().zip(&r.scales) {
            let per = values.len() / scales.len().max(1);
            if out.len() < at + values.len() {
                out.resize(at + values.len(), 0.0);
            }
            for (i, &v) in values.iter().enumerate() {
                out[at + i] += f32::from(v) * scales[i / per.max(1)];
            }
            at += values.len();
        }
    }
    let n = rows.len().max(1) as f32;
    for x in &mut out {
        *x /= n;
    }
    out
}

/// Stored windows, ready to be compared with.
#[derive(Debug, Clone, Default)]
pub struct Windows {
    shared: Vec<f32>,
    unit: Vec<Vec<f32>>,
}

impl Windows {
    /// `means` ([`mean_row`]), one a window, all of one width.
    pub fn new<M: AsRef<[f32]> + Sync>(means: &[M]) -> Self {
        let width = means.first().map_or(0, |m| m.as_ref().len());
        let mut shared = vec![0f32; width];
        for m in means {
            for (s, x) in shared.iter_mut().zip(m.as_ref()) {
                *s += x / means.len() as f32;
            }
        }
        let unit = means
            .par_iter()
            .map(|m| unit(m.as_ref(), &shared))
            .collect();
        Self { shared, unit }
    }

    pub fn len(&self) -> usize {
        self.unit.len()
    }

    pub fn is_empty(&self) -> bool {
        self.unit.is_empty()
    }

    /// How alike a window of mean row `mean` is to each stored one ([`scaled`]).
    pub fn to(&self, mean: &[f32]) -> Vec<f32> {
        self.compared(&unit(mean, &self.shared), None)
    }

    /// How alike stored window `i` is to each other one; nothing to itself.
    pub fn between(&self, i: usize) -> Vec<f32> {
        self.compared(&self.unit[i], Some(i))
    }

    fn compared(&self, probe: &[f32], own: Option<usize>) -> Vec<f32> {
        let raw: Vec<f32> = self
            .unit
            .par_iter()
            .map(|u| u.iter().zip(probe).map(|(a, b)| a * b).sum())
            .collect();
        scaled(&raw, own)
    }
}

/// `mean` less `shared`, at length one; zero for a window that is nothing else.
fn unit(mean: &[f32], shared: &[f32]) -> Vec<f32> {
    let v: Vec<f32> = mean.iter().zip(shared).map(|(x, s)| x - s).collect();
    let length = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    match length > 1e-6 {
        true => v.into_iter().map(|x| x / length).collect(),
        false => vec![0.0; v.len()],
    }
}

/// `raw` from 0 to 1: 1 for the closest, 0 for the median and all below it, the
/// window's `own` place 0 and in no count. A likeness means something beside the
/// others a question has, not by itself.
fn scaled(raw: &[f32], own: Option<usize>) -> Vec<f32> {
    let mut sorted: Vec<f32> = raw
        .iter()
        .enumerate()
        .filter(|&(i, _)| Some(i) != own)
        .map(|(_, &x)| x)
        .collect();
    sorted.sort_by(f32::total_cmp);
    let (Some(&middle), Some(&top)) = (sorted.get(sorted.len() / 2), sorted.last()) else {
        return vec![0.0; raw.len()];
    };
    let span = (top - middle).max(1e-6);
    raw.iter()
        .enumerate()
        .map(|(i, &x)| match Some(i) == own {
            true => 0.0,
            false => ((x - middle) / span).clamp(0.0, 1.0),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(v: [i8; 4], s: [f32; 2]) -> ProbeRows {
        ProbeRows {
            values: [v.to_vec(), vec![v[0]], vec![]],
            scales: [s.to_vec(), vec![2.0], vec![]],
        }
    }

    /// **A window's mean is its rows' at their scales**, layer after layer.
    #[test]
    fn a_windows_mean_is_its_rows_at_their_scales() {
        let rows = [row([1, 2, 3, 4], [1.0, 0.5]), row([3, 2, 1, 0], [1.0, 0.5])];
        assert_eq!(mean_row(&rows), [2.0, 2.0, 1.0, 1.0, 4.0]);
        assert!(mean_row(&[]).is_empty());
    }

    /// **What every window shares counts for nothing.** Five windows of one large
    /// common part and an own direction each, two of them the same: a probe of
    /// that direction is alike to those two alone.
    #[test]
    fn what_every_window_shares_counts_for_nothing() {
        let of = |a: f32, b: f32| vec![100.0, a, b];
        let w = Windows::new(&[
            of(3.0, 0.0),
            of(3.0, 0.0),
            of(-2.0, 1.0),
            of(-2.0, -1.0),
            of(-2.0, 0.0),
        ]);
        assert_eq!(w.len(), 5);
        assert_eq!(w.to(&of(3.0, 0.0)), [1.0, 1.0, 0.0, 0.0, 0.0]);
        assert_eq!(w.between(0), [0.0, 1.0, 0.0, 0.0, 0.0]);
        assert!(Windows::new::<Vec<f32>>(&[]).to(&[]).is_empty());
    }

    /// **The median and below are not alike at all**, whatever they measure.
    #[test]
    fn the_median_and_below_are_not_alike() {
        assert_eq!(scaled(&[0.9, 0.5, 0.7, 0.1], None), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(scaled(&[0.9, 0.5, 0.7], Some(0)), [0.0, 0.0, 0.0]);
        assert_eq!(scaled(&[], None), Vec::<f32>::new());
    }
}
