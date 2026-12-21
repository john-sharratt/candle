//! The learned matmul: a section's first-KV-layer K predicted, in the dims
//! that never rotate, from what a reader holds without a forward — each
//! row's stored K, the stored K at the end of the placed section before it,
//! and the section's own stored mean — by one ridge-fitted linear map per KV
//! head and depth band, fitted on draws apart from those it is scored on.
//!
//! A row's features are `[stored row (d), previous section's tail mean (d),
//! own mean (d), 1]`; the target is the fresh row less the stored one in the
//! flat dims. Two forms read different columns of the same sums: the row
//! alone, and the row with its context.

use super::depth::{map_band, MAP_BANDS};
use super::draw_rows::{DrawRows, SectionRows};
use crate::reading_adapter::normal_eq::Gram;

/// Which columns a map reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// The row's stored K and a bias.
    Row,
    /// The row, the previous section's tail mean, the section's own mean, and
    /// a bias.
    RowContext,
}

impl Form {
    pub fn name(self) -> &'static str {
        match self {
            Form::Row => "row",
            Form::RowContext => "row_context",
        }
    }

    /// The feature columns read, of a head of `d`.
    pub fn cols(self, d: usize) -> Vec<usize> {
        match self {
            Form::Row => (0..d).chain([3 * d]).collect(),
            Form::RowContext => (0..=3 * d).collect(),
        }
    }
}

/// A row's full feature row, of a head of `d`.
fn features(stored: &[f32], prev_tail: &[f32], own: &[f32], out: &mut Vec<f32>) {
    out.extend_from_slice(stored);
    out.extend_from_slice(prev_tail);
    out.extend_from_slice(own);
    out.push(1.0);
}

/// The sums a learned map is solved from: one [`Gram`] per KV head and band.
#[derive(Debug, Clone, PartialEq)]
pub struct LearnedFit {
    n_kv_head: usize,
    d: usize,
    flat: Vec<usize>,
    grams: Vec<Gram>,
}

/// A solved map: per KV head and band, `cols × flat` weights.
#[derive(Debug, Clone, PartialEq)]
pub struct LearnedMap {
    pub form: Form,
    pub lambda: f64,
    d: usize,
    flat: Vec<usize>,
    cols: Vec<usize>,
    w: Vec<Vec<f64>>,
}

impl LearnedFit {
    pub fn new(n_kv_head: usize, d: usize, flat: &[bool]) -> Self {
        let flat: Vec<usize> = (0..d).filter(|&i| flat[i]).collect();
        let grams = (0..n_kv_head * MAP_BANDS)
            .map(|_| Gram::new(3 * d + 1, flat.len()))
            .collect();
        Self {
            n_kv_head,
            d,
            flat,
            grams,
        }
    }

    /// Rows summed.
    pub fn rows(&self) -> u64 {
        self.grams.iter().map(|g| g.rows).sum::<u64>() / self.n_kv_head.max(1) as u64
    }

    /// Sum one section's rows.
    pub fn add_section(&mut self, s: &SectionRows) -> anyhow::Result<()> {
        let (d, nf) = (self.d, self.flat.len());
        for h in 0..self.n_kv_head {
            let mut z: Vec<Vec<f32>> = vec![Vec::new(); MAP_BANDS];
            let mut y: Vec<Vec<f32>> = vec![Vec::new(); MAP_BANDS];
            for r in 0..s.rows {
                let b = map_band(r);
                let stored = &s.stored[h][r * d..(r + 1) * d];
                let fresh = &s.fresh[h][r * d..(r + 1) * d];
                features(stored, &s.prev_tail[h], &s.own[h], &mut z[b]);
                y[b].extend(self.flat.iter().map(|&i| fresh[i] - stored[i]));
            }
            for b in 0..MAP_BANDS {
                debug_assert_eq!(y[b].len() % nf.max(1), 0);
                self.grams[h * MAP_BANDS + b].add(&z[b], &y[b])?;
            }
        }
        Ok(())
    }

    /// Sum every corrected section of a draw.
    pub fn add(&mut self, draw: &DrawRows) -> anyhow::Result<()> {
        anyhow::ensure!(
            draw.n_kv_head == self.n_kv_head && draw.head_dim == self.d,
            "a draw of {} heads of {} into a fit of {} of {}",
            draw.n_kv_head,
            draw.head_dim,
            self.n_kv_head,
            self.d
        );
        for s in &draw.sections {
            self.add_section(s)?;
        }
        Ok(())
    }

    /// Add another fit's sums to these.
    pub fn merge(&mut self, other: &LearnedFit) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.grams.len() == other.grams.len() && self.d == other.d,
            "fits of different shapes"
        );
        for (a, b) in self.grams.iter_mut().zip(&other.grams) {
            for (x, y) in a.g.iter_mut().zip(&b.g) {
                *x += y;
            }
            for (x, y) in a.c.iter_mut().zip(&b.c) {
                *x += y;
            }
            a.y_sq += b.y_sq;
            a.rows += b.rows;
        }
        Ok(())
    }

    /// The map of `form` solved from these sums at ridge `lambda`; a band
    /// with no rows maps to nothing.
    pub fn solve(&self, form: Form, lambda: f64) -> anyhow::Result<LearnedMap> {
        let cols = form.cols(self.d);
        let w = self
            .grams
            .iter()
            .map(|g| {
                if g.rows == 0 {
                    Ok(vec![0.0; cols.len() * self.flat.len()])
                } else {
                    g.solve(&cols, lambda)
                }
            })
            .collect::<anyhow::Result<_>>()?;
        Ok(LearnedMap {
            form,
            lambda,
            d: self.d,
            flat: self.flat.clone(),
            cols,
            w,
        })
    }

    /// The share of these rows' displacement energy `map` removes, over every
    /// head and band: `1 − Σ|y − ŷ|² / Σ|y|²`.
    pub fn explained(&self, map: &LearnedMap) -> f64 {
        let (mut res, mut total) = (0.0, 0.0);
        for (g, w) in self.grams.iter().zip(&map.w) {
            if g.rows == 0 || g.y_sq <= 0.0 {
                continue;
            }
            res += g.y_sq * (1.0 - g.explained(&map.cols, w));
            total += g.y_sq;
        }
        if total <= 0.0 {
            0.0
        } else {
            1.0 - res / total
        }
    }
}

/// The ridge of `grid` whose map, solved on `train`, removes the most of
/// `val`'s displacement, with that share.
pub fn choose_lambda(
    train: &LearnedFit,
    val: &LearnedFit,
    form: Form,
    grid: &[f64],
) -> anyhow::Result<(f64, f64)> {
    let mut best: Option<(f64, f64)> = None;
    for &lambda in grid {
        let share = val.explained(&train.solve(form, lambda)?);
        if best.is_none_or(|(_, b)| share > b) {
            best = Some((lambda, share));
        }
    }
    best.ok_or_else(|| anyhow::anyhow!("no ridge to choose from"))
}

impl LearnedMap {
    /// One head's section rows with the map's prediction added in the flat
    /// dims: `[row·d]`.
    pub fn predict(&self, s: &SectionRows, head: usize) -> Vec<f32> {
        let (d, nf) = (self.d, self.flat.len());
        let mut out = s.stored[head].clone();
        let mut z = Vec::with_capacity(3 * d + 1);
        for r in 0..s.rows {
            z.clear();
            features(
                &s.stored[head][r * d..(r + 1) * d],
                &s.prev_tail[head],
                &s.own[head],
                &mut z,
            );
            let w = &self.w[head * MAP_BANDS + map_band(r)];
            for (k, &i) in self.flat.iter().enumerate() {
                let mut y = 0.0f64;
                for (j, &c) in self.cols.iter().enumerate() {
                    y += f64::from(z[c]) * w[j * nf + k];
                }
                out[r * d + i] += y as f32;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One head of dim 2, dim 1 flat; rows whose fresh flat value is
    /// `2·stored₁ + 3·prev_tail₁ + 1` — exactly linear in the context form,
    /// not in the row form.
    fn section(rows: usize, prev: f32) -> SectionRows {
        let stored: Vec<f32> = (0..rows)
            .flat_map(|r| [((r * 3) % 7) as f32, (r % 5) as f32])
            .collect();
        let fresh: Vec<f32> = stored
            .chunks_exact(2)
            .flat_map(|x| [x[0], 2.0 * x[1] + 3.0 * prev + 1.0])
            .collect();
        SectionRows {
            start: 0,
            rows,
            stored: vec![stored],
            fresh: vec![fresh],
            prev_tail: vec![vec![0.0, prev]],
            own: vec![vec![0.0, 0.0]],
        }
    }

    fn fit(prevs: &[f32]) -> LearnedFit {
        let mut f = LearnedFit::new(1, 2, &[false, true]);
        for &p in prevs {
            f.add_section(&section(20, p)).unwrap();
        }
        f
    }

    /// **The context form recovers a displacement linear in the context**,
    /// held out, and predicts it into the flat dim alone; the row form cannot.
    #[test]
    fn the_context_form_recovers_a_context_displacement() {
        let train = fit(&[0.0, 1.0, 2.0, 5.0]);
        let held = fit(&[3.0, -1.0]);
        let map = train.solve(Form::RowContext, 1e-9).unwrap();
        assert!(held.explained(&map) > 0.999_999, "{}", held.explained(&map));
        let s = section(20, 3.0);
        let got = map.predict(&s, 0);
        for (g, f) in got.iter().zip(&s.fresh[0]) {
            assert!((g - f).abs() < 1e-3, "{g} {f}");
        }
        // The rotary dim 0 keeps the stored value exactly: row 1's is 3.
        assert_eq!(got[2], 3.0);
        let row = train.solve(Form::Row, 1e-9).unwrap();
        assert!(held.explained(&row) < 0.9, "{}", held.explained(&row));
    }

    /// **Two fits merged sum to one fit of both**, and the ridge chosen is
    /// the one the validation rows favour.
    #[test]
    fn merged_fits_sum_and_the_ridge_is_chosen_on_validation() {
        let mut a = fit(&[0.0, 1.0]);
        a.merge(&fit(&[2.0, 5.0])).unwrap();
        assert_eq!(a, fit(&[0.0, 1.0, 2.0, 5.0]));
        assert_eq!(a.rows(), 80);
        let (lambda, share) =
            choose_lambda(&a, &fit(&[3.0]), Form::RowContext, &[10.0, 1e-9]).unwrap();
        assert_eq!(lambda, 1e-9);
        assert!(share > 0.999_999);
    }

    /// **A band with no rows maps to nothing**: a section of 20 rows fills
    /// bands 0 and 1 only, and solves.
    #[test]
    fn an_empty_band_maps_to_nothing() {
        let map = fit(&[0.0, 1.0, 2.0]).solve(Form::Row, 1e-3).unwrap();
        assert!(map.w[MAP_BANDS - 1].iter().all(|&w| w == 0.0));
    }
}
