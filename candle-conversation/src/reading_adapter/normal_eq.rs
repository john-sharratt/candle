//! Ridge regression of a displacement on a feature row, from sufficient
//! statistics, for any subset of the row's columns
//! (`docs/kv_reading_adapter.md` §5.3).
//!
//! One pass over the rows sums `G = Σ z·zᵀ` (`p × p`), `C = Σ z·yᵀ`
//! (`p × d`) and `Σ|y|²` for the full row `z`; a form of the adapter that reads
//! some of the row's blocks is solved from the sub-blocks of the same sums.
//! The ridge is relative to each column's own energy, `λ·G_ii`, so columns of
//! different scales — a V, a one-hot, a context mean — are penalised alike.

use candle::{Device, Tensor};

use super::linalg::{cholesky, cholesky_solve};

/// `Σ z·zᵀ`, `Σ z·yᵀ` and `Σ|y|²` over the rows added.
#[derive(Debug, Clone, PartialEq)]
pub struct Gram {
    pub p: usize,
    pub d: usize,
    pub rows: u64,
    pub g: Vec<f64>,
    pub c: Vec<f64>,
    pub y_sq: f64,
}

impl Gram {
    pub fn new(p: usize, d: usize) -> Self {
        Self {
            p,
            d,
            rows: 0,
            g: vec![0.0; p * p],
            c: vec![0.0; p * d],
            y_sq: 0.0,
        }
    }

    /// Add `z` (`n × p`) and `y` (`n × d`), row-major.
    pub fn add(&mut self, z: &[f32], y: &[f32]) -> anyhow::Result<()> {
        let (p, d) = (self.p, self.d);
        anyhow::ensure!(
            z.len().is_multiple_of(p) && y.len().is_multiple_of(d) && z.len() / p == y.len() / d,
            "{} features and {} targets are not matched rows of {p} and {d}",
            z.len(),
            y.len()
        );
        let n = z.len() / p;
        if n == 0 {
            return Ok(());
        }
        let zt = Tensor::from_slice(z, (n, p), &Device::Cpu)?;
        let yt = Tensor::from_slice(y, (n, d), &Device::Cpu)?;
        let zz = zt.t()?.matmul(&zt)?.flatten_all()?.to_vec1::<f32>()?;
        let zy = zt.t()?.matmul(&yt)?.flatten_all()?.to_vec1::<f32>()?;
        for (acc, v) in self.g.iter_mut().zip(&zz) {
            *acc += f64::from(*v);
        }
        for (acc, v) in self.c.iter_mut().zip(&zy) {
            *acc += f64::from(*v);
        }
        self.y_sq += y.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>();
        self.rows += n as u64;
        Ok(())
    }

    /// The sub-blocks of `G` and `C` on `cols`.
    fn sub(&self, cols: &[usize]) -> (Vec<f64>, Vec<f64>) {
        let (p, d, q) = (self.p, self.d, cols.len());
        let mut g = vec![0.0; q * q];
        let mut c = vec![0.0; q * d];
        for (i, &ci) in cols.iter().enumerate() {
            for (j, &cj) in cols.iter().enumerate() {
                g[i * q + j] = self.g[ci * p + cj];
            }
            c[i * d..(i + 1) * d].copy_from_slice(&self.c[ci * d..(ci + 1) * d]);
        }
        (g, c)
    }

    /// The ridge map on `cols` (`cols.len() × d`), each column penalised by
    /// `lambda` times its own energy. A column that never fires is left out
    /// of the solve and maps to zero.
    pub fn solve(&self, cols: &[usize], lambda: f64) -> anyhow::Result<Vec<f64>> {
        let d = self.d;
        let live: Vec<usize> = (0..cols.len())
            .filter(|&i| self.g[cols[i] * self.p + cols[i]] > 0.0)
            .collect();
        let live_cols: Vec<usize> = live.iter().map(|&i| cols[i]).collect();
        let (mut g, c) = self.sub(&live_cols);
        let q = live_cols.len();
        for i in 0..q {
            g[i * q + i] *= 1.0 + lambda;
        }
        let l = cholesky(&g, q)?;
        let w_live = cholesky_solve(&l, q, &c, d);
        let mut w = vec![0.0; cols.len() * d];
        for (k, &i) in live.iter().enumerate() {
            w[i * d..(i + 1) * d].copy_from_slice(&w_live[k * d..(k + 1) * d]);
        }
        Ok(w)
    }

    /// The energy the map `w` on `cols` puts in each pair of output
    /// directions over these rows: `wᵀ·G·w` (`d × d`, row-major), whose top
    /// eigenvectors are the directions a reduced output keeps.
    pub fn output_energy(&self, cols: &[usize], w: &[f64]) -> Vec<f64> {
        let (g, _) = self.sub(cols);
        let (q, d) = (cols.len(), self.d);
        let mut gw = vec![0.0; q * d];
        for i in 0..q {
            for j in 0..q {
                let gij = g[i * q + j];
                if gij != 0.0 {
                    for k in 0..d {
                        gw[i * d + k] += gij * w[j * d + k];
                    }
                }
            }
        }
        let mut out = vec![0.0; d * d];
        for i in 0..q {
            for a in 0..d {
                let wia = w[i * d + a];
                if wia != 0.0 {
                    for b in 0..d {
                        out[a * d + b] += wia * gw[i * d + b];
                    }
                }
            }
        }
        out
    }

    /// The share of these rows' displacement energy the map `w` on `cols`
    /// removes: `1 − Σ|y − zᵀ·w|² / Σ|y|²`.
    pub fn explained(&self, cols: &[usize], w: &[f64]) -> f64 {
        if self.y_sq <= 0.0 {
            return 0.0;
        }
        let (g, c) = self.sub(cols);
        let (q, d) = (cols.len(), self.d);
        let cross: f64 = w.iter().zip(&c).map(|(a, b)| a * b).sum();
        // tr(wᵀ·G·w) = Σ_k (Σ_i Σ_j w_ik·G_ij·w_jk).
        let mut gw = vec![0.0; q * d];
        for i in 0..q {
            for j in 0..q {
                let gij = g[i * q + j];
                if gij != 0.0 {
                    for k in 0..d {
                        gw[i * d + k] += gij * w[j * d + k];
                    }
                }
            }
        }
        let quad: f64 = w.iter().zip(&gw).map(|(a, b)| a * b).sum();
        1.0 - (self.y_sq - 2.0 * cross + quad) / self.y_sq
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An exact affine displacement is recovered on its columns**: rows
    /// z = (x, 1) with y = 2x + 3; the map is (2, 3) and explains all of it.
    #[test]
    fn an_affine_displacement_is_recovered() {
        let mut gram = Gram::new(2, 1);
        gram.add(&[1.0, 1.0, 2.0, 1.0, 4.0, 1.0], &[5.0, 7.0, 11.0])
            .unwrap();
        let w = gram.solve(&[0, 1], 0.0).unwrap();
        assert!(
            (w[0] - 2.0).abs() < 1e-9 && (w[1] - 3.0).abs() < 1e-9,
            "{w:?}"
        );
        assert!((gram.explained(&[0, 1], &w) - 1.0).abs() < 1e-12);
        // The slope alone leaves the shift unexplained.
        let w = gram.solve(&[0], 0.0).unwrap();
        assert!(gram.explained(&[0], &w) < 1.0);
    }

    /// **A column that never fires maps to zero** and does not stop the solve.
    #[test]
    fn a_silent_column_maps_to_zero() {
        // One row z = (2, 0), y = 4: G₀₀ = 4 (an exact factor, 2), C₀ = 8.
        let mut gram = Gram::new(2, 1);
        gram.add(&[2.0, 0.0], &[4.0]).unwrap();
        let w = gram.solve(&[0, 1], 0.0).unwrap();
        assert_eq!(w, vec![2.0, 0.0]);
    }

    /// **The ridge is relative to each column's energy**: one column, G = 4,
    /// C = 8, λ = 1 → w = 8 / (4·2) = 1.
    #[test]
    fn the_ridge_is_per_column() {
        let mut gram = Gram::new(1, 1);
        gram.add(&[2.0], &[4.0]).unwrap();
        let w = gram.solve(&[0], 1.0).unwrap();
        assert!((w[0] - 1.0).abs() < 1e-12, "{w:?}");
    }

    /// **A map's output energy is `wᵀ·G·w`**: one column of energy 4 mapped
    /// to (1, 2).
    #[test]
    fn the_output_energy_is_w_g_w() {
        let mut gram = Gram::new(1, 2);
        gram.add(&[2.0], &[0.0, 0.0]).unwrap();
        assert_eq!(
            gram.output_energy(&[0], &[1.0, 2.0]),
            vec![4.0, 8.0, 8.0, 16.0]
        );
    }

    /// **Unmatched rows are refused.**
    #[test]
    fn unmatched_rows_are_refused() {
        let mut gram = Gram::new(2, 1);
        assert!(gram.add(&[1.0, 2.0], &[1.0, 2.0]).is_err());
    }
}
