//! One KV head's sufficient statistics for the fit, accumulated pair by pair
//! and never holding a row: with `x` a placed token's sealed V and
//! `y = v_fresh − v_sealed` its displacement, `G = Σ x·xᵀ`, `C = Σ x·yᵀ`, and
//! the squared norms of both. Each pair's products are one CPU GEMM; the sums
//! across pairs are kept in `f64`.

use candle::{Device, Tensor};

/// `Σ x·xᵀ`, `Σ x·yᵀ` and the norms over every row added, for rows of `d`.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadStats {
    pub d: usize,
    pub rows: u64,
    /// `d × d`, row-major.
    pub g: Vec<f64>,
    /// `d × d`, row-major: `c[i·d + j] = Σ x_i·y_j`.
    pub c: Vec<f64>,
    /// `Σ |y|²`: the displacement's energy, what an empty fit leaves.
    pub y_sq: f64,
    /// `Σ |x|²`: the sealed V's energy, `tr G`.
    pub x_sq: f64,
}

impl HeadStats {
    pub fn new(d: usize) -> Self {
        Self {
            d,
            rows: 0,
            g: vec![0.0; d * d],
            c: vec![0.0; d * d],
            y_sq: 0.0,
            x_sq: 0.0,
        }
    }

    /// Add `sealed` and `fresh`, each `rows × d` row-major, as matched rows.
    pub fn add(&mut self, sealed: &[f32], fresh: &[f32]) -> anyhow::Result<()> {
        let d = self.d;
        anyhow::ensure!(
            sealed.len() == fresh.len() && sealed.len().is_multiple_of(d),
            "{} sealed and {} fresh floats are not matched rows of {d}",
            sealed.len(),
            fresh.len()
        );
        let n = sealed.len() / d;
        if n == 0 {
            return Ok(());
        }
        let y: Vec<f32> = fresh.iter().zip(sealed).map(|(f, s)| f - s).collect();
        let x = Tensor::from_slice(sealed, (n, d), &Device::Cpu)?;
        let yt = Tensor::from_slice(&y, (n, d), &Device::Cpu)?;
        let xt_x = x.t()?.matmul(&x)?.flatten_all()?.to_vec1::<f32>()?;
        let xt_y = x.t()?.matmul(&yt)?.flatten_all()?.to_vec1::<f32>()?;
        for (acc, v) in self.g.iter_mut().zip(&xt_x) {
            *acc += f64::from(*v);
        }
        for (acc, v) in self.c.iter_mut().zip(&xt_y) {
            *acc += f64::from(*v);
        }
        self.y_sq += y.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>();
        self.x_sq += sealed
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>();
        self.rows += n as u64;
        Ok(())
    }

    /// The displacement's norm relative to the sealed V's: `√(Σ|y|² / Σ|x|²)`.
    pub fn relative_displacement(&self) -> f64 {
        if self.x_sq > 0.0 {
            (self.y_sq / self.x_sq).sqrt()
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **G, C and the norms are the sums over the rows**, across adds.
    #[test]
    fn the_statistics_are_sums_over_rows() {
        let mut s = HeadStats::new(2);
        // x rows (1,2), (3,0); fresh (2,2), (3,1) → y rows (1,0), (0,1).
        s.add(&[1.0, 2.0, 3.0, 0.0], &[2.0, 2.0, 3.0, 1.0]).unwrap();
        assert_eq!(s.rows, 2);
        assert_eq!(s.g, vec![10.0, 2.0, 2.0, 4.0]);
        assert_eq!(s.c, vec![1.0, 3.0, 2.0, 0.0]);
        assert_eq!(s.y_sq, 2.0);
        assert_eq!(s.x_sq, 14.0);
        // One more row: x (0,1), fresh (0,3) → y (0,2).
        s.add(&[0.0, 1.0], &[0.0, 3.0]).unwrap();
        assert_eq!(s.rows, 3);
        assert_eq!(s.g, vec![10.0, 2.0, 2.0, 5.0]);
        assert_eq!(s.c, vec![1.0, 3.0, 2.0, 2.0]);
        assert_eq!(s.y_sq, 6.0);
        assert_eq!(s.x_sq, 15.0);
    }

    /// **Unmatched rows are refused**, and no rows change nothing.
    #[test]
    fn unmatched_rows_are_refused() {
        let mut s = HeadStats::new(2);
        assert!(s.add(&[1.0, 2.0], &[1.0]).is_err());
        assert!(s.add(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]).is_err());
        s.add(&[], &[]).unwrap();
        assert_eq!(s, HeadStats::new(2));
    }
}
