//! One KV head's sufficient statistics for the class core, split by class
//! (`docs/kv_reading_adapter.md` §8.1).
//!
//! With `x` a corrected token's sealed V and `y = v_fresh − v_sealed` its
//! displacement, each class `c` keeps `G_c = Σ x·xᵀ`, `C_c = Σ x·yᵀ`,
//! `s_c = Σ x`, `t_c = Σ y`, its count and its energies. These are all the
//! class core's normal equations need for any projection `A`
//! ([`super::assemble`]), so they are summed in one pass, pair by pair and in
//! any order, and two sets add ([`ClassStats::merge`]). Each class's products
//! are one CPU GEMM per pair; the sums are kept in `f64`.

use candle::{Device, Tensor};

use super::super::stats::HeadStats;

/// A head's statistics per class, for rows of `d`.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassStats {
    pub d: usize,
    pub classes: usize,
    /// Rows per class.
    pub n: Vec<u64>,
    /// `classes × d × d`: `G_c`, row-major.
    pub g: Vec<f64>,
    /// `classes × d × d`: `C_c[i·d + j] = Σ x_i·y_j`.
    pub c: Vec<f64>,
    /// `classes × d`: `Σ x`.
    pub s: Vec<f64>,
    /// `classes × d`: `Σ y`.
    pub t: Vec<f64>,
    /// Per class, `Σ |y|²`.
    pub y_sq: Vec<f64>,
    /// Per class, `Σ |x|²`.
    pub x_sq: Vec<f64>,
}

fn add_into(acc: &mut [f64], v: &[f32]) {
    for (a, x) in acc.iter_mut().zip(v) {
        *a += f64::from(*x);
    }
}

fn add_f64(acc: &mut [f64], v: &[f64]) {
    for (a, x) in acc.iter_mut().zip(v) {
        *a += *x;
    }
}

impl ClassStats {
    pub fn new(d: usize, classes: usize) -> Self {
        Self {
            d,
            classes,
            n: vec![0; classes],
            g: vec![0.0; classes * d * d],
            c: vec![0.0; classes * d * d],
            s: vec![0.0; classes * d],
            t: vec![0.0; classes * d],
            y_sq: vec![0.0; classes],
            x_sq: vec![0.0; classes],
        }
    }

    /// Add `sealed` and `fresh` (each `n × d`, row-major) as matched rows,
    /// row `i` of class `classes[i]`.
    pub fn add(&mut self, sealed: &[f32], fresh: &[f32], classes: &[usize]) -> anyhow::Result<()> {
        let d = self.d;
        anyhow::ensure!(
            sealed.len() == fresh.len() && sealed.len() == classes.len() * d,
            "{} sealed and {} fresh floats are not {} rows of {d}",
            sealed.len(),
            fresh.len(),
            classes.len()
        );
        if let Some(&bad) = classes.iter().find(|&&c| c >= self.classes) {
            anyhow::bail!("class {bad} of {}", self.classes);
        }
        for class in 0..self.classes {
            let rows: Vec<usize> = (0..classes.len())
                .filter(|&i| classes[i] == class)
                .collect();
            if rows.is_empty() {
                continue;
            }
            let n = rows.len();
            let mut x = Vec::with_capacity(n * d);
            let mut y = Vec::with_capacity(n * d);
            for &i in &rows {
                let (xs, fs) = (&sealed[i * d..(i + 1) * d], &fresh[i * d..(i + 1) * d]);
                x.extend_from_slice(xs);
                y.extend(fs.iter().zip(xs).map(|(f, s)| f - s));
            }
            let xt = Tensor::from_slice(&x, (n, d), &Device::Cpu)?;
            let yt = Tensor::from_slice(&y, (n, d), &Device::Cpu)?;
            let xx = xt.t()?.matmul(&xt)?.flatten_all()?.to_vec1::<f32>()?;
            let xy = xt.t()?.matmul(&yt)?.flatten_all()?.to_vec1::<f32>()?;
            let dd = d * d;
            add_into(&mut self.g[class * dd..(class + 1) * dd], &xx);
            add_into(&mut self.c[class * dd..(class + 1) * dd], &xy);
            for row in 0..n {
                add_into(
                    &mut self.s[class * d..(class + 1) * d],
                    &x[row * d..(row + 1) * d],
                );
                add_into(
                    &mut self.t[class * d..(class + 1) * d],
                    &y[row * d..(row + 1) * d],
                );
            }
            self.y_sq[class] += y.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
            self.x_sq[class] += x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
            self.n[class] += n as u64;
        }
        Ok(())
    }

    /// Add another head's statistics of the same shape.
    pub fn merge(&mut self, other: &ClassStats) -> anyhow::Result<()> {
        anyhow::ensure!(
            other.d == self.d && other.classes == self.classes,
            "statistics of {}×{} merged into {}×{}",
            other.classes,
            other.d,
            self.classes,
            self.d
        );
        for (a, b) in self.n.iter_mut().zip(&other.n) {
            *a += b;
        }
        add_f64(&mut self.g, &other.g);
        add_f64(&mut self.c, &other.c);
        add_f64(&mut self.s, &other.s);
        add_f64(&mut self.t, &other.t);
        add_f64(&mut self.y_sq, &other.y_sq);
        add_f64(&mut self.x_sq, &other.x_sq);
        Ok(())
    }

    /// Rows over every class.
    pub fn rows(&self) -> u64 {
        self.n.iter().sum()
    }

    /// The displacement energy over every class.
    pub fn energy(&self) -> f64 {
        self.y_sq.iter().sum()
    }

    /// The statistics with the classes summed: the linear fit's.
    pub fn total(&self) -> HeadStats {
        let (d, dd) = (self.d, self.d * self.d);
        let mut out = HeadStats::new(d);
        for class in 0..self.classes {
            add_f64(&mut out.g, &self.g[class * dd..(class + 1) * dd]);
            add_f64(&mut out.c, &self.c[class * dd..(class + 1) * dd]);
        }
        out.rows = self.rows();
        out.y_sq = self.energy();
        out.x_sq = self.x_sq.iter().sum();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each row lands in its class**: x = 2 in class 0 with y = 1, x = 3 in
    /// class 1 with y = −1 (d = 1).
    #[test]
    fn each_row_lands_in_its_class() {
        let mut s = ClassStats::new(1, 2);
        s.add(&[2.0, 3.0], &[3.0, 2.0], &[0, 1]).unwrap();
        assert_eq!(s.n, vec![1, 1]);
        assert_eq!(s.g, vec![4.0, 9.0]);
        assert_eq!(s.c, vec![2.0, -3.0]);
        assert_eq!(s.s, vec![2.0, 3.0]);
        assert_eq!(s.t, vec![1.0, -1.0]);
        assert_eq!(s.y_sq, vec![1.0, 1.0]);
        assert_eq!(s.x_sq, vec![4.0, 9.0]);
    }

    /// **The classes summed are the linear fit's statistics.**
    #[test]
    fn the_total_is_the_linear_statistics() {
        let sealed = [1.0, 2.0, 0.5, -1.0, 3.0, 0.0];
        let fresh = [1.5, 2.0, 0.0, -1.0, 3.0, 1.0];
        let mut by_class = ClassStats::new(2, 3);
        by_class.add(&sealed, &fresh, &[2, 0, 2]).unwrap();
        let mut linear = HeadStats::new(2);
        linear.add(&sealed, &fresh).unwrap();
        assert_eq!(by_class.total(), linear);
    }

    /// **Two sets add as one**: the rows split across two merge to the rows
    /// added together.
    #[test]
    fn two_sets_merge_as_one() {
        let mut a = ClassStats::new(1, 2);
        a.add(&[1.0], &[2.0], &[0]).unwrap();
        let mut b = ClassStats::new(1, 2);
        b.add(&[3.0], &[1.0], &[1]).unwrap();
        a.merge(&b).unwrap();
        let mut both = ClassStats::new(1, 2);
        both.add(&[1.0, 3.0], &[2.0, 1.0], &[0, 1]).unwrap();
        assert_eq!(a, both);
        assert!(a.merge(&ClassStats::new(2, 2)).is_err());
    }

    /// **A class out of range is refused.**
    #[test]
    fn a_class_out_of_range_is_refused() {
        let mut s = ClassStats::new(1, 2);
        assert!(s.add(&[1.0], &[1.0], &[2]).is_err());
    }
}
