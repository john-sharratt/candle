//! The class core's normal equations, assembled from per-class statistics
//! (`docs/kv_reading_adapter.md` §5.3, §8.1).
//!
//! The class core reads a corrected token's feature row
//! `z = [x | e_c | e_c ⊗ A·x]`: its sealed V (`d`), its class one-hot
//! (`classes`), and `A·x` (`r`) in its class's block of the core
//! (`classes × r`). Its Gram `Σ z·zᵀ` and cross `Σ z·yᵀ` are fixed by the
//! per-class sums, whatever `A` is:
//!
//! | block | Gram | cross |
//! |---|---|---|
//! | `x, x` | `Σ_c G_c` | `Σ_c C_c` |
//! | `x, e_c` | `s_c` | `t_c` (on `e_c`) |
//! | `x, core_c` | `G_c·Aᵀ` | `A·C_c` (on `core_c`) |
//! | `e_c, e_c` | `n_c` | |
//! | `e_c, core_c` | `A·s_c` | |
//! | `core_c, core_c` | `A·G_c·Aᵀ` | |
//!
//! — so `A` is chosen after the rows are summed, from those same sums, and
//! one pass over the pairs suffices.

use super::super::normal_eq::Gram;
use super::stats::ClassStats;

/// The column layout of the class core's row, for heads of `d`, a core of
/// rank `r` and `classes` classes: `[x | e | core]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub d: usize,
    pub r: usize,
    pub classes: usize,
}

impl Layout {
    /// Where class `c`'s one-hot column is.
    pub fn class(&self, c: usize) -> usize {
        self.d + c
    }

    /// Where class `c`'s core block starts.
    pub fn core(&self, c: usize) -> usize {
        self.d + self.classes + c * self.r
    }

    /// The row's width.
    pub fn width(&self) -> usize {
        self.d + self.classes + self.classes * self.r
    }
}

/// `A·m` for `A` (`r × d`, f32) and `m` (`d × k`, row-major): `r × k`.
fn a_times(a: &[f32], r: usize, d: usize, m: &[f64], k: usize) -> Vec<f64> {
    let mut out = vec![0.0; r * k];
    for i in 0..r {
        for j in 0..d {
            let aij = f64::from(a[i * d + j]);
            if aij == 0.0 {
                continue;
            }
            let row = &m[j * k..(j + 1) * k];
            for (o, v) in out[i * k..(i + 1) * k].iter_mut().zip(row) {
                *o += aij * v;
            }
        }
    }
    out
}

/// The class core's Gram over `stats`' rows, under the projection `a`
/// (`r × d`, row-major).
pub fn assemble(stats: &ClassStats, a: &[f32], r: usize) -> anyhow::Result<Gram> {
    let (d, classes) = (stats.d, stats.classes);
    anyhow::ensure!(
        a.len() == r * d,
        "a projection of {} for {r} × {d}",
        a.len()
    );
    let layout = Layout { d, r, classes };
    let p = layout.width();
    let mut gram = Gram::new(p, d);
    gram.rows = stats.rows();
    gram.y_sq = stats.energy();
    let dd = d * d;
    let set = |g: &mut Vec<f64>, i: usize, j: usize, v: f64| {
        g[i * p + j] = v;
        g[j * p + i] = v;
    };
    for c in 0..classes {
        if stats.n[c] == 0 {
            continue;
        }
        let g_c = &stats.g[c * dd..(c + 1) * dd];
        let c_c = &stats.c[c * dd..(c + 1) * dd];
        let s_c = &stats.s[c * d..(c + 1) * d];
        let t_c = &stats.t[c * d..(c + 1) * d];
        // x, x and its cross.
        for i in 0..d {
            for j in 0..d {
                gram.g[i * p + j] += g_c[i * d + j];
                gram.c[i * d + j] += c_c[i * d + j];
            }
        }
        // x, e_c; e_c, e_c; e_c's cross.
        let e = layout.class(c);
        for (i, &s) in s_c.iter().enumerate() {
            set(&mut gram.g, i, e, s);
        }
        gram.g[e * p + e] = stats.n[c] as f64;
        gram.c[e * d..(e + 1) * d].copy_from_slice(t_c);
        // A·G_c (r × d) is (G_c·Aᵀ)ᵀ, G_c being symmetric.
        let ag = a_times(a, r, d, g_c, d);
        let k0 = layout.core(c);
        for k in 0..r {
            for i in 0..d {
                set(&mut gram.g, i, k0 + k, ag[k * d + i]);
            }
        }
        // core_c, core_c = A·G_c·Aᵀ.
        for k in 0..r {
            for l in 0..r {
                let v: f64 = (0..d)
                    .map(|j| ag[k * d + j] * f64::from(a[l * d + j]))
                    .sum();
                gram.g[(k0 + k) * p + k0 + l] = v;
            }
        }
        // e_c, core_c = A·s_c.
        let a_s = a_times(a, r, d, s_c, 1);
        for (k, &v) in a_s.iter().enumerate() {
            set(&mut gram.g, e, k0 + k, v);
        }
        // core_c's cross = A·C_c.
        let ac = a_times(a, r, d, c_c, d);
        gram.c[k0 * d..(k0 + r) * d].copy_from_slice(&ac);
    }
    Ok(gram)
}

#[cfg(test)]
mod tests {
    use super::super::super::lab::blocks::{rows, Basis, Block, Widths};
    use super::*;

    /// **The assembled Gram is the Gram of the rows themselves**: three
    /// classes, rows of 2, a rank-1 core, against the lab's own feature rows
    /// summed directly on the class core's columns.
    #[test]
    fn the_assembled_gram_is_the_rows_gram() {
        let (d, r, classes) = (2, 1, 3);
        let sealed = [1.0, 2.0, 0.5, -1.0, 3.0, 0.0, 2.0, 2.0];
        let fresh = [1.5, 2.0, 0.0, -1.0, 3.0, 1.0, 1.0, 2.5];
        let class = [2, 0, 2, 1];
        let a = [0.5f32, -1.0];
        let mut stats = ClassStats::new(d, classes);
        stats.add(&sealed, &fresh, &class).unwrap();
        let assembled = assemble(&stats, &a, r).unwrap();

        let widths = Widths {
            d,
            r,
            rf: 0,
            classes,
        };
        let basis = Basis {
            widths,
            a: a.to_vec(),
            rf_w: vec![],
            rf_b: vec![],
        };
        let zero = vec![0.0; sealed.len()];
        let z = rows(&basis, &sealed, &class, &zero, &zero).unwrap();
        let y: Vec<f32> = fresh.iter().zip(&sealed).map(|(f, s)| f - s).collect();
        let mut direct = Gram::new(widths.total(), d);
        direct.add(&z, &y).unwrap();
        let cols = widths.columns(&[Block::V, Block::Class, Block::Core]);
        let p = assembled.p;
        assert_eq!(cols.len(), p);
        for (i, &ci) in cols.iter().enumerate() {
            for (j, &cj) in cols.iter().enumerate() {
                let (got, want) = (assembled.g[i * p + j], direct.g[ci * direct.p + cj]);
                assert!((got - want).abs() < 1e-9, "G[{i},{j}] {got} != {want}");
            }
            for k in 0..d {
                let (got, want) = (assembled.c[i * d + k], direct.c[ci * d + k]);
                assert!((got - want).abs() < 1e-9, "C[{i},{k}] {got} != {want}");
            }
        }
        assert_eq!(assembled.rows, direct.rows);
        assert!((assembled.y_sq - direct.y_sq).abs() < 1e-9);
    }
}
