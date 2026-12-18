//! One KV head's fit (`docs/kv_reading_adapter.md` §5): ridge regression of
//! the displacement on the sealed V, its best rank-`r` form, the LoRA pair that
//! applies it, and the held-out share of the displacement it explains.
//!
//! In row form a placed token's displacement is fitted as `y ≈ xᵀ·M`, with
//! `M = (G + λI)⁻¹·C`. The reduced rank keeps the `r` directions of the
//! output that the fitted map reaches with the most energy — the top
//! eigenvectors `V_r` of `Cᵀ·(G + λI)⁻¹·C = Cᵀ·M` — so `M_r = M·V_r·V_rᵀ`. The
//! LoRA applies it to a column `v` as `v' = v + B·(A·v)`, with `A = (M·V_r)ᵀ`
//! (`r × d`) and `B = V_r` (`d × r`).

use super::linalg::{cholesky, cholesky_solve, symmetric_eigen};
use super::stats::HeadStats;

/// A head's ridge map and the directions its reduced ranks keep.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadFit {
    pub d: usize,
    /// `d × d`, row-major: the full-rank map, `y ≈ xᵀ·M`.
    pub m: Vec<f64>,
    /// The energy each output direction carries, largest first.
    pub energy: Vec<f64>,
    /// `d × d`, row-major: the output directions as columns, in `energy`'s
    /// order.
    pub basis: Vec<f64>,
}

/// Fit `stats` with ridge `rel` × the mean diagonal of `G`.
pub fn fit(stats: &HeadStats, rel: f64) -> anyhow::Result<HeadFit> {
    let d = stats.d;
    let lambda = rel * stats.x_sq / d as f64;
    let mut a = stats.g.clone();
    for i in 0..d {
        a[i * d + i] += lambda;
    }
    let l = cholesky(&a, d)?;
    let m = cholesky_solve(&l, d, &stats.c, d);
    // S = Cᵀ·M, symmetric in exact arithmetic; symmetrised against rounding.
    let mut s = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            s[i * d + j] = (0..d).map(|k| stats.c[k * d + i] * m[k * d + j]).sum();
        }
    }
    for i in 0..d {
        for j in i + 1..d {
            let mean = 0.5 * (s[i * d + j] + s[j * d + i]);
            s[i * d + j] = mean;
            s[j * d + i] = mean;
        }
    }
    let (energy, basis) = symmetric_eigen(&s, d);
    Ok(HeadFit {
        d,
        m,
        energy,
        basis,
    })
}

impl HeadFit {
    /// `M·V_r`, `d × r`.
    fn projected(&self, r: usize) -> Vec<f64> {
        let d = self.d;
        let mut out = vec![0.0; d * r];
        for i in 0..d {
            for k in 0..r {
                out[i * r + k] = (0..d)
                    .map(|j| self.m[i * d + j] * self.basis[j * d + k])
                    .sum();
            }
        }
        out
    }

    /// The rank-`r` map `M_r = M·V_r·V_rᵀ`, `d × d`.
    pub fn reduced(&self, r: usize) -> Vec<f64> {
        let d = self.d;
        let r = r.min(d);
        let mv = self.projected(r);
        let mut out = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                out[i * d + j] = (0..r).map(|k| mv[i * r + k] * self.basis[j * d + k]).sum();
            }
        }
        out
    }

    /// The LoRA pair at rank `r`: `A` (`r × d`) and `B` (`d × r`), row-major,
    /// with `v' = v + B·(A·v)`.
    pub fn lora(&self, r: usize) -> (Vec<f32>, Vec<f32>) {
        let d = self.d;
        let r = r.min(d);
        let mv = self.projected(r);
        let mut a = vec![0.0f32; r * d];
        let mut b = vec![0.0f32; d * r];
        for k in 0..r {
            for j in 0..d {
                a[k * d + j] = mv[j * r + k] as f32;
                b[j * r + k] = self.basis[j * d + k] as f32;
            }
        }
        (a, b)
    }
}

/// The two terms of the residual a map `m` (`d × d`) leaves on `stats`'
/// rows: `Σ yᵀ·(xᵀ·m)ᵀ = tr(mᵀ·C)` and `Σ |xᵀ·m|² = tr(mᵀ·G·m)`, so that
/// `Σ|y − g·xᵀ·m|² = Σ|y|² − 2g·cross + g²·quad` for a gain `g`.
pub fn cross_quad(stats: &HeadStats, m: &[f64]) -> (f64, f64) {
    let d = stats.d;
    let cross: f64 = m.iter().zip(&stats.c).map(|(a, b)| a * b).sum();
    let mut quad = 0.0;
    for j in 0..d {
        for i in 0..d {
            let gm: f64 = (0..d).map(|k| stats.g[i * d + k] * m[k * d + j]).sum();
            quad += m[i * d + j] * gm;
        }
    }
    (cross, quad)
}

/// The share of `held`'s displacement energy the map `m` (`d × d`) removes:
/// `1 − Σ|y − xᵀ·m|² / Σ|y|²`. Zero for rows that carry no displacement.
pub fn explained(held: &HeadStats, m: &[f64]) -> f64 {
    explained_with_gain(held, m, 1.0)
}

/// [`explained`] with the map scaled by `gain`.
pub fn explained_with_gain(held: &HeadStats, m: &[f64], gain: f64) -> f64 {
    if held.y_sq <= 0.0 {
        return 0.0;
    }
    let (cross, quad) = cross_quad(held, m);
    let residual = held.y_sq - 2.0 * gain * cross + gain * gain * quad;
    1.0 - residual / held.y_sq
}

/// The gain on `m` that leaves the least residual on `stats`' rows,
/// `cross / quad`; 1 where `m` moves none of them.
pub fn best_gain(stats: &HeadStats, m: &[f64]) -> f64 {
    let (cross, quad) = cross_quad(stats, m);
    if quad > 0.0 {
        cross / quad
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(g: [f64; 4], c: [f64; 4], y_sq: f64) -> HeadStats {
        HeadStats {
            d: 2,
            rows: 2,
            g: g.to_vec(),
            c: c.to_vec(),
            y_sq,
            x_sq: g[0] + g[3],
        }
    }

    /// **An exact linear displacement is recovered and explained in full**:
    /// rows x = (2,0), (0,1) displaced by (1,0), (0,0) — `M = [[½,0],[0,0]]`.
    #[test]
    fn an_exact_displacement_is_recovered() {
        let s = stats([4.0, 0.0, 0.0, 1.0], [2.0, 0.0, 0.0, 0.0], 1.0);
        let f = fit(&s, 0.0).unwrap();
        assert_eq!(f.m, vec![0.5, 0.0, 0.0, 0.0]);
        assert_eq!(f.energy, vec![1.0, 0.0]);
        assert_eq!(f.reduced(1), vec![0.5, 0.0, 0.0, 0.0]);
        assert_eq!(explained(&s, &f.reduced(1)), 1.0);
        assert_eq!(explained(&s, &f.reduced(0)), 0.0);
        let (a, b) = f.lora(1);
        assert_eq!(a, vec![0.5, 0.0]);
        assert_eq!(b, vec![1.0, 0.0]);
    }

    /// **A lower rank keeps the stronger direction**: x = e1, e2 displaced by
    /// (1,0), (0,½); rank 1 keeps e1 and explains 1 of 1¼.
    #[test]
    fn a_lower_rank_keeps_the_stronger_direction() {
        let s = stats([1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.5], 1.25);
        let f = fit(&s, 0.0).unwrap();
        assert_eq!(f.energy, vec![1.0, 0.25]);
        assert_eq!(f.reduced(1), vec![1.0, 0.0, 0.0, 0.0]);
        assert!((explained(&s, &f.reduced(1)) - 0.8).abs() < 1e-15);
        assert_eq!(explained(&s, &f.reduced(2)), 1.0);
    }

    /// **The LoRA applies the reduced map**: `B·(A·v) = M_rᵀ·v` for a column
    /// `v`, here with a map that mixes the two dims.
    #[test]
    fn the_lora_applies_the_reduced_map() {
        let s = stats([2.0, 0.0, 0.0, 2.0], [2.0, 1.0, 1.0, 2.0], 5.0);
        let f = fit(&s, 0.0).unwrap();
        let v = [3.0, -1.0];
        for r in 1..=2 {
            let mr = f.reduced(r);
            let (a, b) = f.lora(r);
            let av: Vec<f64> = (0..r)
                .map(|k| (0..2).map(|j| f64::from(a[k * 2 + j]) * v[j]).sum())
                .collect();
            for i in 0..2 {
                let bav: f64 = (0..r).map(|k| f64::from(b[i * r + k]) * av[k]).sum();
                let want: f64 = (0..2).map(|j| mr[j * 2 + i] * v[j]).sum();
                assert!(
                    (bav - want).abs() < 1e-6,
                    "rank {r} dim {i}: {bav} vs {want}"
                );
            }
        }
    }

    /// **The best gain rescales a map to the rows it is measured on**: rows
    /// x = e1 displaced by 2·e1 against `M = [[1,0],[0,0]]` take gain 2, and
    /// explain all of it at that gain, ¾ at gain 1.
    #[test]
    fn the_best_gain_rescales_the_map() {
        let s = stats([1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], 4.0);
        let m = [1.0, 0.0, 0.0, 0.0];
        assert_eq!(cross_quad(&s, &m), (2.0, 1.0));
        assert_eq!(best_gain(&s, &m), 2.0);
        assert_eq!(explained_with_gain(&s, &m, 2.0), 1.0);
        assert_eq!(explained(&s, &m), 0.75);
        assert_eq!(best_gain(&s, &[0.0; 4]), 1.0);
    }

    /// **The ridge shrinks the map**: λ = 1 × mean diag(G) = 2.5 against G =
    /// diag(4, 1).
    #[test]
    fn the_ridge_shrinks_the_map() {
        let s = stats([4.0, 0.0, 0.0, 1.0], [2.0, 0.0, 0.0, 0.0], 1.0);
        let f = fit(&s, 1.0).unwrap();
        assert!((f.m[0] - 2.0 / 6.5).abs() < 1e-15);
        assert!(explained(&s, &f.m) < 1.0);
    }
}
