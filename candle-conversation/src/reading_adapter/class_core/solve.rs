//! One KV head's class core, solved from its statistics
//! (`docs/kv_reading_adapter.md` §3.4, §5.3, §8.1).
//!
//! The correction of a corrected token of class `c` whose sealed V is `x` is
//! `δ = xᵀ·W_x + (A·x)ᵀ·W_c`: a full-rank linear map shared by every class
//! and a rank-`r` core per class through one shared projection `A`. As in
//! the lab: the linear fit over every class gives `A` (its rank-`r` LoRA
//! input side); the class core's normal equations are assembled under that
//! `A` ([`super::assemble`]) and solved on `[x | e_c ⊗ A·x]` — the class
//! one-hots left out, a shift per class being worth 0.2 points and the
//! kernels carrying no per-class mass — at each ridge of [`RIDGES`] on the
//! fitting pairs; the one the held-out pairs score best is kept, with its
//! held-out share.

use super::super::fit::fit;
use super::assemble::{assemble, Layout};
use super::stats::ClassStats;

/// The ridges tried, each relative to a column's own energy.
pub const RIDGES: [f64; 3] = [1e-3, 1e-2, 1e-1];

/// The ridge of the linear fit that chooses `A`, relative to the mean
/// diagonal of its Gram.
const LINEAR_RIDGE: f64 = 1e-3;

/// One KV head's class core.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadCore {
    pub layout: Layout,
    /// `r × d`, row-major: `A`.
    pub a: Vec<f32>,
    /// `d × d`, row-major: `W_x`, `δ_j = Σ_i x_i·W_x[i][j]`.
    pub w_x: Vec<f32>,
    /// `classes × r × d`, row-major: `W_c` per class.
    pub w_core: Vec<f32>,
    /// The ridge chosen.
    pub ridge: f64,
    /// The share of the held-out displacement it explains.
    pub held: f64,
    /// The held-out displacement energy that share is of.
    pub held_energy: f64,
}

/// The columns the class core reads: `x`, then every class's core block.
pub fn columns(layout: &Layout) -> Vec<usize> {
    (0..layout.d)
        .chain((0..layout.classes).flat_map(|c| {
            let k0 = layout.core(c);
            k0..k0 + layout.r
        }))
        .collect()
}

/// Solve one head at core rank `r` from its fitting and held-out statistics.
pub fn solve_head(fitting: &ClassStats, held: &ClassStats, r: usize) -> anyhow::Result<HeadCore> {
    anyhow::ensure!(
        fitting.rows() > 0 && held.rows() > 0,
        "{} fitting and {} held-out rows",
        fitting.rows(),
        held.rows()
    );
    let (d, classes) = (fitting.d, fitting.classes);
    let r = r.min(d);
    let (a, _) = fit(&fitting.total(), LINEAR_RIDGE)?.lora(r);
    let fit_g = assemble(fitting, &a, r)?;
    let held_g = assemble(held, &a, r)?;
    let layout = Layout { d, r, classes };
    let cols = columns(&layout);
    let mut best: Option<(f64, f64, Vec<f64>)> = None;
    for ridge in RIDGES {
        let w = fit_g.solve(&cols, ridge)?;
        let share = held_g.explained(&cols, &w);
        if best.as_ref().is_none_or(|(_, s, _)| share > *s) {
            best = Some((ridge, share, w));
        }
    }
    let (ridge, held_share, w) = best.expect("RIDGES is not empty");
    let w: Vec<f32> = w.into_iter().map(|v| v as f32).collect();
    let (w_x, w_core) = w.split_at(d * d);
    Ok(HeadCore {
        layout,
        a,
        w_x: w_x.to_vec(),
        w_core: w_core.to_vec(),
        ridge,
        held: held_share,
        held_energy: held.energy(),
    })
}

/// The share over many heads, each weighed by the energy it is a share of.
pub fn weighed_share(heads: &[&HeadCore]) -> f64 {
    let (mut resid, mut energy) = (0.0, 0.0);
    for h in heads {
        resid += (1.0 - h.held) * h.held_energy;
        energy += h.held_energy;
    }
    if energy > 0.0 {
        1.0 - resid / energy
    } else {
        0.0
    }
}

impl HeadCore {
    /// The correction of one token of class `c` whose sealed V is `x`:
    /// `xᵀ·W_x + (A·x)ᵀ·W_c`, `d` wide.
    pub fn correction(&self, x: &[f32], c: usize) -> Vec<f32> {
        let Layout { d, r, .. } = self.layout;
        let u: Vec<f32> = (0..r)
            .map(|k| (0..d).map(|i| self.a[k * d + i] * x[i]).sum())
            .collect();
        let core = &self.w_core[c * r * d..(c + 1) * r * d];
        (0..d)
            .map(|j| {
                let lin: f32 = (0..d).map(|i| x[i] * self.w_x[i * d + j]).sum();
                let cls: f32 = (0..r).map(|k| u[k] * core[k * d + j]).sum();
                lin + cls
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows of d = 2 whose displacement depends on their class: class 0 moves
    /// along x's first axis by `1.5·x₀`, class 1 by `0.5·x₀` — a shared map
    /// (`x₀`, the direction `A` keeps) and `±0.5·x₀` per class through it;
    /// exact for the class core and beyond any one linear map.
    fn by_class(n: usize, seed: u32) -> (ClassStats, Vec<(Vec<f32>, usize)>) {
        let mut stats = ClassStats::new(2, 2);
        let (mut sealed, mut fresh, mut class, mut rows) = (vec![], vec![], vec![], vec![]);
        for i in 0..n {
            let c = i % 2;
            let x = [
                ((i as u32 * 7 + seed) % 11) as f32 - 5.0,
                ((i as u32 * 3 + seed) % 5) as f32 - 2.0,
            ];
            let gain = if c == 0 { 1.5 } else { 0.5 };
            sealed.extend_from_slice(&x);
            fresh.extend_from_slice(&[x[0] + gain * x[0], x[1]]);
            class.push(c);
            rows.push((x.to_vec(), c));
        }
        stats.add(&sealed, &fresh, &class).unwrap();
        (stats, rows)
    }

    /// **A displacement that changes with the class is explained held out**,
    /// and each token's correction is its class's.
    #[test]
    fn a_class_dependent_map_is_explained() {
        let (fitting, _) = by_class(80, 1);
        let (held, rows) = by_class(40, 4);
        let core = solve_head(&fitting, &held, 1).unwrap();
        assert!(core.held > 0.99, "{}", core.held);
        assert_eq!(core.a.len(), 2);
        assert_eq!(core.w_x.len(), 4);
        assert_eq!(core.w_core.len(), 2 * 2);
        // x and the core both reach x₀, and the rows' two axes are drawn
        // together, so the ridge spreads the map between them: each token's
        // correction lands within a fifth of the row's size of its own.
        for (x, c) in rows {
            let delta = core.correction(&x, c);
            let want = if c == 0 { 1.5 * x[0] } else { 0.5 * x[0] };
            let size = x[0].abs().max(x[1].abs()).max(1.0);
            assert!(
                (delta[0] - want).abs() <= 0.2 * size && delta[1].abs() < 0.05,
                "class {c} x {x:?}: {delta:?}"
            );
        }
    }

    /// **The class core reads `x` and the cores, never the class one-hots.**
    #[test]
    fn the_columns_skip_the_one_hots() {
        let layout = Layout {
            d: 2,
            r: 1,
            classes: 2,
        };
        // [x0 x1 | e0 e1 | core0 core1]
        assert_eq!(columns(&layout), vec![0, 1, 4, 5]);
    }

    /// **No rows is no fit.**
    #[test]
    fn no_rows_is_no_fit() {
        let empty = ClassStats::new(2, 2);
        let (some, _) = by_class(6, 0);
        assert!(solve_head(&empty, &some, 1).is_err());
        assert!(solve_head(&some, &empty, 1).is_err());
    }

    /// **Heads weigh by their energy**: ½ on 1 and 1 on 3 is 1 − ½/4.
    #[test]
    fn heads_weigh_by_energy() {
        let head = |held, held_energy| HeadCore {
            layout: Layout {
                d: 1,
                r: 1,
                classes: 1,
            },
            a: vec![],
            w_x: vec![],
            w_core: vec![],
            ridge: 0.0,
            held,
            held_energy,
        };
        let (a, b) = (head(0.5, 1.0), head(1.0, 3.0));
        assert_eq!(weighed_share(&[&a, &b]), 0.875);
        assert_eq!(weighed_share(&[]), 0.0);
    }
}
