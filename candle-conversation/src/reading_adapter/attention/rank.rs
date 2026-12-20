//! How many directions a section's displacement spans
//! (`docs/kv_reading_adapter.md` §5.4).
//!
//! A section's rows displace by `δ_row = k_sealed − k_fresh`. Their mean is
//! the offset every row shares; about it, the per-row part may lie in a few
//! directions the section's context chose, or spread over every dim. For each
//! section this measures the share of `Σ|δ|²` the mean and its top `r`
//! directions hold — the directions the section's own rows give — and the
//! share they hold of a section's later rows when they are taken from its
//! first [`FIT_ROWS`] alone: what a reader that recomputed a section's first
//! rows fresh would learn of the rest.

use super::tally::Tally;
use crate::reading_adapter::linalg::symmetric_eigen;

/// The direction counts measured.
pub const RANKS: [usize; 6] = [1, 2, 4, 8, 16, 32];

/// Rows a section's directions are fitted on, for the later rows' share.
pub const FIT_ROWS: usize = 32;

/// The mean of `rows` (each `d` wide).
fn mean(rows: &[Vec<f64>], d: usize) -> Vec<f64> {
    let n = rows.len().max(1) as f64;
    let mut m = vec![0.0; d];
    for r in rows {
        for (a, x) in m.iter_mut().zip(r) {
            *a += x / n;
        }
    }
    m
}

/// The top `k` directions of `rows` about `centre`, unit columns, largest
/// first — through the smaller of the `d × d` scatter and the `n × n` Gram.
pub fn directions(rows: &[Vec<f64>], centre: &[f64], d: usize, k: usize) -> Vec<Vec<f64>> {
    let n = rows.len();
    let res: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| r.iter().zip(centre).map(|(x, c)| x - c).collect())
        .collect();
    let mut out = Vec::new();
    if n <= d {
        let mut g = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                let dot: f64 = res[i].iter().zip(&res[j]).map(|(a, b)| a * b).sum();
                g[i * n + j] = dot;
                g[j * n + i] = dot;
            }
        }
        let (vals, vecs) = symmetric_eigen(&g, n);
        for (c, &lam) in vals.iter().enumerate().take(k) {
            if lam <= 1e-12 {
                break;
            }
            let mut u = vec![0.0; d];
            for (i, r) in res.iter().enumerate() {
                let w = vecs[i * n + c];
                for (a, x) in u.iter_mut().zip(r) {
                    *a += w * x;
                }
            }
            let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            out.push(u.into_iter().map(|x| x / norm).collect());
        }
    } else {
        let mut s = vec![0.0; d * d];
        for r in &res {
            for i in 0..d {
                for j in 0..d {
                    s[i * d + j] += r[i] * r[j];
                }
            }
        }
        let (vals, vecs) = symmetric_eigen(&s, d);
        for (c, &lam) in vals.iter().enumerate().take(k) {
            if lam <= 1e-12 {
                break;
            }
            out.push((0..d).map(|i| vecs[i * d + c]).collect());
        }
    }
    out
}

/// The energy of `rows` the offset `centre` and the directions `dirs` hold:
/// `Σ|δ|² − Σ|δ − centre − P(δ − centre)|²`, `P` the projection on `dirs`.
fn held(rows: &[Vec<f64>], centre: &[f64], dirs: &[Vec<f64>]) -> f64 {
    rows.iter()
        .map(|r| {
            let total: f64 = r.iter().map(|x| x * x).sum();
            let mut res: Vec<f64> = r.iter().zip(centre).map(|(x, c)| x - c).collect();
            for u in dirs {
                let c: f64 = res.iter().zip(u).map(|(a, b)| a * b).sum();
                for (a, b) in res.iter_mut().zip(u) {
                    *a -= c * b;
                }
            }
            total - res.iter().map(|x| x * x).sum::<f64>()
        })
        .sum()
}

/// Tally one section's displacement `rows` under `tag`: its energy, what the
/// offset and the top `r` directions of its own rows hold, and — a section of
/// more than twice [`FIT_ROWS`] — what the offset and directions of its first
/// rows hold of the rest. Each is a sum a section adds, so the means over
/// sections divide to the share over every section's energy.
pub fn section_rank(rows: &[Vec<f64>], d: usize, tag: &str, t: &mut Tally) {
    if rows.len() < 2 {
        return;
    }
    let total: f64 = rows.iter().flat_map(|r| r.iter().map(|x| x * x)).sum();
    let m = mean(rows, d);
    let top = RANKS[RANKS.len() - 1];
    let dirs = directions(rows, &m, d, top);
    t.add(&format!("rank.{tag}.total"), total);
    t.add(&format!("rank.{tag}.r0"), held(rows, &m, &[]));
    for r in RANKS {
        t.add(
            &format!("rank.{tag}.r{r}"),
            held(rows, &m, &dirs[..r.min(dirs.len())]),
        );
    }
    if rows.len() > 2 * FIT_ROWS {
        let (head, rest) = rows.split_at(FIT_ROWS);
        let hm = mean(head, d);
        let hd = directions(head, &hm, d, top);
        let rest_total: f64 = rest.iter().flat_map(|r| r.iter().map(|x| x * x)).sum();
        t.add(&format!("rank.{tag}.rest.total"), rest_total);
        t.add(&format!("rank.{tag}.rest.r0"), held(rest, &hm, &[]));
        for r in RANKS {
            t.add(
                &format!("rank.{tag}.rest.r{r}"),
                held(rest, &hm, &hd[..r.min(hd.len())]),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A displacement of one direction about its offset is held whole by
    /// one direction**: rows (1 + a, 1) for a = −1, 0, 1 in 2 dims; the
    /// offset (1, 1) holds 6 of the energy 8, one direction the other 2.
    #[test]
    fn one_direction_holds_a_one_direction_displacement() {
        let rows = vec![vec![0.0, 1.0], vec![1.0, 1.0], vec![2.0, 1.0]];
        let mut t = Tally::default();
        section_rank(&rows, 2, "k", &mut t);
        let close = |name: &str, want: f64| {
            let got = t.mean(name).unwrap();
            assert!((got - want).abs() < 1e-9, "{name}: {got} against {want}");
        };
        close("rank.k.total", 8.0);
        close("rank.k.r0", 6.0);
        close("rank.k.r1", 8.0);
        close("rank.k.r32", 8.0);
        // Three rows hold no later rows to test on.
        assert_eq!(t.mean("rank.k.rest.total"), None);
    }

    /// **The first rows' directions are scored on the later rows**: 80 rows
    /// along one axis about an offset of (0, 2), each the next of a cycle of
    /// −1, 0, 1; the first 32's offset and direction hold all of the rest.
    #[test]
    fn the_first_rows_directions_hold_the_rest() {
        let rows: Vec<Vec<f64>> = (0..80).map(|i| vec![(i % 3) as f64 - 1.0, 2.0]).collect();
        let mut t = Tally::default();
        section_rank(&rows, 2, "v", &mut t);
        let total = t.mean("rank.v.rest.total").unwrap();
        let r1 = t.mean("rank.v.rest.r1").unwrap();
        assert!((r1 - total).abs() < 1e-9);
        // The offset alone leaves the cycle along the first axis.
        assert!(t.mean("rank.v.rest.r0").unwrap() < total);
    }

    /// **The Gram route and the scatter route find the same direction**:
    /// three rows in 2 dims go through the scatter, two through the Gram.
    #[test]
    fn both_routes_find_the_same_direction() {
        let rows = vec![vec![3.0, 4.0], vec![-3.0, -4.0]];
        let a = directions(&rows, &[0.0, 0.0], 2, 1);
        let rows3 = vec![vec![3.0, 4.0], vec![-3.0, -4.0], vec![0.0, 0.0]];
        let b = directions(&rows3, &[0.0, 0.0], 2, 1);
        let same = |u: &[f64], w: &[f64]| (u[0] * w[0] + u[1] * w[1]).abs();
        assert!((same(&a[0], &[0.6, 0.8]) - 1.0).abs() < 1e-9);
        assert!((same(&b[0], &[0.6, 0.8]) - 1.0).abs() < 1e-9);
    }
}
