//! The cascaded matmul: a section's first-KV-layer K corrected by a low-rank
//! bilinear map of what a reader holds without a forward, the sections placed
//! before it corrected first and read corrected — the placed flags as a
//! running state (`docs/kv_placed_unmask.md` §6.5, §11).
//!
//! At the first KV layer a row's error is the gap between the recurrent
//! state the slot's prefix leaves at its section's start and the one its seal
//! prefix left, carried to the row through the section's own tokens
//! (`docs/kv_placed_unmask_theory.md` Theorem 2): a product of a section's
//! term and a row's. So each section is given a context vector, per head —
//!
//! - the corrected tail of the placed section before it (its last
//!   [`CASCADE_TAIL`] rows' mean),
//! - how far that tail was corrected (its mean correction),
//! - its own first rows as stored, which its seal prefix's state wrote,
//! - the corrected tail of the section before that,
//!
//! — compressed to its top [`CASCADE_RANK`] directions over the fitting
//! sections ([`CascadeBasis`]), and a row's correction in the flat dims is a
//! ridge-fitted linear map of `[row, 1] ⊗ [1, context directions]`, per head
//! and depth band. Fitted with the reference's tails in place of the
//! corrected ones; read in prompt order, each section's tails the map's own.

use super::depth::{map_band, MAP_BANDS};
use super::draw_rows::{tail_mean, DrawRows};
use crate::reading_adapter::linalg::symmetric_eigen;
use crate::reading_adapter::normal_eq::Gram;

/// Rows of a section's end, and of its start, a context vector averages.
pub const CASCADE_TAIL: usize = 64;

/// Context directions a map multiplies a row by.
pub const CASCADE_RANK: usize = 8;

/// One section's context vector for one head: `[prev tail, prev shift, own
/// head, the tail before]`, each of `d`.
fn context(prev_tail: &[f32], prev_shift: &[f32], own_head: &[f32], back: &[f32]) -> Vec<f32> {
    let mut v = Vec::with_capacity(4 * prev_tail.len());
    v.extend_from_slice(prev_tail);
    v.extend_from_slice(prev_shift);
    v.extend_from_slice(own_head);
    v.extend_from_slice(back);
    v
}

/// The mean of the first `n` rows of `rows` (`[row·d]`), or of all when fewer.
fn head_mean(rows: &[f32], d: usize, n: usize) -> Vec<f32> {
    let take = (rows.len() / d.max(1)).min(n);
    tail_mean(&rows[..take * d], d, usize::MAX)
}

/// Every corrected section's context vector of a draw, per section, per head,
/// the corrected rows of section `i` head `h` read from `corrected(i, h)`.
pub fn contexts<'a>(
    draw: &'a DrawRows,
    corrected: impl Fn(usize, usize) -> &'a [f32],
) -> Vec<Vec<Vec<f32>>> {
    let d = draw.head_dim;
    let zero = vec![0.0f32; d];
    (0..draw.sections.len())
        .map(|i| {
            (0..draw.n_kv_head)
                .map(|h| context_of(draw, i, h, &corrected, &zero))
                .collect()
        })
        .collect()
}

/// Section `i`'s context for head `h`. The first corrected section's
/// predecessor is the prompt's first placed section, read as stored — it was
/// sealed behind what it is read behind — and corrected by nothing.
fn context_of<'a>(
    draw: &'a DrawRows,
    i: usize,
    h: usize,
    corrected: &impl Fn(usize, usize) -> &'a [f32],
    zero: &[f32],
) -> Vec<f32> {
    let d = draw.head_dim;
    let s = &draw.sections[i];
    let own = head_mean(&s.stored[h], d, CASCADE_TAIL);
    if i == 0 {
        return context(&s.prev_tail[h], zero, &own, zero);
    }
    let p = &draw.sections[i - 1];
    let fixed = corrected(i - 1, h);
    let tail = tail_mean(fixed, d, CASCADE_TAIL);
    let shift: Vec<f32> = tail
        .iter()
        .zip(tail_mean(&p.stored[h], d, CASCADE_TAIL))
        .map(|(a, b)| a - b)
        .collect();
    let back = if i == 1 {
        p.prev_tail[h].clone()
    } else {
        tail_mean(corrected(i - 2, h), d, CASCADE_TAIL)
    };
    context(&tail, &shift, &own, &back)
}

/// Each head's top directions of the context vectors, about their mean.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeBasis {
    rank: usize,
    /// Per head, the mean context.
    mean: Vec<Vec<f64>>,
    /// Per head, `rank` unit directions of the context's width.
    dirs: Vec<Vec<Vec<f64>>>,
}

impl CascadeBasis {
    /// The top `rank` directions of `vectors` (per section, per head) about
    /// their mean, found from the sections' Gram so the solve is the
    /// sections' count wide, not the context's.
    pub fn fit(vectors: &[Vec<Vec<f32>>], n_kv_head: usize, rank: usize) -> anyhow::Result<Self> {
        let n = vectors.len();
        anyhow::ensure!(n > rank, "{n} sections for {rank} context directions");
        let width = vectors[0][0].len();
        let mut mean = Vec::with_capacity(n_kv_head);
        let mut dirs = Vec::with_capacity(n_kv_head);
        for h in 0..n_kv_head {
            let mut mu = vec![0.0f64; width];
            for v in vectors {
                for (m, x) in mu.iter_mut().zip(&v[h]) {
                    *m += f64::from(*x) / n as f64;
                }
            }
            let centred: Vec<Vec<f64>> = vectors
                .iter()
                .map(|v| {
                    v[h].iter()
                        .zip(&mu)
                        .map(|(x, m)| f64::from(*x) - m)
                        .collect()
                })
                .collect();
            let mut gram = vec![0.0f64; n * n];
            for a in 0..n {
                for b in a..n {
                    let g: f64 = centred[a].iter().zip(&centred[b]).map(|(x, y)| x * y).sum();
                    gram[a * n + b] = g;
                    gram[b * n + a] = g;
                }
            }
            let (values, vecs) = symmetric_eigen(&gram, n);
            let mut head_dirs = Vec::with_capacity(rank);
            for k in 0..rank {
                let mut u = vec![0.0f64; width];
                for (a, c) in centred.iter().enumerate() {
                    let w = vecs[a * n + k];
                    for (ui, ci) in u.iter_mut().zip(c) {
                        *ui += w * ci;
                    }
                }
                let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
                if values[k] > 0.0 && norm > 0.0 {
                    u.iter_mut().for_each(|x| *x /= norm);
                } else {
                    u.iter_mut().for_each(|x| *x = 0.0);
                }
                head_dirs.push(u);
            }
            mean.push(mu);
            dirs.push(head_dirs);
        }
        Ok(Self { rank, mean, dirs })
    }

    /// `[1, the context's coordinates on each direction]` for head `h`.
    pub fn project(&self, h: usize, v: &[f32]) -> Vec<f32> {
        let mut q = Vec::with_capacity(self.rank + 1);
        q.push(1.0);
        for u in &self.dirs[h] {
            let c: f64 = v
                .iter()
                .zip(&self.mean[h])
                .zip(u)
                .map(|((x, m), ui)| (f64::from(*x) - m) * ui)
                .sum();
            q.push(c as f32);
        }
        q
    }
}

/// `[row, 1] ⊗ q`, appended to `out`: entry `a·|q| + b` is `x_a·q_b`.
fn product(row: &[f32], q: &[f32], out: &mut Vec<f32>) {
    for x in row.iter().chain([&1.0f32]) {
        out.extend(q.iter().map(|c| x * c));
    }
}

/// The sums a cascaded map is solved from: one [`Gram`] per head and band.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeFit {
    basis: CascadeBasis,
    n_kv_head: usize,
    d: usize,
    flat: Vec<usize>,
    grams: Vec<Gram>,
}

/// A solved cascaded map.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeMap {
    pub lambda: f64,
    basis: CascadeBasis,
    d: usize,
    flat: Vec<usize>,
    w: Vec<Vec<f64>>,
}

impl CascadeFit {
    pub fn new(basis: CascadeBasis, n_kv_head: usize, d: usize, flat: &[bool]) -> Self {
        let flat: Vec<usize> = (0..d).filter(|&i| flat[i]).collect();
        let p = (d + 1) * (basis.rank + 1);
        let grams = (0..n_kv_head * MAP_BANDS)
            .map(|_| Gram::new(p, flat.len()))
            .collect();
        Self {
            basis,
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

    /// Sum a draw's rows, each section's context read from the reference's
    /// tails — what the cascade reads once its own corrections are right.
    pub fn add(&mut self, draw: &DrawRows) -> anyhow::Result<()> {
        anyhow::ensure!(
            draw.n_kv_head == self.n_kv_head && draw.head_dim == self.d,
            "a draw of another shape"
        );
        let ctx = contexts(draw, |i, h| &draw.sections[i].fresh[h]);
        let d = self.d;
        for (s, c) in draw.sections.iter().zip(&ctx) {
            for (h, ch) in c.iter().enumerate().take(self.n_kv_head) {
                let q = self.basis.project(h, ch);
                let mut z: Vec<Vec<f32>> = vec![Vec::new(); MAP_BANDS];
                let mut y: Vec<Vec<f32>> = vec![Vec::new(); MAP_BANDS];
                for r in 0..s.rows {
                    let b = map_band(r);
                    let stored = &s.stored[h][r * d..(r + 1) * d];
                    let fresh = &s.fresh[h][r * d..(r + 1) * d];
                    product(stored, &q, &mut z[b]);
                    y[b].extend(self.flat.iter().map(|&i| fresh[i] - stored[i]));
                }
                for b in 0..MAP_BANDS {
                    self.grams[h * MAP_BANDS + b].add(&z[b], &y[b])?;
                }
            }
        }
        Ok(())
    }

    /// Add another fit's sums, over the same basis, to these.
    pub fn merge(&mut self, other: &CascadeFit) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.basis == other.basis && self.grams.len() == other.grams.len(),
            "fits over different bases"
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

    /// The map solved from these sums at ridge `lambda`.
    pub fn solve(&self, lambda: f64) -> anyhow::Result<CascadeMap> {
        let p = (self.d + 1) * (self.basis.rank + 1);
        let cols: Vec<usize> = (0..p).collect();
        let w = self
            .grams
            .iter()
            .map(|g| {
                if g.rows == 0 {
                    Ok(vec![0.0; p * self.flat.len()])
                } else {
                    g.solve(&cols, lambda)
                }
            })
            .collect::<anyhow::Result<_>>()?;
        Ok(CascadeMap {
            lambda,
            basis: self.basis.clone(),
            d: self.d,
            flat: self.flat.clone(),
            w,
        })
    }

    /// The share of these rows' displacement energy `map` removes, read with
    /// the reference's tails.
    pub fn explained(&self, map: &CascadeMap) -> f64 {
        let p = (self.d + 1) * (self.basis.rank + 1);
        let cols: Vec<usize> = (0..p).collect();
        let (mut res, mut total) = (0.0, 0.0);
        for (g, w) in self.grams.iter().zip(&map.w) {
            if g.rows == 0 || g.y_sq <= 0.0 {
                continue;
            }
            res += g.y_sq * (1.0 - g.explained(&cols, w));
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
pub fn choose_cascade_lambda(
    train: &CascadeFit,
    val: &CascadeFit,
    grid: &[f64],
) -> anyhow::Result<(f64, f64)> {
    let mut best: Option<(f64, f64)> = None;
    for &lambda in grid {
        let share = val.explained(&train.solve(lambda)?);
        if best.is_none_or(|(_, b)| share > b) {
            best = Some((lambda, share));
        }
    }
    best.ok_or_else(|| anyhow::anyhow!("no ridge to choose from"))
}

impl CascadeMap {
    /// Every corrected section of `draw` corrected in prompt order, each read
    /// against the corrections before it: per section, per head `[row·d]`.
    pub fn predict(&self, draw: &DrawRows) -> Vec<Vec<Vec<f32>>> {
        let (d, nf) = (self.d, self.flat.len());
        let zero = vec![0.0f32; d];
        let mut out: Vec<Vec<Vec<f32>>> = Vec::with_capacity(draw.sections.len());
        for (i, s) in draw.sections.iter().enumerate() {
            let rows: Vec<Vec<f32>> = (0..draw.n_kv_head)
                .map(|h| {
                    let c = context_of(
                        draw,
                        i,
                        h,
                        &|j: usize, k: usize| out[j][k].as_slice(),
                        &zero,
                    );
                    let q = self.basis.project(h, &c);
                    let mut fixed = s.stored[h].clone();
                    let mut z = Vec::with_capacity((d + 1) * q.len());
                    for r in 0..s.rows {
                        z.clear();
                        product(&s.stored[h][r * d..(r + 1) * d], &q, &mut z);
                        let w = &self.w[h * MAP_BANDS + map_band(r)];
                        for (k, &dim) in self.flat.iter().enumerate() {
                            let mut y = 0.0f64;
                            for (j, zj) in z.iter().enumerate() {
                                y += f64::from(*zj) * w[j * nf + k];
                            }
                            fixed[r * d + dim] += y as f32;
                        }
                    }
                    fixed
                })
                .collect();
            out.push(rows);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reading_adapter::runoff::draw_rows::SectionRows;

    /// **`[row, 1] ⊗ q` lays the row's entries by `q`'s**: (2, 3) by (1, 5)
    /// is 2, 10, 3, 15, 1, 5.
    #[test]
    fn the_product_lays_the_row_by_the_context() {
        let mut z = Vec::new();
        product(&[2.0, 3.0], &[1.0, 5.0], &mut z);
        assert_eq!(z, vec![2.0, 10.0, 3.0, 15.0, 1.0, 5.0]);
    }

    /// **A basis finds the direction the contexts vary along**: contexts
    /// (t, 2t) for t = −1, 0, 1, 2 lie on (1, 2)/√5 about (0.5, 1).
    #[test]
    fn a_basis_finds_the_direction_contexts_vary_along() {
        let vectors: Vec<Vec<Vec<f32>>> = [-1.0f32, 0.0, 1.0, 2.0]
            .iter()
            .map(|&t| vec![vec![t, 2.0 * t]])
            .collect();
        let b = CascadeBasis::fit(&vectors, 1, 1).unwrap();
        let u = &b.dirs[0][0];
        let s = 5f64.sqrt();
        assert!((u[0].abs() - 1.0 / s).abs() < 1e-9 && (u[1].abs() - 2.0 / s).abs() < 1e-9);
        assert!((b.mean[0][0] - 0.5).abs() < 1e-12 && (b.mean[0][1] - 1.0).abs() < 1e-12);
        // (2.5, 5) sits √5·2 along it from the mean, signed as the direction.
        let q = b.project(0, &[2.5, 5.0]);
        assert_eq!(q[0], 1.0);
        assert!((q[1].abs() - 2.0 * s as f32).abs() < 1e-5);
    }

    /// One head of dim 1, flat; `n` sections of 20 rows, the first placed
    /// section's tail `t0`. A section's reference is its stored row `x` plus
    /// `0.1·x·P`, where `P` is the mean reference row of the section before
    /// (`t0` for the first) — a row's term times a section's, the section's
    /// read off the corrected rows before it.
    fn draw(t0: f32, n: usize) -> DrawRows {
        let mut sections = Vec::new();
        let mut prev = t0;
        for i in 0..n {
            let stored: Vec<f32> = (0..20).map(|r| 1.0 + ((r * 7 + i) % 5) as f32).collect();
            let fresh: Vec<f32> = stored.iter().map(|x| x + 0.1 * x * prev).collect();
            prev = fresh.iter().sum::<f32>() / 20.0;
            sections.push(SectionRows {
                start: i * 20,
                rows: 20,
                stored: vec![stored],
                fresh: vec![fresh],
                prev_tail: vec![vec![t0]],
                own: vec![vec![0.0]],
            });
        }
        DrawRows {
            n_kv_head: 1,
            head_dim: 1,
            flat: vec![true],
            prompt: Vec::new(),
            sections,
        }
    }

    /// **The cascade reads each section against the corrections before it**:
    /// fitted on reference tails over every context direction, the map
    /// reproduces the reference read in prompt order — each section's context
    /// the map's own corrections — on a draw it never saw.
    #[test]
    fn the_cascade_reads_each_section_against_the_ones_before() {
        let fits = [draw(0.5, 4), draw(-1.0, 4), draw(2.0, 4)];
        let vectors: Vec<Vec<Vec<f32>>> = fits
            .iter()
            .flat_map(|d| contexts(d, |i, h| &d.sections[i].fresh[h]))
            .collect();
        let basis = CascadeBasis::fit(&vectors, 1, 4).unwrap();
        let mut fit = CascadeFit::new(basis, 1, 1, &[true]);
        for d in &fits {
            fit.add(d).unwrap();
        }
        assert_eq!(fit.rows(), 240);
        // The synthetic contexts are collinear in places; a ridge above
        // rounding keeps the solve positive definite.
        let map = fit.solve(1e-6).unwrap();
        assert!(fit.explained(&map) > 0.999, "{}", fit.explained(&map));
        let held = draw(1.3, 3);
        let got = map.predict(&held);
        for (g, s) in got.iter().zip(&held.sections) {
            for (a, b) in g[0].iter().zip(&s.fresh[0]) {
                assert!((a - b).abs() < 1e-2, "{a} {b}");
            }
        }
    }
}
