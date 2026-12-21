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
//! - the prefix further back: every earlier section's corrected tail, each
//!   one a section further back weighted by another [`CascadeConfig::decay`],
//!
//! compressed to its top [`CascadeConfig::rank`] directions over the fitting
//! sections ([`CascadeBasis`]). A row's correction in the flat dims is a
//! ridge-fitted linear map, per head and depth band, of `[row, 1] ⊗ [1,
//! context directions]` and, beside it, the row's extras: the decayed mean
//! of the stored rows before it in its section ([`CascadeConfig::intra`]) —
//! the section's own tokens, through which the state gap travels — and the
//! row's stored V at the first KV layer and its stored K at the second.
//! Fitted with the reference's rows in place of the corrected ones; read in
//! prompt order, each section's context the map's own corrections.

use candle::{Device, Tensor};
use rayon::prelude::*;

use super::collect::SectionAux;
use super::draw_rows::{tail_mean, DrawRows};
use super::gram::Gram;
use super::linalg::symmetric_eigen;

/// Rows of a section's end, and of its start, a context vector averages.
const CASCADE_TAIL: usize = 64;

/// The resolution a cascaded map reads its inputs at.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeConfig {
    /// Context directions.
    pub rank: usize,
    /// Upper bounds of the depth bands it keeps a map per; the last band is
    /// every row past the last bound.
    pub bounds: Vec<usize>,
    /// The weight of the corrected tail `k` sections further back in a
    /// section's context, `decayᵏ`, the weights normalised.
    pub decay: f32,
    /// The decay of the running mean of the stored rows before a row in its
    /// section.
    pub intra: f32,
}

impl CascadeConfig {
    fn bands(&self) -> usize {
        self.bounds.len() + 1
    }

    fn band(&self, row: usize) -> usize {
        self.bounds
            .iter()
            .position(|&b| row < b)
            .unwrap_or(self.bounds.len())
    }

    /// The row's extras' width, of a head of `d`: its running mean, its V
    /// and its next layer's K.
    fn extra(&self, d: usize) -> usize {
        3 * d
    }

    /// A row's feature width, of a head of `d`.
    fn width(&self, d: usize) -> usize {
        (d + 1) * (self.rank + 1) + self.extra(d)
    }
}

/// The mean of the first `n` rows of `rows` (`[row·d]`), or of all when fewer.
fn head_mean(rows: &[f32], d: usize, n: usize) -> Vec<f32> {
    let take = (rows.len() / d.max(1)).min(n);
    tail_mean(&rows[..take * d], d, usize::MAX)
}

/// Every corrected section's rows of a draw, as a cascade corrected them:
/// per section, per head `[row·d]`.
pub type CorrectedRows = Vec<Vec<Vec<f32>>>;

/// The rows a section's context reads as the earlier sections' corrected
/// ones.
#[derive(Debug, Clone, Copy)]
enum Source<'a> {
    /// The draw's reference rows: what a fit reads.
    Reference(&'a DrawRows),
    /// The cascade's own corrections so far: what a prediction reads.
    Rows(&'a [Vec<Vec<f32>>]),
}

impl<'a> Source<'a> {
    /// Section `i`'s rows at head `h`.
    fn get(self, i: usize, h: usize) -> &'a [f32] {
        match self {
            Source::Reference(d) => &d.sections[i].fresh[h],
            Source::Rows(r) => &r[i][h],
        }
    }
}

/// Section `i`'s context for head `h` under `cfg`, the earlier sections'
/// corrected rows read from `rows`. The first corrected section's
/// predecessor is the prompt's first placed section, read as stored — it was
/// sealed behind what it is read behind — and corrected by nothing.
fn context_of(
    cfg: &CascadeConfig,
    draw: &DrawRows,
    i: usize,
    h: usize,
    rows: Source<'_>,
) -> Vec<f32> {
    let d = draw.head_dim;
    let s = &draw.sections[i];
    let own = head_mean(&s.stored[h], d, CASCADE_TAIL);
    let (tail, shift) = if i == 0 {
        (s.prev_tail[h].clone(), vec![0.0f32; d])
    } else {
        let p = &draw.sections[i - 1];
        let tail = tail_mean(rows.get(i - 1, h), d, CASCADE_TAIL);
        let shift = tail
            .iter()
            .zip(tail_mean(&p.stored[h], d, CASCADE_TAIL))
            .map(|(a, b)| a - b)
            .collect();
        (tail, shift)
    };
    // The first placed section's tail stands `i` sections back.
    let g = f64::from(cfg.decay);
    let mut acc = vec![0.0f64; d];
    let mut weight = 0.0f64;
    let mut add = |v: &[f32], w: f64| {
        for (a, x) in acc.iter_mut().zip(v) {
            *a += w * f64::from(*x);
        }
        weight += w;
    };
    add(&draw.sections[0].prev_tail[h], g.powi(i as i32));
    for j in 0..i {
        add(
            &tail_mean(rows.get(j, h), d, CASCADE_TAIL),
            g.powi((i - 1 - j) as i32),
        );
    }
    let mut v = Vec::with_capacity(4 * d);
    v.extend_from_slice(&tail);
    v.extend_from_slice(&shift);
    v.extend_from_slice(&own);
    v.extend(acc.into_iter().map(|a| (a / weight.max(1e-12)) as f32));
    v
}

/// The contexts a fit reads, per section, per head: the reference's rows in
/// place of the earlier sections' corrected ones.
pub fn reference_contexts(cfg: &CascadeConfig, draw: &DrawRows) -> Vec<Vec<Vec<f32>>> {
    (0..draw.sections.len())
        .map(|i| {
            (0..draw.n_kv_head)
                .map(|h| context_of(cfg, draw, i, h, Source::Reference(draw)))
                .collect()
        })
        .collect()
}

/// Each head's top directions of the context vectors, about their mean.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeBasis {
    pub(super) rank: usize,
    /// Per head, the mean context.
    pub(super) mean: Vec<Vec<f64>>,
    /// Per head, `rank` unit directions of the context's width.
    pub(super) dirs: Vec<Vec<Vec<f64>>>,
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

/// One row's features, appended to `out`: `[row, 1] ⊗ q` — entry `a·|q| + b`
/// is `x_a·q_b` — then the extras.
fn features(row: &[f32], q: &[f32], extras: &[&[f32]], out: &mut Vec<f32>) {
    for x in row.iter().chain([&1.0f32]) {
        out.extend(q.iter().map(|c| x * c));
    }
    for e in extras {
        out.extend_from_slice(e);
    }
}

/// The decayed means of each row's predecessors in its section
/// (`[row·d]`, the first row's zero): `e₀ = 0`, `eₜ = γ·eₜ₋₁ + (1 − γ)·xₜ₋₁`.
fn running_means(rows: &[f32], d: usize, g: f32) -> Vec<f32> {
    let n = rows.len() / d.max(1);
    let mut out = vec![0.0f32; n * d];
    for t in 1..n {
        for k in 0..d {
            out[t * d + k] = g * out[(t - 1) * d + k] + (1.0 - g) * rows[(t - 1) * d + k];
        }
    }
    out
}

/// One section's per-row extras for head `h`: the running mean of its stored
/// rows, its V and its next layer's K.
struct Extras<'a> {
    intra: Vec<f32>,
    v0: &'a [f32],
    k1: &'a [f32],
}

impl<'a> Extras<'a> {
    /// Section `i`'s extras of `aux`, its stored rows `stored`.
    fn of(
        cfg: &CascadeConfig,
        stored: &[f32],
        aux: &'a [SectionAux],
        i: usize,
        h: usize,
        d: usize,
    ) -> anyhow::Result<Self> {
        let a = aux
            .get(i)
            .ok_or_else(|| anyhow::anyhow!("section {i}'s V and next-layer K are not given"))?;
        let (v0, k1) = (&a.v0[h], &a.k1[h]);
        anyhow::ensure!(
            v0.len() == stored.len() && k1.len() == stored.len(),
            "section {i}'s V and next-layer K do not match its rows"
        );
        Ok(Self {
            intra: running_means(stored, d, cfg.intra),
            v0,
            k1,
        })
    }

    fn row(&self, r: usize, d: usize) -> [&[f32]; 3] {
        let at = r * d..(r + 1) * d;
        [&self.intra[at.clone()], &self.v0[at.clone()], &self.k1[at]]
    }
}

/// The sums a cascaded map is solved from: one [`Gram`] per head and band.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeFit {
    cfg: CascadeConfig,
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
    pub(super) cfg: CascadeConfig,
    pub(super) basis: CascadeBasis,
    pub(super) d: usize,
    pub(super) flat: Vec<usize>,
    /// Per head and band, `width × flat` weights, row-major.
    pub(super) w: Vec<Vec<f64>>,
}

impl CascadeMap {
    /// The inputs it reads.
    pub fn config(&self) -> &CascadeConfig {
        &self.cfg
    }

    /// The width of a head it corrects.
    pub fn head_dim(&self) -> usize {
        self.d
    }

    /// The heads it corrects.
    pub fn n_kv_head(&self) -> usize {
        self.basis.mean.len()
    }
}

impl CascadeFit {
    pub fn new(
        cfg: CascadeConfig,
        basis: CascadeBasis,
        n_kv_head: usize,
        d: usize,
        flat: &[bool],
    ) -> Self {
        let flat: Vec<usize> = (0..d).filter(|&i| flat[i]).collect();
        let p = cfg.width(d);
        let grams = (0..n_kv_head * cfg.bands())
            .map(|_| Gram::new(p, flat.len()))
            .collect();
        Self {
            cfg,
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

    /// Sum every `stride`-th row of a draw, each section's context read from
    /// the reference's rows — what the cascade reads once its own corrections
    /// are right. `aux` is the draw's per-section V and next-layer K.
    pub fn add(
        &mut self,
        draw: &DrawRows,
        aux: &[SectionAux],
        stride: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            draw.n_kv_head == self.n_kv_head && draw.head_dim == self.d,
            "a draw of another shape"
        );
        let ctx = reference_contexts(&self.cfg, draw);
        let (d, bands) = (self.d, self.cfg.bands());
        // A head's rows of every section, per band, summed in one product a
        // band: the sums are the fit's cost, and folding each section's in
        // apart costs a pass over every band's sums a section.
        for h in 0..self.n_kv_head {
            let mut z: Vec<Vec<f32>> = vec![Vec::new(); bands];
            let mut y: Vec<Vec<f32>> = vec![Vec::new(); bands];
            for (i, (s, c)) in draw.sections.iter().zip(&ctx).enumerate() {
                let q = self.basis.project(h, &c[h]);
                let extras = Extras::of(&self.cfg, &s.stored[h], aux, i, h, d)?;
                for r in (0..s.rows).step_by(stride.max(1)) {
                    let b = self.cfg.band(r);
                    let stored = &s.stored[h][r * d..(r + 1) * d];
                    let fresh = &s.fresh[h][r * d..(r + 1) * d];
                    features(stored, &q, &extras.row(r, d), &mut z[b]);
                    y[b].extend(self.flat.iter().map(|&k| fresh[k] - stored[k]));
                }
            }
            for b in 0..bands {
                self.grams[h * bands + b].add(&z[b], &y[b])?;
            }
        }
        Ok(())
    }

    /// Add another fit's sums, over the same basis, to these.
    pub fn merge(&mut self, other: &CascadeFit) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.basis == other.basis && self.cfg == other.cfg,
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

    /// The map solved from these sums at ridge `lambda`, each head and band's
    /// solve on a thread of its own.
    pub fn solve(&self, lambda: f64) -> anyhow::Result<CascadeMap> {
        let p = self.cfg.width(self.d);
        let cols: Vec<usize> = (0..p).collect();
        let w = self
            .grams
            .par_iter()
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
            cfg: self.cfg.clone(),
            basis: self.basis.clone(),
            d: self.d,
            flat: self.flat.clone(),
            w,
        })
    }

    /// The share of these rows' displacement energy `map` removes, read with
    /// the reference's rows.
    pub fn explained(&self, map: &CascadeMap) -> f64 {
        let cols: Vec<usize> = (0..self.cfg.width(self.d)).collect();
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

/// One head and band's weights on a device: the bilinear part `(d + 1,
/// rank + 1, flat)` — row `a`, context coordinate `b` — and the extras'
/// `(extra, flat)`.
struct DeviceWeights {
    bilinear: Tensor,
    extras: Tensor,
}

impl CascadeMap {
    /// The map's weights on `device`, per head and band.
    fn weights_on(&self, device: &Device) -> anyhow::Result<Vec<DeviceWeights>> {
        let (d, nf, r1) = (self.d, self.flat.len(), self.cfg.rank + 1);
        let bil = (d + 1) * r1 * nf;
        let extra = self.cfg.extra(d);
        self.w
            .iter()
            .map(|w| {
                let f: Vec<f32> = w.iter().map(|&x| x as f32).collect();
                Ok(DeviceWeights {
                    bilinear: Tensor::from_slice(&f[..bil], (d + 1, r1, nf), device)?,
                    extras: Tensor::from_slice(&f[bil..], (extra, nf), device)?,
                })
            })
            .collect()
    }

    /// The rows `[lo, hi)` of a section of `rows` rows that band `b` holds.
    fn band_rows(&self, b: usize, rows: usize) -> (usize, usize) {
        let lo = if b == 0 { 0 } else { self.cfg.bounds[b - 1] };
        let hi = self.cfg.bounds.get(b).copied().unwrap_or(usize::MAX);
        (lo.min(rows), hi.min(rows))
    }

    /// Every corrected section of `draw` corrected in prompt order, each read
    /// against the corrections before it: per section, per head `[row·d]`.
    /// `aux` is the draw's per-section V and next-layer K.
    ///
    /// The products run on `device`: per section, head and band, the band's
    /// rows `[row, 1]` times the map's bilinear weights contracted with the
    /// section's context, and its extras times the extras' weights. A
    /// section's context is read on the host off the corrections before it.
    pub fn predict(
        &self,
        draw: &DrawRows,
        aux: &[SectionAux],
        device: &Device,
    ) -> anyhow::Result<CorrectedRows> {
        let (d, r1, bands) = (self.d, self.cfg.rank + 1, self.cfg.bands());
        let extra = self.cfg.extra(d);
        let weights = self.weights_on(device)?;
        let mut out: CorrectedRows = Vec::with_capacity(draw.sections.len());
        for (i, s) in draw.sections.iter().enumerate() {
            let mut rows = Vec::with_capacity(draw.n_kv_head);
            for h in 0..draw.n_kv_head {
                let c = context_of(&self.cfg, draw, i, h, Source::Rows(&out));
                let q = Tensor::from_vec(self.basis.project(h, &c), (1, r1, 1), device)?;
                let n = s.rows;
                let mut x = Vec::with_capacity(n * (d + 1));
                for row in s.stored[h].chunks_exact(d) {
                    x.extend_from_slice(row);
                    x.push(1.0);
                }
                let x = Tensor::from_vec(x, (n, d + 1), device)?;
                let extras = Extras::of(&self.cfg, &s.stored[h], aux, i, h, d)?;
                let mut e = Vec::with_capacity(n * extra);
                for r in 0..n {
                    for part in extras.row(r, d) {
                        e.extend_from_slice(part);
                    }
                }
                let e = Tensor::from_vec(e, (n, extra), device)?;
                let mut fixed = s.stored[h].clone();
                for b in 0..bands {
                    let (lo, hi) = self.band_rows(b, n);
                    if lo >= hi {
                        continue;
                    }
                    let w = &weights[h * bands + b];
                    let contracted = w.bilinear.broadcast_mul(&q)?.sum(1)?;
                    let y = (x.narrow(0, lo, hi - lo)?.matmul(&contracted)?
                        + e.narrow(0, lo, hi - lo)?.matmul(&w.extras)?)?;
                    for (t, row) in y.to_vec2::<f32>()?.iter().enumerate() {
                        let at = (lo + t) * d;
                        for (k, &dim) in self.flat.iter().enumerate() {
                            fixed[at + dim] += row[k];
                        }
                    }
                }
                rows.push(fixed);
            }
            out.push(rows);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reading_cascade::draw_rows::SectionRows;

    /// **A row's features lay it by the context, then its extras**: (2, 3)
    /// by (1, 5), extra (7) is 2, 10, 3, 15, 1, 5, 7.
    #[test]
    fn a_rows_features_lay_it_by_the_context_then_its_extras() {
        let mut z = Vec::new();
        features(&[2.0, 3.0], &[1.0, 5.0], &[&[7.0]], &mut z);
        assert_eq!(z, vec![2.0, 10.0, 3.0, 15.0, 1.0, 5.0, 7.0]);
    }

    /// **The running mean decays the rows before**: rows 4, 8, 2 at γ ½ give
    /// 0, 2, 5.
    #[test]
    fn the_running_mean_decays_the_rows_before() {
        assert_eq!(running_means(&[4.0, 8.0, 2.0], 1, 0.5), vec![0.0, 2.0, 5.0]);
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

    /// A draw's V and next-layer K: half its stored rows, and one less them.
    fn aux_of(draw: &DrawRows) -> Vec<SectionAux> {
        draw.sections
            .iter()
            .map(|s| SectionAux {
                v0: vec![s.stored[0].iter().map(|x| x * 0.5).collect()],
                k1: vec![s.stored[0].iter().map(|x| 1.0 - x).collect()],
            })
            .collect()
    }

    /// A config of `rank` over three bands.
    fn config(rank: usize) -> CascadeConfig {
        CascadeConfig {
            rank,
            bounds: vec![3, 9],
            decay: 0.5,
            intra: 0.5,
        }
    }

    /// A cascade of `cfg` fitted over every context direction of `fits`.
    fn fitted(cfg: CascadeConfig, fits: &[DrawRows]) -> CascadeMap {
        let vectors: Vec<Vec<Vec<f32>>> = fits
            .iter()
            .flat_map(|d| reference_contexts(&cfg, d))
            .collect();
        let basis = CascadeBasis::fit(&vectors, 1, cfg.rank).unwrap();
        let mut fit = CascadeFit::new(cfg, basis, 1, 1, &[true]);
        for d in fits {
            fit.add(d, &aux_of(d), 1).unwrap();
        }
        assert_eq!(fit.rows(), 20 * 4 * fits.len() as u64);
        // The synthetic contexts are collinear in places; a ridge above
        // rounding keeps the solve positive definite.
        let map = fit.solve(1e-6).unwrap();
        assert!(fit.explained(&map) > 0.999, "{}", fit.explained(&map));
        map
    }

    /// Every row of `got` within 1e-2 of `draw`'s reference.
    fn assert_reads(got: &CorrectedRows, draw: &DrawRows) {
        for (g, s) in got.iter().zip(&draw.sections) {
            for (a, b) in g[0].iter().zip(&s.fresh[0]) {
                assert!((a - b).abs() < 1e-2, "{a} {b}");
            }
        }
    }

    /// **The cascade reads each section against the corrections before it**:
    /// fitted on reference tails over every context direction, the map
    /// reproduces the reference read in prompt order — each section's context
    /// the map's own corrections — on a draw it never saw.
    #[test]
    fn the_cascade_reads_each_section_against_the_ones_before() {
        // Enough draws that no two context dims move together across them.
        let fits: Vec<DrawRows> = [0.5, -1.0, 2.0, 1.0, -0.3, 1.7]
            .iter()
            .map(|&t| draw(t, 4))
            .collect();
        let held = draw(1.3, 3);
        let map = fitted(config(4), &fits);
        assert_reads(
            &map.predict(&held, &aux_of(&held), &Device::Cpu).unwrap(),
            &held,
        );
    }

    /// **A prediction is the row's features times its band's weights**, the
    /// sections in order, each context read off the predictions before it:
    /// the device's products against the definition, row by row, over three
    /// bands.
    #[test]
    fn a_prediction_is_the_features_times_the_weights() {
        let cfg = config(2);
        let held = draw(0.8, 3);
        let aux = aux_of(&held);
        let vectors = reference_contexts(&cfg, &held);
        let basis = CascadeBasis::fit(&vectors, 1, cfg.rank).unwrap();
        let p = cfg.width(1);
        // Weights 0.01·(j + 1) for band 0, then − for band 1, ×2 for band 2.
        let w: Vec<Vec<f64>> = (0..cfg.bands())
            .map(|b| {
                (0..p)
                    .map(|j| 0.01 * (j as f64 + 1.0) * [1.0, -1.0, 2.0][b])
                    .collect()
            })
            .collect();
        let map = CascadeMap {
            lambda: 0.0,
            cfg: cfg.clone(),
            basis: basis.clone(),
            d: 1,
            flat: vec![0],
            w: w.clone(),
        };
        let got = map.predict(&held, &aux, &Device::Cpu).unwrap();
        let mut want: CorrectedRows = Vec::new();
        for (i, s) in held.sections.iter().enumerate() {
            let c = context_of(&cfg, &held, i, 0, Source::Rows(&want));
            let q = basis.project(0, &c);
            let extras = Extras::of(&cfg, &s.stored[0], &aux, i, 0, 1).unwrap();
            let mut fixed = s.stored[0].clone();
            for r in 0..s.rows {
                let mut z = Vec::new();
                features(&s.stored[0][r..r + 1], &q, &extras.row(r, 1), &mut z);
                let y: f64 = z
                    .iter()
                    .zip(&w[cfg.band(r)])
                    .map(|(a, b)| f64::from(*a) * b)
                    .sum();
                fixed[r] += y as f32;
            }
            want.push(vec![fixed]);
        }
        for (g, w) in got.iter().zip(&want) {
            for (a, b) in g[0].iter().zip(&w[0]) {
                assert!((a - b).abs() < 1e-4, "{a} {b}");
            }
        }
    }

    /// **A map needs every section's V and next-layer K**, and a stride sums
    /// every `stride`-th row.
    #[test]
    fn a_map_needs_v_and_k_and_a_stride_thins_rows() {
        let held = draw(0.5, 2);
        let cfg = config(1);
        let basis = CascadeBasis::fit(&reference_contexts(&cfg, &held), 1, 1).unwrap();
        let mut fit = CascadeFit::new(cfg, basis, 1, 1, &[true]);
        let aux = aux_of(&held);
        assert!(fit.add(&held, &aux[..1], 1).is_err());
        fit.add(&held, &aux, 4).unwrap();
        assert_eq!(fit.rows(), 10);
        let map = fit.solve(1e-3).unwrap();
        assert!(map.predict(&held, &aux[..1], &Device::Cpu).is_err());
        // V shorter than its section's rows is refused.
        let mut short = aux.clone();
        short[1].v0[0].pop();
        assert!(map.predict(&held, &short, &Device::Cpu).is_err());
    }
}
