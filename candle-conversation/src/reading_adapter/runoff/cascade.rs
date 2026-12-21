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
//! - the prefix further back: the corrected tail before that one
//!   ([`Reach::Two`]), or every earlier section's corrected tail, each a
//!   factor further back weighted less ([`Reach::Decayed`]),
//! - with [`CascadeConfig::gap`], the glue tokens between it and the section
//!   before, as `ln(1 + n)`,
//! - with [`CascadeConfig::own_corrected`], its own first rows as a first
//!   cascade corrected them — a second stage stacked on the first, fitted on
//!   the first's corrections of the fitting draws, never on the reference,
//!   which would hand it the answer —
//!
//! compressed to its top [`CascadeConfig::rank`] directions over the fitting
//! sections ([`CascadeBasis`]). A row's correction in the flat dims is a
//! ridge-fitted linear map, per head and depth band, of `[row, 1] ⊗ [1,
//! context directions]` and, beside it, the row's extras: with
//! [`CascadeConfig::intra`] the decayed mean of the stored rows before it in
//! its section — the section's own tokens, through which the state gap
//! travels — and with [`CascadeConfig::aux`] the row's stored V at the first
//! KV layer and its stored K at the second. Fitted with the reference's rows
//! in place of the corrected ones; read in prompt order, each section's
//! context the map's own corrections.

use candle::{Device, Tensor};
use rayon::prelude::*;

use super::collect::SectionAux;
use super::depth::MAP_BOUNDS;
use super::draw_rows::{tail_mean, DrawRows};
use crate::reading_adapter::linalg::symmetric_eigen;
use crate::reading_adapter::normal_eq::Gram;

/// Rows of a section's end, and of its start, a context vector averages.
pub const CASCADE_TAIL: usize = 64;

/// Context directions the first cascade multiplies a row by.
pub const CASCADE_RANK: usize = 8;

/// How far back a section's context reads the prefix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reach {
    /// The corrected tail of the section before the previous one.
    Two,
    /// Every earlier section's corrected tail, the one `k` sections further
    /// back weighted by `γᵏ`, normalised.
    Decayed(f32),
}

/// Which inputs a cascaded map reads, and at what resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeConfig {
    /// Context directions.
    pub rank: usize,
    /// Upper bounds of the depth bands it keeps a map per; the last band is
    /// every row past the last bound.
    pub bounds: Vec<usize>,
    pub reach: Reach,
    /// The glue tokens between a section and the one before, in its context.
    pub gap: bool,
    /// The decayed mean of the stored rows before a row in its section, at
    /// this decay, among the row's extras.
    pub intra: Option<f32>,
    /// The row's stored V at the first KV layer and K at the second among its
    /// extras.
    pub aux: bool,
    /// Each section's own first rows, as a first stage corrected them, in its
    /// context: the map is a second stage, handed the first's rows.
    pub own_corrected: bool,
}

impl CascadeConfig {
    /// The first cascade: rank 8, the learned matmul's five bands, the two
    /// sections before, one stage, no extras.
    pub fn v1() -> Self {
        Self {
            rank: CASCADE_RANK,
            bounds: MAP_BOUNDS.to_vec(),
            reach: Reach::Two,
            gap: false,
            intra: None,
            aux: false,
            own_corrected: false,
        }
    }

    fn bands(&self) -> usize {
        self.bounds.len() + 1
    }

    fn band(&self, row: usize) -> usize {
        self.bounds
            .iter()
            .position(|&b| row < b)
            .unwrap_or(self.bounds.len())
    }

    /// The row's extras' width, of a head of `d`.
    fn extra(&self, d: usize) -> usize {
        self.intra.map_or(0, |_| d) + if self.aux { 2 * d } else { 0 }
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

/// Rows a context reads for a corrected section: per section, per head
/// `[row·d]`.
#[derive(Debug, Clone, Copy)]
pub enum Source<'a> {
    /// The draw's reference rows.
    Reference(&'a DrawRows),
    /// The draw's stored rows.
    Stored(&'a DrawRows),
    /// Rows given, per section, per head.
    Rows(&'a [Vec<Vec<f32>>]),
}

impl<'a> Source<'a> {
    /// Section `i`'s rows at head `h`.
    fn get(self, i: usize, h: usize) -> &'a [f32] {
        match self {
            Source::Reference(d) => &d.sections[i].fresh[h],
            Source::Stored(d) => &d.sections[i].stored[h],
            Source::Rows(r) => &r[i][h],
        }
    }
}

/// Where a section's context reads corrected rows: `rows` the earlier
/// sections' rows it takes as corrected, `own` the rows whose first ones are
/// its own corrected start.
#[derive(Debug, Clone, Copy)]
pub struct Corrected<'r, 'o> {
    pub rows: Source<'r>,
    pub own: Source<'o>,
}

/// Section `i`'s context for head `h` under `cfg`. The first corrected
/// section's predecessor is the prompt's first placed section, read as
/// stored — it was sealed behind what it is read behind — and corrected by
/// nothing.
fn context_of(
    cfg: &CascadeConfig,
    draw: &DrawRows,
    i: usize,
    h: usize,
    c: Corrected<'_, '_>,
) -> Vec<f32> {
    let d = draw.head_dim;
    let s = &draw.sections[i];
    let zero = vec![0.0f32; d];
    let own = head_mean(&s.stored[h], d, CASCADE_TAIL);
    let (tail, shift) = if i == 0 {
        (s.prev_tail[h].clone(), zero.clone())
    } else {
        let p = &draw.sections[i - 1];
        let tail = tail_mean(c.rows.get(i - 1, h), d, CASCADE_TAIL);
        let shift = tail
            .iter()
            .zip(tail_mean(&p.stored[h], d, CASCADE_TAIL))
            .map(|(a, b)| a - b)
            .collect();
        (tail, shift)
    };
    let back = match cfg.reach {
        Reach::Two => match i {
            0 => zero.clone(),
            1 => draw.sections[0].prev_tail[h].clone(),
            _ => tail_mean(c.rows.get(i - 2, h), d, CASCADE_TAIL),
        },
        Reach::Decayed(g) => {
            // The first placed section's tail stands `i` sections back.
            let mut acc = vec![0.0f64; d];
            let mut weight = 0.0f64;
            let mut add = |v: &[f32], w: f64| {
                for (a, x) in acc.iter_mut().zip(v) {
                    *a += w * f64::from(*x);
                }
                weight += w;
            };
            add(&draw.sections[0].prev_tail[h], f64::from(g).powi(i as i32));
            for j in 0..i {
                let w = f64::from(g).powi((i - 1 - j) as i32);
                add(&tail_mean(c.rows.get(j, h), d, CASCADE_TAIL), w);
            }
            acc.into_iter()
                .map(|a| (a / weight.max(1e-12)) as f32)
                .collect()
        }
    };
    let mut v = Vec::with_capacity(5 * d + 1);
    v.extend_from_slice(&tail);
    v.extend_from_slice(&shift);
    v.extend_from_slice(&own);
    v.extend_from_slice(&back);
    if cfg.gap {
        let gap = if i == 0 {
            0
        } else {
            let p = &draw.sections[i - 1];
            s.start.saturating_sub(p.start + p.rows)
        };
        v.push((1.0 + gap as f32).ln());
    }
    if cfg.own_corrected {
        v.extend(head_mean(c.own.get(i, h), d, CASCADE_TAIL));
    }
    v
}

/// Every corrected section's context vector of a draw under `cfg`, per
/// section, per head.
pub fn contexts(cfg: &CascadeConfig, draw: &DrawRows, c: Corrected<'_, '_>) -> Vec<Vec<Vec<f32>>> {
    (0..draw.sections.len())
        .map(|i| {
            (0..draw.n_kv_head)
                .map(|h| context_of(cfg, draw, i, h, c))
                .collect()
        })
        .collect()
}

/// A first stage's rows of a draw, per section, per head `[row·d]`: what a
/// second stage reads as each section's own corrected start.
pub type StageRows = Vec<Vec<Vec<f32>>>;

/// The first stage's rows a map with [`CascadeConfig::own_corrected`] needs,
/// or the stored rows, which a map without it never reads.
fn own_source<'a>(
    cfg: &CascadeConfig,
    draw: &'a DrawRows,
    first: Option<&'a StageRows>,
) -> anyhow::Result<Source<'a>> {
    match (cfg.own_corrected, first) {
        (true, Some(rows)) => Ok(Source::Rows(rows)),
        (true, None) => anyhow::bail!("a second stage needs its first stage's rows"),
        (false, _) => Ok(Source::Stored(draw)),
    }
}

/// The contexts a fit reads: the reference's rows in place of the earlier
/// sections' corrected ones, and a second stage's own start from `first`.
pub fn reference_contexts(
    cfg: &CascadeConfig,
    draw: &DrawRows,
    first: Option<&StageRows>,
) -> anyhow::Result<Vec<Vec<Vec<f32>>>> {
    Ok(contexts(
        cfg,
        draw,
        Corrected {
            rows: Source::Reference(draw),
            own: own_source(cfg, draw, first)?,
        },
    ))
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

/// One section's per-row extras for head `h` under `cfg`, per row.
struct Extras {
    intra: Option<Vec<f32>>,
    v0: Option<Vec<f32>>,
    k1: Option<Vec<f32>>,
}

impl Extras {
    fn of(
        cfg: &CascadeConfig,
        stored: &[f32],
        aux: Option<&SectionAux>,
        h: usize,
        d: usize,
    ) -> anyhow::Result<Self> {
        let pick = |side: fn(&SectionAux) -> &Vec<Vec<f32>>| -> anyhow::Result<Option<Vec<f32>>> {
            if !cfg.aux {
                return Ok(None);
            }
            let a = aux.ok_or_else(|| anyhow::anyhow!("a map that reads V and K holds none"))?;
            Ok(Some(side(a)[h].clone()))
        };
        Ok(Self {
            intra: cfg.intra.map(|g| running_means(stored, d, g)),
            v0: pick(|a| &a.v0)?,
            k1: pick(|a| &a.k1)?,
        })
    }

    fn row(&self, r: usize, d: usize) -> Vec<&[f32]> {
        [&self.intra, &self.v0, &self.k1]
            .into_iter()
            .flatten()
            .map(|v| &v[r * d..(r + 1) * d])
            .collect()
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
    /// are right. `aux` is the draw's per-section extras, which a map reading
    /// them needs; `first` a first stage's rows of the draw, which a second
    /// stage needs.
    pub fn add(
        &mut self,
        draw: &DrawRows,
        aux: Option<&[SectionAux]>,
        first: Option<&StageRows>,
        stride: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            draw.n_kv_head == self.n_kv_head && draw.head_dim == self.d,
            "a draw of another shape"
        );
        let ctx = reference_contexts(&self.cfg, draw, first)?;
        let (d, bands) = (self.d, self.cfg.bands());
        // A head's rows of every section, per band, summed in one product a
        // band: the sums are the fit's cost, and folding each section's in
        // apart costs a pass over every band's sums a section.
        for h in 0..self.n_kv_head {
            let mut z: Vec<Vec<f32>> = vec![Vec::new(); bands];
            let mut y: Vec<Vec<f32>> = vec![Vec::new(); bands];
            for (i, (s, c)) in draw.sections.iter().zip(&ctx).enumerate() {
                let q = self.basis.project(h, &c[h]);
                let extras = Extras::of(&self.cfg, &s.stored[h], aux.and_then(|a| a.get(i)), h, d)?;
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
    extras: Option<Tensor>,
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
                let bilinear = Tensor::from_slice(&f[..bil], (d + 1, r1, nf), device)?;
                let extras = if extra > 0 {
                    Some(Tensor::from_slice(&f[bil..], (extra, nf), device)?)
                } else {
                    None
                };
                Ok(DeviceWeights { bilinear, extras })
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
    /// `aux` is the draw's per-section extras, which a map reading them
    /// needs; `first` a first stage's rows of the draw, which a second stage
    /// needs.
    ///
    /// The products run on `device`: per section, head and band, the band's
    /// rows `[row, 1]` times the map's bilinear weights contracted with the
    /// section's context, and its extras times the extras' weights. A
    /// section's context is read on the host off the corrections before it.
    pub fn predict(
        &self,
        draw: &DrawRows,
        aux: Option<&[SectionAux]>,
        first: Option<&StageRows>,
        device: &Device,
    ) -> anyhow::Result<StageRows> {
        let (d, r1, bands) = (self.d, self.cfg.rank + 1, self.cfg.bands());
        let extra = self.cfg.extra(d);
        let weights = self.weights_on(device)?;
        let own = own_source(&self.cfg, draw, first)?;
        let mut out: StageRows = Vec::with_capacity(draw.sections.len());
        for (i, s) in draw.sections.iter().enumerate() {
            let mut rows = Vec::with_capacity(draw.n_kv_head);
            for h in 0..draw.n_kv_head {
                let c = context_of(
                    &self.cfg,
                    draw,
                    i,
                    h,
                    Corrected {
                        rows: Source::Rows(&out),
                        own,
                    },
                );
                let q = Tensor::from_vec(self.basis.project(h, &c), (1, r1, 1), device)?;
                let n = s.rows;
                let mut x = Vec::with_capacity(n * (d + 1));
                for row in s.stored[h].chunks_exact(d) {
                    x.extend_from_slice(row);
                    x.push(1.0);
                }
                let x = Tensor::from_vec(x, (n, d + 1), device)?;
                let e = if extra > 0 {
                    let extras =
                        Extras::of(&self.cfg, &s.stored[h], aux.and_then(|a| a.get(i)), h, d)?;
                    let mut e = Vec::with_capacity(n * extra);
                    for r in 0..n {
                        for part in extras.row(r, d) {
                            e.extend_from_slice(part);
                        }
                    }
                    Some(Tensor::from_vec(e, (n, extra), device)?)
                } else {
                    None
                };
                let mut fixed = s.stored[h].clone();
                for b in 0..bands {
                    let (lo, hi) = self.band_rows(b, n);
                    if lo >= hi {
                        continue;
                    }
                    let w = &weights[h * bands + b];
                    let contracted = w.bilinear.broadcast_mul(&q)?.sum(1)?;
                    let mut y = x.narrow(0, lo, hi - lo)?.matmul(&contracted)?;
                    if let (Some(e), Some(we)) = (&e, &w.extras) {
                        y = (y + e.narrow(0, lo, hi - lo)?.matmul(we)?)?;
                    }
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
    use crate::reading_adapter::runoff::draw_rows::SectionRows;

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

    /// A cascade of `cfg` fitted over every context direction of `fits`, a
    /// second stage reading `first`'s rows of each.
    fn fitted(cfg: CascadeConfig, fits: &[DrawRows], first: Option<&[StageRows]>) -> CascadeMap {
        let pick = |k: usize| first.map(|f| &f[k]);
        let vectors: Vec<Vec<Vec<f32>>> = fits
            .iter()
            .enumerate()
            .flat_map(|(k, d)| reference_contexts(&cfg, d, pick(k)).unwrap())
            .collect();
        let basis = CascadeBasis::fit(&vectors, 1, cfg.rank).unwrap();
        let mut fit = CascadeFit::new(cfg, basis, 1, 1, &[true]);
        for (k, d) in fits.iter().enumerate() {
            fit.add(d, None, pick(k), 1).unwrap();
        }
        assert_eq!(fit.rows(), 20 * 4 * fits.len() as u64);
        // The synthetic contexts are collinear in places; a ridge above
        // rounding keeps the solve positive definite.
        let map = fit.solve(1e-6).unwrap();
        assert!(fit.explained(&map) > 0.999, "{}", fit.explained(&map));
        map
    }

    /// Every row of `got` within 1e-2 of `draw`'s reference.
    fn assert_reads(got: &StageRows, draw: &DrawRows) {
        for (g, s) in got.iter().zip(&draw.sections) {
            for (a, b) in g[0].iter().zip(&s.fresh[0]) {
                assert!((a - b).abs() < 1e-2, "{a} {b}");
            }
        }
    }

    /// **The cascade reads each section against the corrections before it**:
    /// fitted on reference tails over every context direction, the map
    /// reproduces the reference read in prompt order — each section's context
    /// the map's own corrections — on a draw it never saw, the prefix read two
    /// back or decayed; and a second stage stacked on the first, fitted on the
    /// first's corrections of the fitting draws, reads it as well.
    #[test]
    fn the_cascade_reads_each_section_against_the_ones_before() {
        // Enough draws that no two context dims move together across them.
        let fits: Vec<DrawRows> = [0.5, -1.0, 2.0, 1.0, -0.3, 1.7]
            .iter()
            .map(|&t| draw(t, 4))
            .collect();
        let held = draw(1.3, 3);
        let two = fitted(
            CascadeConfig {
                rank: 4,
                ..CascadeConfig::v1()
            },
            &fits,
            None,
        );
        let cpu = Device::Cpu;
        assert_reads(&two.predict(&held, None, None, &cpu).unwrap(), &held);
        let decayed = CascadeConfig {
            rank: 4,
            reach: Reach::Decayed(0.5),
            ..CascadeConfig::v1()
        };
        let first = fitted(decayed.clone(), &fits, None);
        let firsts: Vec<StageRows> = fits
            .iter()
            .map(|d| first.predict(d, None, None, &cpu).unwrap())
            .collect();
        let second = fitted(
            CascadeConfig {
                rank: 5,
                own_corrected: true,
                ..decayed
            },
            &fits,
            Some(&firsts),
        );
        let held_first = first.predict(&held, None, None, &cpu).unwrap();
        assert_reads(&held_first, &held);
        assert_reads(
            &second
                .predict(&held, None, Some(&held_first), &cpu)
                .unwrap(),
            &held,
        );
        // A second stage with no first stage's rows is refused.
        assert!(second.predict(&held, None, None, &cpu).is_err());
    }

    /// **A prediction is the row's features times its band's weights**, the
    /// sections in order, each context read off the predictions before it:
    /// the device's products against the definition, row by row, for a map
    /// that reads extras over three bands.
    #[test]
    fn a_prediction_is_the_features_times_the_weights() {
        let cfg = CascadeConfig {
            rank: 2,
            bounds: vec![3, 9],
            intra: Some(0.5),
            aux: true,
            ..CascadeConfig::v1()
        };
        let held = draw(0.8, 3);
        let aux: Vec<SectionAux> = held
            .sections
            .iter()
            .map(|s| SectionAux {
                v0: vec![s.stored[0].iter().map(|x| x * 0.5).collect()],
                k1: vec![s.stored[0].iter().map(|x| 1.0 - x).collect()],
            })
            .collect();
        let vectors = reference_contexts(&cfg, &held, None).unwrap();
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
        let got = map.predict(&held, Some(&aux), None, &Device::Cpu).unwrap();
        let mut want: StageRows = Vec::new();
        for (i, s) in held.sections.iter().enumerate() {
            let c = context_of(
                &cfg,
                &held,
                i,
                0,
                Corrected {
                    rows: Source::Rows(&want),
                    own: Source::Stored(&held),
                },
            );
            let q = basis.project(0, &c);
            let extras = Extras::of(&cfg, &s.stored[0], Some(&aux[i]), 0, 1).unwrap();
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

    /// **A map that reads V and K needs them**, and a stride sums every
    /// `stride`-th row.
    #[test]
    fn a_map_reading_v_and_k_needs_them_and_a_stride_thins_rows() {
        let fits = [draw(0.5, 2)];
        let cfg = CascadeConfig {
            rank: 1,
            aux: true,
            ..CascadeConfig::v1()
        };
        let vectors: Vec<Vec<Vec<f32>>> = reference_contexts(&cfg, &fits[0], None).unwrap();
        let basis = CascadeBasis::fit(&vectors, 1, 1).unwrap();
        let mut fit = CascadeFit::new(cfg, basis, 1, 1, &[true]);
        assert!(fit.add(&fits[0], None, None, 1).is_err());
        let aux: Vec<SectionAux> = fits[0]
            .sections
            .iter()
            .map(|s| SectionAux {
                v0: s.stored.clone(),
                k1: s.stored.clone(),
            })
            .collect();
        fit.add(&fits[0], Some(&aux), None, 4).unwrap();
        assert_eq!(fit.rows(), 10);
    }
}
