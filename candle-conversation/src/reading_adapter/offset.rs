//! The offset decode (`docs/kv_reading_adapter.md` §5.4): a sealed slot's
//! corrected sections with each one's shared displacement taken out — the
//! mean of its sealed rows less its fresh ones, per section, KV head and
//! layer — or with the fresh rows themselves, written into a copy of the
//! sealed capture for a transplant to decode over.
//!
//! The shared displacement is an oracle: it needs the fresh rows, which a
//! reader does not have. The decode says whether removing it gives the read
//! back, before anything is built to predict it.

use super::attention::rank::directions;
use super::pair::Matched;
use crate::{ChunkValues, ChunkWrite, ConversationEngine, KvSide};

/// What a side of the corrected sections is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fix {
    /// The sealed rows as they are.
    Sealed,
    /// The sealed rows less their section's shared displacement.
    Offset,
    /// The fresh rows.
    Fresh,
    /// The fresh rows in the dims that never rotate, the sealed ones in the
    /// rotary pairs.
    FreshFlat,
    /// The fresh rows in the rotary pairs, the sealed ones elsewhere.
    FreshRotary,
    /// The sealed rows less, in the dims that never rotate, their section's
    /// shared displacement and its top `r` directions about it, each row's
    /// own coefficients — the most a section-wise correction of rank `r`
    /// could take out.
    FlatRank(usize),
}

/// Whether each dim of a head of `head_dim` never rotates, `pairs` rotary
/// pairs in the kernels' half-split order (pair `i` is dims `i` and
/// `i + head_dim / 2`).
pub fn flat_dims(pairs: usize, head_dim: usize) -> Vec<bool> {
    let half = head_dim / 2;
    (0..head_dim).map(|d| d % half >= pairs).collect()
}

/// A section's rows per head, `[head][token·d]`, over chunks `range`.
pub fn section_rows(
    chunks: &[ChunkValues],
    (first, end): (usize, usize),
    n_kv_head: usize,
    head_dim: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let mut rows = vec![Vec::new(); n_kv_head];
    for c in first..end {
        let chunk = chunks
            .get(c)
            .ok_or_else(|| anyhow::anyhow!("chunk {c} of {}", chunks.len()))?;
        anyhow::ensure!(
            chunk.values.len() == n_kv_head * chunk.tokens * head_dim,
            "chunk {c}: {} values for {n_kv_head} heads × {} tokens × {head_dim}",
            chunk.values.len(),
            chunk.tokens
        );
        for (h, out) in rows.iter_mut().enumerate() {
            let at = h * chunk.tokens * head_dim;
            out.extend_from_slice(&chunk.values[at..at + chunk.tokens * head_dim]);
        }
    }
    Ok(rows)
}

/// The writes that give the sealed chunks `sealed_range` the rows `rows`
/// (`[head][token·d]`, the section's tokens in order), each changed by
/// `adjust` per head: chunk by chunk, as many tokens as each holds.
pub(super) fn lay_rows(
    sealed: &[ChunkValues],
    (first, end): (usize, usize),
    rows: &[Vec<f32>],
    head_dim: usize,
    side: KvSide,
    adjust: impl Fn(usize, &mut [f32]),
) -> anyhow::Result<Vec<ChunkWrite>> {
    let n_kv_head = rows.len();
    let mut writes = Vec::new();
    let mut t0 = 0usize;
    for c in first..end {
        let tokens = sealed
            .get(c)
            .ok_or_else(|| anyhow::anyhow!("chunk {c} of {}", sealed.len()))?
            .tokens;
        let mut values = Vec::with_capacity(n_kv_head * tokens * head_dim);
        for (h, head) in rows.iter().enumerate() {
            let slice = head
                .get(t0 * head_dim..(t0 + tokens) * head_dim)
                .ok_or_else(|| anyhow::anyhow!("the section holds fewer rows than its chunks"))?;
            for row in slice.chunks_exact(head_dim) {
                let mut row = row.to_vec();
                adjust(h, &mut row);
                values.extend_from_slice(&row);
            }
        }
        t0 += tokens;
        writes.push(ChunkWrite {
            chunk: c,
            side,
            values,
        });
    }
    anyhow::ensure!(
        rows.first().map_or(0, |r| r.len()) == t0 * head_dim,
        "the section's rows do not fill its chunks"
    );
    Ok(writes)
}

/// One head's section rows, sealed `s` and fresh `f` (`[token·d]`), with
/// their displacement in the flat dims taken out down to rank `r`: its mean,
/// and its top `r` directions about the mean with each row's own
/// coefficients. The other dims keep the sealed rows.
fn flat_rank_rows(s: &[f32], f: &[f32], flat: &[bool], head_dim: usize, r: usize) -> Vec<f32> {
    let dims: Vec<usize> = (0..head_dim).filter(|&i| flat[i]).collect();
    let delta: Vec<Vec<f64>> = s
        .chunks_exact(head_dim)
        .zip(f.chunks_exact(head_dim))
        .map(|(s, f)| dims.iter().map(|&i| f64::from(s[i] - f[i])).collect())
        .collect();
    let n = delta.len().max(1) as f64;
    let mut centre = vec![0.0; dims.len()];
    for row in &delta {
        for (c, x) in centre.iter_mut().zip(row) {
            *c += x / n;
        }
    }
    let dirs = if r > 0 {
        directions(&delta, &centre, dims.len(), r)
    } else {
        Vec::new()
    };
    let mut out = s.to_vec();
    for (t, row) in delta.iter().enumerate() {
        let mut taken = centre.clone();
        let res: Vec<f64> = row.iter().zip(&centre).map(|(x, c)| x - c).collect();
        for u in &dirs {
            let c: f64 = res.iter().zip(u).map(|(a, b)| a * b).sum();
            for (a, b) in taken.iter_mut().zip(u) {
                *a += c * b;
            }
        }
        for (k, &i) in dims.iter().enumerate() {
            out[t * head_dim + i] -= taken[k] as f32;
        }
    }
    out
}

/// The mean of `a − b` over a section's rows, per head.
fn shared(a: &[Vec<f32>], b: &[Vec<f32>], head_dim: usize) -> Vec<Vec<f32>> {
    a.iter()
        .zip(b)
        .map(|(a, b)| {
            let n = (a.len() / head_dim).max(1) as f64;
            let mut mean = vec![0.0f64; head_dim];
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                mean[i % head_dim] += f64::from(x - y) / n;
            }
            mean.into_iter().map(|m| m as f32).collect()
        })
        .collect()
}

/// One KV layer's writes for `side` under `fix`, over every corrected
/// section: `sealed` and `fresh` the two slots' chunks of that side, `flat`
/// which dims never rotate ([`flat_dims`]).
#[allow(clippy::too_many_arguments)]
pub fn section_writes(
    sealed: &[ChunkValues],
    fresh: &[ChunkValues],
    matched: &Matched,
    n_kv_head: usize,
    head_dim: usize,
    flat: &[bool],
    side: KvSide,
    fix: Fix,
) -> anyhow::Result<Vec<ChunkWrite>> {
    let mut writes = Vec::new();
    if fix == Fix::Sealed {
        return Ok(writes);
    }
    for (&s, &f) in matched.sealed.iter().zip(&matched.fresh) {
        let sr = section_rows(sealed, s, n_kv_head, head_dim)?;
        let fr = section_rows(fresh, f, n_kv_head, head_dim)?;
        anyhow::ensure!(
            sr.first().map(Vec::len) == fr.first().map(Vec::len),
            "a section holds {} sealed values and {} fresh",
            sr.first().map_or(0, Vec::len),
            fr.first().map_or(0, Vec::len)
        );
        writes.extend(match fix {
            Fix::Fresh => lay_rows(sealed, s, &fr, head_dim, side, |_, _| {})?,
            Fix::Offset => {
                let offset = shared(&sr, &fr, head_dim);
                lay_rows(sealed, s, &sr, head_dim, side, |h, row| {
                    for (x, o) in row.iter_mut().zip(&offset[h]) {
                        *x -= o;
                    }
                })?
            }
            Fix::FreshFlat | Fix::FreshRotary => {
                let take_flat = fix == Fix::FreshFlat;
                let mixed: Vec<Vec<f32>> = sr
                    .iter()
                    .zip(&fr)
                    .map(|(s, f)| {
                        s.iter()
                            .zip(f)
                            .enumerate()
                            .map(|(i, (s, f))| {
                                if flat[i % head_dim] == take_flat {
                                    *f
                                } else {
                                    *s
                                }
                            })
                            .collect()
                    })
                    .collect();
                lay_rows(sealed, s, &mixed, head_dim, side, |_, _| {})?
            }
            Fix::FlatRank(r) => {
                let fixed: Vec<Vec<f32>> = sr
                    .iter()
                    .zip(&fr)
                    .map(|(s, f)| flat_rank_rows(s, f, flat, head_dim, r))
                    .collect();
                lay_rows(sealed, s, &fixed, head_dim, side, |_, _| {})?
            }
            Fix::Sealed => Vec::new(),
        });
    }
    Ok(writes)
}

/// The KV layers an arm alters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layers {
    All,
    /// This layer alone.
    Only(usize),
    /// This layer and every one above it.
    From(usize),
    /// The first KV layer and this one.
    FirstAnd(usize),
}

impl Layers {
    pub fn holds(self, layer: usize) -> bool {
        match self {
            Layers::All => true,
            Layers::Only(l) => layer == l,
            Layers::FirstAnd(l) => layer == 0 || layer == l,
            Layers::From(l) => layer >= l,
        }
    }
}

/// A fork of the sealed capture with every corrected section's K and V given
/// `k` and `v` at the KV layers `layers` holds of those `matched` spans, read
/// against the fresh capture: the fork's id and the writes refused.
pub fn offset_capture(
    engine: &ConversationEngine,
    sealed: u64,
    fresh: u64,
    matched: &Matched,
    k: Fix,
    v: Fix,
    layers: Layers,
) -> anyhow::Result<(u64, usize)> {
    let (pairs, _) = engine
        .rotary()
        .ok_or_else(|| anyhow::anyhow!("this model does not report its rotary pairs"))?;
    let fork = engine
        .fork_capture(sealed)
        .map_err(|e| anyhow::anyhow!("forking the capture: {e}"))?;
    let mut refused = 0;
    let out = (|| -> anyhow::Result<()> {
        for layer in (0..matched.layers).filter(|&l| layers.holds(l)) {
            let mut writes = Vec::new();
            for (side, fix) in [(KvSide::K, k), (KvSide::V, v)] {
                if fix == Fix::Sealed {
                    continue;
                }
                let read = |cap: u64| {
                    engine
                        .read_capture_values(cap, layer, side)
                        .map_err(|e| anyhow::anyhow!("reading layer {layer}'s {side:?}: {e}"))
                };
                let (s, f) = (read(sealed)?, read(fresh)?);
                writes.extend(section_writes(
                    &s.chunks,
                    &f.chunks,
                    matched,
                    s.n_kv_head,
                    s.head_dim,
                    &flat_dims(pairs, s.head_dim),
                    side,
                    fix,
                )?);
            }
            if !writes.is_empty() {
                refused += engine
                    .correct_capture_layer(fork, layer, writes)
                    .map_err(|e| anyhow::anyhow!("correcting layer {layer}: {e}"))?;
            }
        }
        Ok(())
    })();
    if let Err(e) = out {
        engine.release_capture(fork);
        return Err(e);
    }
    Ok((fork, refused))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(tokens: usize, values: Vec<f32>) -> ChunkValues {
        ChunkValues { tokens, values }
    }

    fn matched(sealed: (usize, usize), fresh: (usize, usize)) -> Matched {
        Matched {
            sealed: vec![sealed],
            fresh: vec![fresh],
            layers: 1,
            rows: 3,
            places: Vec::new(),
            heads: Vec::new(),
            fresh_reader: 0,
        }
    }

    /// **The offset is the section's mean displacement, taken from every
    /// row**, laid back over the sealed chunks as they cut the section: one
    /// head of 2 dims, three rows sealed over chunks of 2 and 1 tokens, fresh
    /// over one chunk of 3; sealed less fresh is (1, 0), (2, 0), (3, 3),
    /// mean (2, 1).
    #[test]
    fn the_offset_is_taken_from_every_row() {
        let sealed = vec![
            chunk(1, vec![9.0, 9.0]),
            chunk(2, vec![2.0, 0.0, 4.0, 0.0]),
            chunk(1, vec![6.0, 3.0]),
        ];
        let fresh = vec![chunk(3, vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0])];
        let m = matched((1, 3), (0, 1));
        // One head of 2 dims, dim 1 flat.
        let writes = |side, fix| {
            section_writes(&sealed, &fresh, &m, 1, 2, &[false, true], side, fix).unwrap()
        };
        let w = writes(KvSide::K, Fix::Offset);
        assert_eq!(w.len(), 2);
        assert_eq!((w[0].chunk, w[0].side), (1, KvSide::K));
        assert_eq!(w[0].values, vec![0.0, -1.0, 2.0, -1.0]);
        assert_eq!(w[1].values, vec![4.0, 2.0]);
        // The fresh rows, cut the sealed way.
        let w = writes(KvSide::V, Fix::Fresh);
        assert_eq!(w[0].values, vec![1.0, 0.0, 2.0, 0.0]);
        assert_eq!(w[1].values, vec![3.0, 0.0]);
        assert!(writes(KvSide::K, Fix::Sealed).is_empty());
        // Fresh in the flat dim 1, sealed in dim 0 — and the other way.
        let w = writes(KvSide::K, Fix::FreshFlat);
        assert_eq!(w[0].values, vec![2.0, 0.0, 4.0, 0.0]);
        assert_eq!(w[1].values, vec![6.0, 0.0]);
        let w = writes(KvSide::K, Fix::FreshRotary);
        assert_eq!(w[1].values, vec![3.0, 3.0]);
        // The flat dim displaces by 0, 0, 3: rank 0 takes out its mean 1,
        // rank 1 the whole of it; dim 0 keeps the sealed rows.
        let w = writes(KvSide::K, Fix::FlatRank(0));
        assert_eq!(w[0].values, vec![2.0, -1.0, 4.0, -1.0]);
        assert_eq!(w[1].values, vec![6.0, 2.0]);
        let w = writes(KvSide::K, Fix::FlatRank(1));
        assert_eq!(w[0].values, vec![2.0, 0.0, 4.0, 0.0]);
        assert_eq!(w[1].values, vec![6.0, 0.0]);
    }

    /// **An arm's layers are one, all, or one and those above it.**
    #[test]
    fn an_arms_layers_are_one_all_or_those_above() {
        assert!(Layers::All.holds(7));
        assert!(Layers::Only(0).holds(0) && !Layers::Only(0).holds(1));
        assert!(!Layers::From(1).holds(0) && Layers::From(1).holds(1) && Layers::From(1).holds(9));
        assert!(Layers::FirstAnd(4).holds(0) && Layers::FirstAnd(4).holds(4));
        assert!(!Layers::FirstAnd(4).holds(1) && !Layers::FirstAnd(4).holds(5));
    }

    /// **The flat dims are those past the rotary pairs in each half**: 2
    /// pairs of a head of 8 rotate dims 0, 1, 4 and 5.
    #[test]
    fn the_flat_dims_are_past_the_pairs_in_each_half() {
        assert_eq!(
            flat_dims(2, 8),
            vec![false, false, true, true, false, false, true, true]
        );
    }

    /// **Two heads keep their own offsets**, read head-major from each chunk.
    #[test]
    fn two_heads_keep_their_own_offsets() {
        // Two heads, one token: head 0 sealed (3, 3) fresh (1, 1); head 1
        // sealed (0, 0) fresh (0, 2).
        let sealed = vec![chunk(1, vec![3.0, 3.0, 0.0, 0.0])];
        let fresh = vec![chunk(1, vec![1.0, 1.0, 0.0, 2.0])];
        let mut m = matched((0, 1), (0, 1));
        m.rows = 1;
        let flat = [false; 2];
        let w = section_writes(&sealed, &fresh, &m, 2, 2, &flat, KvSide::K, Fix::Offset).unwrap();
        assert_eq!(w[0].values, vec![1.0, 1.0, 0.0, 2.0]);
    }

    /// **A section whose two slots hold different counts is refused.**
    #[test]
    fn sections_of_different_lengths_are_refused() {
        let sealed = vec![chunk(2, vec![0.0; 4])];
        let fresh = vec![chunk(1, vec![0.0; 2])];
        let m = matched((0, 1), (0, 1));
        let flat = [false; 2];
        assert!(section_writes(&sealed, &fresh, &m, 1, 2, &flat, KvSide::K, Fix::Offset).is_err());
    }
}
