//! A candidate read the way attention reads it: the probe's `sign(Q)` against
//! the content's own keys, at the two top capture layers.
//!
//! The scan finds a candidate by its Q signatures meeting the probe's — intent
//! against intent. This reads the candidate's stored K instead, the content as
//! attention addresses it. Each probe token's sign bits at fold groups 1 and 2
//! (each a single layer, so its bits are that layer's `sign(Q)` unfolded) are
//! a ±1 query; each content token's K at the same layer and KV head is its
//! key. Their agreement is the cosine of the two, so it lies in [−1, 1]
//! whatever the section's length or the probe's: the dot product over the
//! head's dims, divided by both norms (√`HEAD_DIM` for the sign vector). A
//! pair reads the mean of its four (group, head) cosines.
//!
//! K and the captured Q are both stored un-rotated and in the kernels' dim
//! order, so the dot product is the kernels' contraction at relative position
//! zero. The rotary slots of that order carry position, not content; the
//! `nope` reading leaves them out of both vectors.
//!
//! A section is read three ways from the `[probe token][content token]`
//! matrix:
//! - `tok`: each probe token's best content token, averaged over the probe;
//! - `chunk`: the same within each 32-token chunk of content, the best chunk;
//! - `mean`: every pair averaged — the bag-of-tokens baseline.
//!
//! Each content token's keys are normalised once, laid `[token][group, head,
//! dim]`, so one matrix product per (probe, section) reads every pair.

use std::ops::Range;

use candle::{Device, Tensor};
use candle_conversation::provenance::WideQSig;

/// Dims per KV head.
pub const HEAD_DIM: usize = 256;
/// KV heads per layer.
pub const N_KV_HEAD: usize = 2;
/// The fold groups read, bottom first: each one layer, the stack's top two.
pub const GROUPS: [usize; 2] = [1, 2];
/// Fold groups a signature holds.
const SIG_GROUPS: usize = 3;
/// Rotary slots of the kernels' dim order: model dims `0..rope/2` and
/// `rope/2..rope` sit at slots `0..rope/2` and `HEAD_DIM/2..HEAD_DIM/2 + rope/2`
/// (`rotary_layout.rs`), with `rope` 64.
const ROPE_HALF: usize = 32;
/// Content tokens a chunk holds.
const CHUNK: usize = 32;
/// Width of one token's laid keys.
const WIDTH: usize = GROUPS.len() * N_KV_HEAD * HEAD_DIM;

/// Whether dim `d` of a head is a rotary slot.
fn is_rope(d: usize) -> bool {
    d < ROPE_HALF || (HEAD_DIM / 2..HEAD_DIM / 2 + ROPE_HALF).contains(&d)
}

/// One probe token's signs at the read groups, `[group, head, dim]`, ±1.
pub fn signs(sig: &WideQSig) -> Vec<f32> {
    let per_head = HEAD_DIM / 64;
    let mut out = Vec::with_capacity(WIDTH);
    for g in GROUPS {
        for h in 0..N_KV_HEAD {
            let base = (g * N_KV_HEAD + h) * per_head;
            for d in 0..HEAD_DIM {
                let bit = (sig.words[base + d / 64] >> (d % 64)) & 1;
                out.push(if bit == 1 { 1.0 } else { -1.0 });
            }
        }
    }
    out
}

/// A signature holds the groups this reads.
pub fn readable(sig: &WideQSig) -> bool {
    sig.n_heads as usize == SIG_GROUPS * N_KV_HEAD
        && sig.words.len() == SIG_GROUPS * N_KV_HEAD * HEAD_DIM / 64
}

/// One section's keys at the read layers, normalised for a cosine: each
/// (token, group, head) row divided by its norm and by the sign vector's,
/// `[token][group, head, dim]` — once over every dim, once over the
/// position-free dims.
pub struct SectionKeys {
    pub tokens: usize,
    full: Tensor,
    nope: Tensor,
}

impl SectionKeys {
    /// From `k` laid `[group][head][token][dim]`, the read groups in order.
    pub fn new(k: &[f32], tokens: usize) -> candle::Result<Self> {
        if k.len() != WIDTH * tokens {
            candle::bail!("{} key values for {tokens} tokens of {WIDTH}", k.len());
        }
        let nope_dims = (0..HEAD_DIM).filter(|&d| !is_rope(d)).count();
        let mut full = vec![0f32; tokens * WIDTH];
        let mut nope = vec![0f32; tokens * WIDTH];
        for gh in 0..GROUPS.len() * N_KV_HEAD {
            for t in 0..tokens {
                let row = &k[(gh * tokens + t) * HEAD_DIM..(gh * tokens + t + 1) * HEAD_DIM];
                let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                let norm_nope = row
                    .iter()
                    .enumerate()
                    .filter(|&(d, _)| !is_rope(d))
                    .map(|(_, x)| x * x)
                    .sum::<f32>()
                    .sqrt();
                let at = t * WIDTH + gh * HEAD_DIM;
                for (d, &x) in row.iter().enumerate() {
                    if norm > 0.0 {
                        full[at + d] = x / (norm * (HEAD_DIM as f32).sqrt());
                    }
                    if norm_nope > 0.0 && !is_rope(d) {
                        nope[at + d] = x / (norm_nope * (nope_dims as f32).sqrt());
                    }
                }
            }
        }
        Ok(Self {
            tokens,
            full: Tensor::from_vec(full, (tokens, WIDTH), &Device::Cpu)?.t()?,
            nope: Tensor::from_vec(nope, (tokens, WIDTH), &Device::Cpu)?.t()?,
        })
    }
}

/// A section's readings against one probe.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct QkScore {
    pub tok: f32,
    pub chunk: f32,
    pub mean: f32,
    pub nope: f32,
}

impl QkScore {
    /// The better of two readings, field by field — a file read by its best
    /// section.
    pub fn max(self, o: Self) -> Self {
        Self {
            tok: self.tok.max(o.tok),
            chunk: self.chunk.max(o.chunk),
            mean: self.mean.max(o.mean),
            nope: self.nope.max(o.nope),
        }
    }

    /// Nothing read yet: below any cosine.
    pub fn floor() -> Self {
        Self {
            tok: -1.0,
            chunk: -1.0,
            mean: -1.0,
            nope: -1.0,
        }
    }
}

/// The probe's sign rows, `[probe token][group, head, dim]`.
pub fn probe_rows(probe: &[WideQSig]) -> candle::Result<Tensor> {
    let rows: Vec<f32> = probe.iter().flat_map(signs).collect();
    Tensor::from_vec(rows, (probe.len(), WIDTH), &Device::Cpu)
}

/// `rows` (from [`probe_rows`]) against one section's keys.
pub fn score(rows: &Tensor, keys: &SectionKeys) -> candle::Result<QkScore> {
    let n = rows.dim(0)?;
    if n == 0 || keys.tokens == 0 {
        return Ok(QkScore::floor());
    }
    let heads = (GROUPS.len() * N_KV_HEAD) as f32;
    let full: Vec<Vec<f32>> = (rows.matmul(&keys.full)? / heads as f64)?.to_vec2()?;
    let nope: Vec<Vec<f32>> = (rows.matmul(&keys.nope)? / heads as f64)?.to_vec2()?;
    let best = |m: &[Vec<f32>], r: Range<usize>| -> f32 {
        m.iter()
            .map(|row| row[r.clone()].iter().copied().fold(f32::MIN, f32::max))
            .sum::<f32>()
            / n as f32
    };
    let t = keys.tokens;
    let chunk = (0..t)
        .step_by(CHUNK)
        .map(|a| best(&full, a..(a + CHUNK).min(t)))
        .fold(f32::MIN, f32::max);
    let mean = full.iter().flatten().sum::<f32>() / (n * t) as f32;
    Ok(QkScore {
        tok: best(&full, 0..t),
        chunk,
        mean,
        nope: best(&nope, 0..t),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A signature whose read groups are all `+` except head `minus_head` of
    /// group 2, which is all `−`.
    fn sig(minus_head: usize) -> WideQSig {
        let per_head = HEAD_DIM / 64;
        let mut words = vec![0u64; SIG_GROUPS * N_KV_HEAD * per_head];
        for g in GROUPS {
            for h in 0..N_KV_HEAD {
                if g == 2 && h == minus_head {
                    continue;
                }
                let base = (g * N_KV_HEAD + h) * per_head;
                words[base..base + per_head].fill(u64::MAX);
            }
        }
        WideQSig {
            n_heads: (SIG_GROUPS * N_KV_HEAD) as u16,
            words,
        }
    }

    /// **Signs read the read groups' bits**, group 0 skipped.
    #[test]
    fn signs_read_the_read_groups() {
        let s = signs(&sig(1));
        assert_eq!(s.len(), WIDTH);
        assert!(s[..3 * HEAD_DIM].iter().all(|&x| x == 1.0));
        assert!(s[3 * HEAD_DIM..].iter().all(|&x| x == -1.0));
        assert!(readable(&sig(0)));
    }

    /// **A key along one dim reads its sign over √`HEAD_DIM`, averaged over
    /// the four heads.** One content token whose only key is 3 along dim 40 of
    /// group 1 head 0: a `+` probe reads (3 / (3 · 16)) / 4 = 1/64 every way;
    /// along a rotary dim, it is gone from the `nope` reading.
    #[test]
    fn a_key_along_one_dim_reads_its_sign() {
        let mut k = vec![0f32; WIDTH];
        k[40] = 3.0;
        let keys = SectionKeys::new(&k, 1).unwrap();
        let rows = probe_rows(&[sig(0)]).unwrap();
        let s = score(&rows, &keys).unwrap();
        assert_eq!(s.tok, 1.0 / 64.0);
        assert_eq!(s.chunk, 1.0 / 64.0);
        assert_eq!(s.mean, 1.0 / 64.0);
        // Over the 192 position-free dims: 3 / (3 · √192) / 4.
        assert_eq!(s.nope, 3.0 / (3.0 * (192f32).sqrt()) / 4.0);

        let mut k = vec![0f32; WIDTH];
        k[5] = 3.0;
        let s = score(&rows, &SectionKeys::new(&k, 1).unwrap()).unwrap();
        assert_eq!(s.nope, 0.0);
    }

    /// **Each probe token takes its best content token; a chunk only the
    /// tokens inside it.** Two probe tokens — `+` everywhere, and `−` on group
    /// 2 head 1 — against 40 content tokens whose only keys are on group 2
    /// head 1: token 3 `+`, which meets the first; token 35 `−`, which meets
    /// the second. Over the section each finds its match (1/64 each). No
    /// 32-token chunk holds both, so the best chunk serves one of them (1/64)
    /// and the other reads nothing there (0). Every pair averaged cancels.
    #[test]
    fn each_probe_token_takes_its_best_content_token() {
        let tokens = 40;
        let mut k = vec![0f32; WIDTH * tokens];
        // [group][head][token][dim]: group 2 head 1 is block 3.
        k[(3 * tokens + 3) * HEAD_DIM + 40] = 1.0;
        k[(3 * tokens + 35) * HEAD_DIM + 40] = -1.0;
        let keys = SectionKeys::new(&k, tokens).unwrap();
        let rows = probe_rows(&[sig(9), sig(1)]).unwrap();
        let s = score(&rows, &keys).unwrap();
        assert_eq!(s.tok, 1.0 / 64.0);
        assert_eq!(s.chunk, 1.0 / 128.0);
        assert_eq!(s.mean, 0.0);
    }
}
