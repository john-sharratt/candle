//! ranking and the sign and distribution statistics the sections report.
//!
//! What the sections score with: `Acc` counts Top-1 and Top-5 hits,
//! `rank_tool` ranks a tool in a score map, `sign_pack`, `sign_match` and
//! `xor_pop_head` compare sign signatures by popcount, and `mean_std`,
//! `cohens_d` and `pct_of` summarise a distribution.

use super::*;

/// A sub-selection of a band vector — one routing-band layer or one KV head.
#[derive(Clone, Copy)]
pub(super) enum Sel {
    Layer(usize),
    Head(usize),
}

#[derive(Default, Clone, Copy)]
pub(super) struct Acc {
    pub(super) n: usize,
    pub(super) t1: usize,
    pub(super) t5: usize,
}

impl Acc {
    pub(super) fn add(&mut self, rank: Option<usize>) {
        self.n += 1;
        if let Some(r) = rank {
            if r == 0 {
                self.t1 += 1;
            }
            if r < 5 {
                self.t5 += 1;
            }
        }
    }
}

/// Rank `tool` in a per-tool score map (descending score).
pub(super) fn rank_tool(per: &HashMap<&str, f32>, tool: &str) -> Option<usize> {
    let mut v: Vec<(&str, f32)> = per.iter().map(|(k, vv)| (*k, *vv)).collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    v.iter().position(|(t, _)| *t == tool)
}

/// Pack a band's per-dimension signs into u64 words (bit i set ⇔ dim i ≥ 0) for
/// XOR+popcount Hamming — the RAW BDP signature, `sign(K)`, no rotation.
pub(super) fn sign_pack(b: &[f32]) -> Vec<u64> {
    let mut w = vec![0u64; b.len().div_ceil(64)];
    for (i, &x) in b.iter().enumerate() {
        if x >= 0.0 {
            w[i / 64] |= 1u64 << (i % 64);
        }
    }
    w
}

/// One token's matching sign bits vs a def over `dims` dimensions (`dims −
/// Hamming`) — the per-token XOR-popcount the §21.2 readout sums across tokens.
pub(super) fn sign_match(a: &[u64], b: &[u64], dims: usize) -> f32 {
    let diff: u32 = a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum();
    (dims as u32 - diff) as f32
}

/// Per-head XOR popcount (Hamming) from a flat band-order signature. The band is
/// `[layer][head(128)]`, and `l·512 + h·128` is always 64-aligned, so head `h`'s
/// bits are the u64 words `{l·8 + h·2, +1}` per layer (PER_LAYER_DIM=512=8 words,
/// HEAD_DIM=128=2 words). Used by §23's per-head distribution split.
pub(super) fn xor_pop_head(a: &[u64], b: &[u64], h: usize) -> u32 {
    const LW: usize = PER_LAYER_DIM / 64; // 8 words per layer
    const HW: usize = HEAD_DIM / 64; // 2 words per head
    let nlayers = a.len() / LW;
    let mut diff = 0u32;
    for l in 0..nlayers {
        let base = l * LW + h * HW;
        for w in 0..HW {
            diff += (a[base + w] ^ b[base + w]).count_ones();
        }
    }
    diff
}

/// (mean, population std) of a slice.
pub(super) fn mean_std(v: &[f32]) -> (f32, f32) {
    let n = v.len() as f32;
    if n == 0.0 {
        return (0.0, 0.0);
    }
    let m = v.iter().sum::<f32>() / n;
    let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / n;
    (m, var.sqrt())
}

/// Cohen's d: `(mean_a − mean_b) / pooled_std`. `+` ⇒ `a` (correct) sits higher.
pub(super) fn cohens_d(a: &[f32], b: &[f32]) -> f32 {
    let (ma, sa) = mean_std(a);
    let (mb, sb) = mean_std(b);
    let pooled = (0.5 * (sa * sa + sb * sb)).sqrt().max(1e-9);
    (ma - mb) / pooled
}

/// `q`-th percentile (`q ∈ [0,1]`) of an already-sorted slice.
pub(super) fn pct_of(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((q * (sorted.len() - 1) as f32).round() as usize).min(sorted.len() - 1);
    sorted[i]
}
