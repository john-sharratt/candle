//! A layer's order and massive dims, from captured Q
//! (`docs/provenance_signature_v2.md` §2).
//!
//! - **The rotary pairs come first**, pair `i` at places `i` and `i + P`, in
//!   the order the model lists them.
//! - **The other dims are ranked by information**: `E|q_d| · p_d(1 − p_d)`,
//!   where `p_d` is the share of rows in which `|q_d|` clears `τ` × its row's
//!   mean |q|. A dim large on every row carries nothing in its level bit. The
//!   best `S` are the singles, and the rest fill the fours in rank order.
//! - **A massive dim** has a mean |q| past [`MASSIVE`] × the median dim's.
//!
//! A row is one token's layer, both heads; a dim's statistics pool its heads,
//! as the level bits do.

use super::params::GroupLayout;

/// A dim past this many times the median dim's mean |q| is massive.
pub const MASSIVE: f32 = 4.0;

/// A layer's derived order (place → kernel dim) and massive dims.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerOrder {
    pub order: Vec<u16>,
    pub massive: Vec<u16>,
}

/// The median of `v`; 0 when empty.
fn median(v: &[f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(f32::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// Derive one layer's order from `rows` (each `n_kv_head × head_dim`, kernel
/// order), the model's rotary pairs `(dim, partner)` and the level threshold.
pub fn derive_layer(
    rows: &[Vec<f32>],
    head_dim: usize,
    rotary: &[(u16, u16)],
    layout: GroupLayout,
    tau: f32,
) -> LayerOrder {
    let mut mean = vec![0.0f64; head_dim];
    let mut set = vec![0usize; head_dim];
    let mut n = 0usize;
    for r in rows {
        let row_mean = r.iter().map(|x| x.abs()).sum::<f32>() / r.len().max(1) as f32;
        for head in r.chunks_exact(head_dim) {
            for (d, x) in head.iter().enumerate() {
                mean[d] += x.abs() as f64;
                set[d] += usize::from(x.abs() >= tau * row_mean);
            }
            n += 1;
        }
    }
    let n = n.max(1) as f64;
    let mean: Vec<f32> = mean.iter().map(|m| (m / n) as f32).collect();
    let info: Vec<f32> = (0..head_dim)
        .map(|d| {
            let p = (set[d] as f64 / n) as f32;
            mean[d] * p * (1.0 - p)
        })
        .collect();

    let mut order: Vec<u16> = rotary.iter().map(|&(a, _)| a).collect();
    order.extend(rotary.iter().map(|&(_, b)| b));
    let mut rest: Vec<u16> = (0..head_dim as u16)
        .filter(|d| !rotary.iter().any(|&(a, b)| a == *d || b == *d))
        .collect();
    // Most informative first; ties to the lower dim.
    rest.sort_by(|a, b| {
        info[*b as usize]
            .total_cmp(&info[*a as usize])
            .then(a.cmp(b))
    });
    order.extend(rest);
    debug_assert_eq!(order.len(), layout.head_dim());

    let m = median(&mean);
    let massive = (0..head_dim as u16)
        .filter(|&d| mean[d as usize] > MASSIVE * m)
        .collect();
    LayerOrder { order, massive }
}

/// Qwen4Exp's rotary pairs in the kernels' dim order: model dims `0..32` and
/// `32..64` rotate together, and sit at slots `0..32` and `128..160`.
pub fn kernel_rotary_pairs(pairs: usize, half: usize) -> Vec<(u16, u16)> {
    (0..pairs as u16).map(|i| (i, i + half as u16)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Pairs first, then the rest by information; a constant giant ranks
    /// last, and the dims far above the median are massive.** A head of 8,
    /// two rotary pairs and one four — built by hand, since `GroupLayout`'s
    /// rule fills 128 groups and needs a full head.
    #[test]
    fn pairs_first_then_by_information() {
        let layout = GroupLayout {
            pairs: 2,
            singles: 0,
            fours: 1,
        };
        // head_dim 8: dims 0↔4 and 1↔5 rotate; 2, 3, 6, 7 are the rest.
        // Rows of one head. Dim 7 is always 50 (massive, never informative);
        // dim 2 is large on half the rows (p = ½); dim 3 on a quarter; 6
        // never.
        let mut rows = Vec::new();
        for i in 0..4 {
            let mut r = vec![1.0f32; 8];
            r[7] = 50.0;
            if i < 2 {
                r[2] = 40.0;
            }
            if i == 0 {
                r[3] = 40.0;
            }
            rows.push(r);
        }
        let got = derive_layer(&rows, 8, &[(0, 4), (1, 5)], layout, 1.5);
        // Information: dim 2 is 20.5 · ¼, dim 3 is 10.75 · 3/16, dims 6 and 7
        // nothing (ties to the lower dim).
        assert_eq!(got.order, vec![0, 1, 4, 5, 2, 3, 6, 7]);
        // Mean |q|: 1 for five dims (the median), 20.5, 10.75 and 50.
        assert_eq!(got.massive, vec![2, 3, 7]);
    }

    /// **Qwen4Exp's rotary slots pair `i` with `i + 128`.**
    #[test]
    fn qwen4exp_rotary_slots() {
        let p = kernel_rotary_pairs(32, 128);
        assert_eq!((p[0], p[31]), ((0, 128), (31, 159)));
    }
}
