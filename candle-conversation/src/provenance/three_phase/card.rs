//! Phase 3 on the card (`docs/provenance_selection_v2.md` §9.11) read as the
//! summaries the formulas take.
//!
//! The card attends one signed layer, L43, over its Q2_K K pages
//! (`gallery_arena::forward`) and answers per (question, section) pair, head and
//! query token, the largest scaled logit `m` and at each temperature `T` the sum
//! `Σ exp(T (x − m))`. The pair's [`Attn`] carries them at that layer's heads —
//! `lse = T m + ln Σ`, the max as it is — and leaves every other layer-head
//! empty.

use super::attn::{Attn, TEMPS};
use crate::provenance::gallery_arena::{PairForward, FORWARD_TEMP_VALUES};

/// The [`Attn`] of one pair: `pair` over `n` query tokens and `n_kv_head`
/// heads, the section `tokens` long, at signed layer `layer` of `layers`.
pub fn pair_attn(
    pair: &PairForward,
    n: usize,
    n_kv_head: usize,
    tokens: usize,
    layer: usize,
    layers: usize,
) -> Attn {
    debug_assert_eq!(TEMPS, FORWARD_TEMP_VALUES);
    let mut attn = Attn::empty(n, layers * n_kv_head);
    attn.tokens = tokens;
    for h in 0..n_kv_head {
        let lh = layer * n_kv_head + h;
        for i in 0..n {
            let m = pair.max[h * n + i];
            attn.max[lh * n + i] = m;
            if m == f32::NEG_INFINITY {
                continue;
            }
            for (k, &t) in TEMPS.iter().enumerate() {
                let s = pair.sums[(k * n_kv_head + h) * n + i];
                attn.lse[(k * attn.lh + lh) * n + i] = t * m + s.ln();
            }
        }
    }
    attn
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A pair's answer lands at its layer's heads, the rest empty**: two
    /// tokens, two heads, at signed layer 1 of 3; head 1 token 0 has max 2 and
    /// sums 1, e, …; its lse at ×4 is 4·2 + ln e², its max 2; layer-head 0
    /// (layer 0) is empty.
    #[test]
    fn a_pairs_answer_lands_at_its_layers_heads() {
        let (n, heads) = (2usize, 2usize);
        let mut sums = vec![1.0f32; TEMPS.len() * heads * n];
        for (k, _) in TEMPS.iter().enumerate() {
            sums[(k * heads + 1) * n] = (k as f32).exp();
        }
        let pair = PairForward {
            max: vec![0.5, 0.5, 2.0, 0.5],
            sums,
        };
        let a = pair_attn(&pair, n, heads, 40, 1, 3);
        assert_eq!((a.lh, a.tokens), (6, 40));
        assert_eq!(a.max_at(3, 0), 2.0);
        assert!((a.lse_at(2, 3, 0) - (8.0 + 2.0)).abs() < 1e-6);
        assert_eq!(a.lse_at(0, 2, 1), 0.5, "head 0 token 1: 0.5 + ln 1");
        assert_eq!(a.lse_at(0, 0, 0), f32::NEG_INFINITY);
        assert_eq!(a.max_at(5, 1), f32::NEG_INFINITY);
    }
}
