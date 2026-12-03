//! Phase 2's section summaries (`docs/provenance_selection_v2.md` §6, §9.10)
//! from the reverse passes over a pool (`GalleryArena::reverse_scan`): for a
//! question, a turn's [`Attn`] over the question's keys — its "query tokens"
//! are the keys — at every signed layer and head.
//!
//! The passes give, for key `j`, layer `l`, turn `c` and head `h`, the largest
//! logit `m` and at each temperature `T` the sum `Σ exp(T · (y − m))`; the
//! turn's log-sum-exp at `T` is then `T · m + ln Σ`.

use std::ops::Range;

use super::attn::{Attn, TEMPS};
use crate::provenance::sig_v2::SIG_LAYERS;

/// The shape of the passes' output: `max` is `[key][layer][turn][head]`,
/// `sums` `[temp][key][layer][turn][head]`, the temperatures `temps` (indices
/// into [`TEMPS`]) in the order they ran.
pub struct ReverseShape<'a> {
    pub max: &'a [f32],
    pub sums: &'a [f32],
    pub temps: &'a [usize],
    pub keys: usize,
    pub turns: usize,
    pub heads: usize,
}

impl ReverseShape<'_> {
    fn at(&self, key: usize, layer: usize, turn: usize, head: usize) -> usize {
        ((key * SIG_LAYERS + layer) * self.turns + turn) * self.heads + head
    }

    /// Turn `turn`'s summary over the question whose keys are `keys`, the
    /// turn holding `tokens`. A temperature that did not run is left empty.
    pub fn summary(&self, keys: Range<usize>, turn: usize, tokens: usize) -> Attn {
        let lh = SIG_LAYERS * self.heads;
        let n = keys.len();
        let mut a = Attn::empty(n, lh);
        a.tokens = tokens;
        let width = self.keys * SIG_LAYERS * self.turns * self.heads;
        for (j, key) in keys.enumerate() {
            for l in 0..SIG_LAYERS {
                for h in 0..self.heads {
                    let at = self.at(key, l, turn, h);
                    let m = self.max[at];
                    let lhi = l * self.heads + h;
                    a.max[lhi * n + j] = m;
                    if m == f32::NEG_INFINITY {
                        continue;
                    }
                    for (k, &ti) in self.temps.iter().enumerate() {
                        let s = self.sums[k * width + at];
                        a.lse[(ti * lh + lhi) * n + j] = TEMPS[ti] * m + s.ln();
                    }
                }
            }
        }
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A turn's summary reads its own keys, layers and heads**: two keys,
    /// two turns, two heads, temperatures ×1 and ×4 run. Key 1, layer 2,
    /// turn 1, head 0 has max 0.5 and sums 3 (×1) and 2 (×4): its lse is
    /// 0.5 + ln 3 at ×1 and 4 · 0.5 + ln 2 at ×4; ×2 did not run.
    #[test]
    fn a_turns_summary_reads_its_own_cells() {
        let (keys, turns, heads) = (2usize, 2usize, 2usize);
        let width = keys * SIG_LAYERS * turns * heads;
        let mut max = vec![f32::NEG_INFINITY; width];
        let mut sums = vec![0f32; 2 * width];
        let shape_at =
            |k: usize, l: usize, c: usize, h: usize| ((k * SIG_LAYERS + l) * turns + c) * heads + h;
        let at = shape_at(1, 2, 1, 0);
        max[at] = 0.5;
        sums[at] = 3.0;
        sums[width + at] = 2.0;
        let temps = [0usize, 2];
        let shape = ReverseShape {
            max: &max,
            sums: &sums,
            temps: &temps,
            keys,
            turns,
            heads,
        };
        let a = shape.summary(1..2, 1, 40);
        assert_eq!((a.n, a.lh, a.tokens), (1, 6, 40));
        let lhi = 2 * heads;
        assert_eq!(a.max_at(lhi, 0), 0.5);
        assert_eq!(a.lse_at(0, lhi, 0), 0.5 + 3f32.ln());
        assert_eq!(a.lse_at(2, lhi, 0), 4.0 * 0.5 + 2f32.ln());
        assert!(a.lse_at(1, lhi, 0).is_infinite(), "×2 did not run");
        assert!(
            a.lse_at(0, 0, 0).is_infinite(),
            "no token at layer 0, head 0"
        );
    }
}
