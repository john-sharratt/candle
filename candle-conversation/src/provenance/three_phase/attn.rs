//! Attention summarised: what a run of keys gives each query token
//! (`docs/provenance_selection_v2.md` §6.3, §6.6).
//!
//! For a query `q` at one (signed layer, KV head) — a layer-head — a key's
//! logit is `q · k / √d` times a temperature, and its weight is the logit's
//! softmax over every key of the pool. So a run of keys — a section, a file —
//! needs only its own log-sum-exp per (temperature, layer-head, query token) to
//! be placed in any pool later: the pool's is the log-sum-exp of its runs'.
//! The hardest single key (`max`) is kept beside it, the no-softmax reading.
//!
//! [`AttnAcc`] builds a summary a run of logits at a time, an online softmax:
//! each (layer-head, query token) keeps its largest scaled logit so far, and
//! each temperature its sum of `exp` against that largest, rescaled when a run
//! raises it. A run of any length costs its exponentials and no logarithm.

use super::exp_sum::{exp_sum, row_max};

/// Temperatures, as multiples of `1 / √d`.
pub const TEMPS: [f32; 5] = [1.0, 2.0, 4.0, 8.0, 16.0];

/// What a run of keys gives `n` query tokens at `lh` layer-heads: for every
/// (temperature, layer-head, query token) the log-sum-exp of its logits, and
/// for every (layer-head, query token) its largest logit at unit temperature.
#[derive(Debug, Clone, PartialEq)]
pub struct Attn {
    pub n: usize,
    pub lh: usize,
    /// Keys the run holds.
    pub tokens: usize,
    /// `[temp][lh][query token]`.
    pub lse: Vec<f32>,
    /// `[lh][query token]`.
    pub max: Vec<f32>,
}

/// `log(exp(a) + exp(b))`, exact at either end of the range.
pub fn log_add(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

impl Attn {
    /// Nothing attended, for `n` query tokens at `lh` layer-heads.
    pub fn empty(n: usize, lh: usize) -> Self {
        Self {
            n,
            lh,
            tokens: 0,
            lse: vec![f32::NEG_INFINITY; TEMPS.len() * lh * n],
            max: vec![f32::NEG_INFINITY; lh * n],
        }
    }

    pub fn lse_at(&self, temp: usize, lh: usize, i: usize) -> f32 {
        self.lse[(temp * self.lh + lh) * self.n + i]
    }

    pub fn max_at(&self, lh: usize, i: usize) -> f32 {
        self.max[lh * self.n + i]
    }

    /// `other`'s keys folded in: the summary of both runs together.
    pub fn merge(&mut self, other: &Attn) {
        self.tokens += other.tokens;
        for (a, &b) in self.lse.iter_mut().zip(&other.lse) {
            *a = log_add(*a, b);
        }
        for (a, &b) in self.max.iter_mut().zip(&other.max) {
            *a = a.max(b);
        }
    }
}

/// An [`Attn`] built up a run of logits at a time, at the temperatures it is
/// asked for — the others left empty.
pub struct AttnAcc {
    n: usize,
    lh: usize,
    tokens: usize,
    /// `1 / √d`.
    scale: f32,
    temps: Vec<usize>,
    /// `[lh][query token]`: the largest scaled logit so far.
    max: Vec<f32>,
    /// `[temp][lh][query token]`: `Σ exp(x · T − max · T)` so far.
    sums: Vec<f32>,
}

impl AttnAcc {
    /// Nothing attended yet, for `n` query tokens at `lh` layer-heads of
    /// `head_dim` dims, at the temperatures `temps` (indices into [`TEMPS`]).
    pub fn new(n: usize, lh: usize, head_dim: usize, temps: Vec<usize>) -> Self {
        Self {
            n,
            lh,
            tokens: 0,
            scale: 1.0 / (head_dim as f32).sqrt(),
            temps,
            max: vec![f32::NEG_INFINITY; lh * n],
            sums: vec![0.0; TEMPS.len() * lh * n],
        }
    }

    /// `tokens` more keys attended.
    pub fn keys(&mut self, tokens: usize) {
        self.tokens += tokens;
    }

    /// Query token `i`'s raw logits `q · k` at layer-head `lh` against a run of
    /// keys, folded in at every temperature asked for.
    pub fn add(&mut self, lh: usize, i: usize, row: &[f32]) {
        if row.is_empty() {
            return;
        }
        let n = self.n;
        let at = lh * n + i;
        let old = self.max[at];
        let new = old.max(row_max(row) * self.scale);
        self.max[at] = new;
        for &ti in &self.temps {
            let temp = TEMPS[ti];
            let s_at = (ti * self.lh + lh) * n + i;
            let carried = if old == new {
                self.sums[s_at]
            } else if old == f32::NEG_INFINITY {
                0.0
            } else {
                self.sums[s_at] * ((old - new) * temp).exp()
            };
            self.sums[s_at] = carried + exp_sum(row, self.scale * temp, new * temp);
        }
    }

    pub fn finish(self) -> Attn {
        let mut attn = Attn::empty(self.n, self.lh);
        attn.tokens = self.tokens;
        for &ti in &self.temps {
            let temp = TEMPS[ti];
            for at in 0..self.lh * self.n {
                let s_at = ti * self.lh * self.n + at;
                if self.max[at] != f32::NEG_INFINITY {
                    attn.lse[s_at] = self.max[at] * temp + self.sums[s_at].ln();
                }
            }
        }
        attn.max = self.max;
        attn
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [usize; 5] = [0, 1, 2, 3, 4];

    fn close(a: &[f32], b: &[f32]) {
        for (x, y) in a.iter().zip(b) {
            assert!(
                (x - y).abs() <= 1e-5 * x.abs().max(1.0) || (x.is_infinite() && y.is_infinite()),
                "{x} against {y}"
            );
        }
    }

    /// **`log_add` is exact where one side is empty**, and symmetric.
    #[test]
    fn log_add_is_exact_where_one_side_is_empty() {
        assert_eq!(log_add(f32::NEG_INFINITY, 1.5), 1.5);
        assert_eq!(log_add(2.0, f32::NEG_INFINITY), 2.0);
        assert_eq!(log_add(0.0, 0.0), 2f32.ln());
    }

    /// **A run's log-sum-exp is over its keys, its max its hardest one.** Two
    /// keys, logits 16/16 = 1 and 0 at a head of 256 dims: at unit temperature
    /// the lse is 1 + ln(1 + e⁻¹), the max 1; at ×2, 2 + ln(1 + e⁻²).
    #[test]
    fn a_runs_lse_is_over_its_keys() {
        let mut acc = AttnAcc::new(1, 1, 256, ALL.to_vec());
        acc.keys(2);
        acc.add(0, 0, &[16.0, 0.0]);
        let a = acc.finish();
        assert!((a.lse_at(0, 0, 0) - (1.0 + (1.0 + (-1f32).exp()).ln())).abs() < 1e-6);
        assert!((a.lse_at(1, 0, 0) - (2.0 + (1.0 + (-2f32).exp()).ln())).abs() < 1e-6);
        assert_eq!(a.max_at(0, 0), 1.0);
        assert_eq!(a.tokens, 2);
    }

    /// **A run attended a piece at a time is the run attended at once**, and
    /// two runs' summaries merged are the runs attended together: logits 16,
    /// 0, 32 in one call, in two, and as two merged summaries.
    #[test]
    fn pieces_and_merges_are_the_run_at_once() {
        let mut once = AttnAcc::new(1, 1, 256, ALL.to_vec());
        once.keys(3);
        once.add(0, 0, &[16.0, 0.0, 32.0]);
        let once = once.finish();
        let mut pieces = AttnAcc::new(1, 1, 256, ALL.to_vec());
        pieces.keys(3);
        pieces.add(0, 0, &[16.0]);
        pieces.add(0, 0, &[0.0, 32.0]);
        let pieces = pieces.finish();
        assert_eq!(once.max, pieces.max);
        close(&once.lse, &pieces.lse);
        let mut a = AttnAcc::new(1, 1, 256, ALL.to_vec());
        a.keys(1);
        a.add(0, 0, &[16.0]);
        let mut b = AttnAcc::new(1, 1, 256, ALL.to_vec());
        b.keys(2);
        b.add(0, 0, &[0.0, 32.0]);
        let mut merged = a.finish();
        merged.merge(&b.finish());
        assert_eq!(merged.tokens, 3);
        assert_eq!(merged.max, once.max);
        close(&merged.lse, &once.lse);
    }

    /// **A temperature not asked for is left empty**; the max is kept always.
    #[test]
    fn a_temperature_not_asked_for_is_empty() {
        let mut one = AttnAcc::new(1, 2, 256, vec![4]);
        one.add(1, 0, &[16.0]);
        let one = one.finish();
        assert!(one.lse_at(4, 1, 0).is_finite());
        assert!(one.lse_at(0, 1, 0).is_infinite());
        assert!(
            one.lse_at(4, 0, 0).is_infinite(),
            "layer-head 0 saw nothing"
        );
        assert_eq!(one.max_at(1, 0), 1.0);
    }
}
