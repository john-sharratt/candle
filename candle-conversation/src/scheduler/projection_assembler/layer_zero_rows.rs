//! The K a slot's last layer-zero pass computed, kept on the slot
//! (`docs/kv_placed_unmask.md` §10.6).
//!
//! A row's fresh K at the first KV layer is a function of the tokens up to
//! it and nothing else, so a projection whose prompt is the one the last pass
//! ran, or a leading part of it, has its rows already: only the chunks the
//! rebuild put back from the store need writing, and no pass runs. A prompt
//! that differs from the last one at row `r` has every row before `r` the same
//! and every row from `r` on changed, so the slot's chunks holding the last
//! pass's K are written again only from the one holding row `r`.
//!
//! The rows are kept in the dims that never rotate and as F16 — the type of
//! the copy's bands, so a row is written as it would have been from the pass.

use std::collections::HashSet;
use std::sync::Arc;

use half::f16;

/// A pass's prompt and its K in the flat dims.
#[derive(Debug, PartialEq)]
struct Rows {
    tokens: Vec<u32>,
    /// The flat dims of a head, in order.
    dims: Vec<usize>,
    /// `[head][row · dims.len() + j]`: row `row`'s value in dim `dims[j]`.
    heads: Vec<Vec<f16>>,
}

/// The last pass's prompt and its K in the flat dims, and which of the slot's
/// chunks hold it. The rows are shared: a fork's slot holds the chunks its
/// parent's does, and starts from the same rows.
#[derive(Debug, Clone, PartialEq)]
pub(in super::super) struct FreshRows {
    rows: Arc<Rows>,
    /// The chunks of the slot's copy holding this K, by [`super::layer_zero`]'s
    /// key of their K bands.
    ours: HashSet<u64>,
}

impl FreshRows {
    /// The rows of `tokens`, from a pass's K `[head][row · head_dim]`, kept
    /// in the dims `flat` marks.
    pub(super) fn new(tokens: Vec<u32>, pass: &[Vec<f32>], flat: &[bool], head_dim: usize) -> Self {
        let dims: Vec<usize> = (0..head_dim).filter(|&d| flat[d]).collect();
        let heads = pass
            .iter()
            .map(|head| {
                head.chunks(head_dim)
                    .flat_map(|row| dims.iter().map(|&d| f16::from_f32(row[d])))
                    .collect()
            })
            .collect();
        Self {
            rows: Arc::new(Rows {
                tokens,
                dims,
                heads,
            }),
            ours: HashSet::new(),
        }
    }

    /// The rows the pass ran.
    pub(super) fn rows(&self) -> usize {
        self.rows.tokens.len()
    }

    /// Whether every row of `tokens` is kept: they are the pass's prompt or
    /// a leading part of it.
    pub(super) fn covers(&self, tokens: &[u32]) -> bool {
        let kept = &self.rows.tokens;
        kept.len() >= tokens.len() && kept[..tokens.len()] == *tokens
    }

    /// How many leading rows `tokens` shares with the pass's prompt: every
    /// row before it has the K kept.
    pub(super) fn agreement(&self, tokens: &[u32]) -> usize {
        self.rows
            .tokens
            .iter()
            .zip(tokens)
            .take_while(|(a, b)| a == b)
            .count()
    }

    /// The flat dims of a head, in order.
    pub(super) fn dims(&self) -> &[usize] {
        &self.rows.dims
    }

    /// Head `head`'s value at row `row` in dim `dims()[j]`.
    pub(super) fn value(&self, head: usize, row: usize, j: usize) -> f32 {
        self.rows.heads[head][row * self.rows.dims.len() + j].to_f32()
    }

    /// Whether the slot's chunk keyed `key` holds this K.
    pub(super) fn holds(&self, key: u64) -> bool {
        self.ours.contains(&key)
    }

    /// The slot's chunks holding this K, after a copy was installed.
    pub(super) fn set_holders(&mut self, ours: HashSet<u64>) {
        self.ours = ours;
    }

    /// The pass's rows run again over `tokens`, keeping the chunks that hold
    /// the old ones: the rows they agree on are the same.
    pub(super) fn replaced_by(self, mut next: FreshRows) -> FreshRows {
        next.ours = self.ours;
        next
    }
}

/// The chunks of a slot's prompt to write, by their place in `spans` — each
/// one's rows `[start, end)` and whether it holds the kept K: one that does
/// not holds the stored K and is written; one that does is written only when
/// it holds a row at or past `agree`, the first row whose prompt changed.
pub(super) fn chunks_to_write(spans: &[(usize, usize, bool)], agree: usize) -> Vec<usize> {
    spans
        .iter()
        .enumerate()
        .filter(|(_, &(_, end, ours))| !ours || end > agree)
        .map(|(i, _)| i)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two heads of 4 dims, dims 1 and 3 flat, over three rows.
    fn kept() -> FreshRows {
        let head0 = vec![
            0., 1., 2., 3., //
            4., 5., 6., 7., //
            8., 9., 10., 11.,
        ];
        let head1: Vec<f32> = head0.iter().map(|v| v + 100.).collect();
        FreshRows::new(
            vec![7, 8, 9],
            &[head0, head1],
            &[false, true, false, true],
            4,
        )
    }

    /// **The rows are kept in the flat dims, head by head and row by row.**
    #[test]
    fn the_rows_are_kept_in_the_flat_dims() {
        let k = kept();
        assert_eq!(k.dims(), &[1, 3]);
        assert_eq!(k.rows(), 3);
        assert_eq!(
            (0..3)
                .flat_map(|r| [k.value(0, r, 0), k.value(0, r, 1)])
                .collect::<Vec<_>>(),
            vec![1., 3., 5., 7., 9., 11.]
        );
        assert_eq!(k.value(1, 2, 1), 111.);
    }

    /// **A row is kept as F16 rounds it**: 1/3 is 0x3555 in F16, 0.33325195.
    #[test]
    fn a_row_is_kept_as_f16_rounds_it() {
        let k = FreshRows::new(vec![1], &[vec![1. / 3.]], &[true], 1);
        assert_eq!(k.value(0, 0, 0), 0.333_251_95);
    }

    /// **The kept rows cover the prompt and any leading part of it, and
    /// nothing longer or different.**
    #[test]
    fn the_rows_cover_a_leading_part() {
        let k = kept();
        assert!(k.covers(&[7, 8, 9]));
        assert!(k.covers(&[7, 8]));
        assert!(k.covers(&[]));
        assert!(!k.covers(&[7, 8, 9, 10]));
        assert!(!k.covers(&[7, 0, 9]));
    }

    /// **The agreement is the leading rows two prompts share.**
    #[test]
    fn the_agreement_is_the_shared_lead() {
        let k = kept();
        assert_eq!(k.agreement(&[7, 8, 9, 10]), 3);
        assert_eq!(k.agreement(&[7, 8, 0]), 2);
        assert_eq!(k.agreement(&[0]), 0);
        assert_eq!(k.agreement(&[]), 0);
    }

    /// **A pass run again keeps the old holders**: their rows before the
    /// agreement are the new pass's too.
    #[test]
    fn a_pass_run_again_keeps_its_holders() {
        let mut old = kept();
        old.set_holders(HashSet::from([4, 5]));
        let next = old.replaced_by(FreshRows::new(vec![1], &[vec![0.]], &[true], 1));
        assert!(next.holds(4) && next.holds(5) && !next.holds(6));
        assert_eq!(next.rows(), 1);
    }

    /// **A chunk is written when it holds the stored K, or the kept K at or
    /// past the first changed row**: rows 0–32, 32–64, 64–70 and 70–96, the
    /// prompt changed from row 64 on; the first two hold the kept K, the third
    /// holds it and changed, the fourth holds the stored K. With nothing
    /// changed (agreement 96) only the stored one is written.
    #[test]
    fn a_chunk_is_written_when_stored_or_changed() {
        let spans = [
            (0, 32, true),
            (32, 64, true),
            (64, 70, true),
            (70, 96, false),
        ];
        assert_eq!(chunks_to_write(&spans, 64), vec![2, 3]);
        assert_eq!(chunks_to_write(&spans, 40), vec![1, 2, 3]);
        assert_eq!(chunks_to_write(&spans, 96), vec![3]);
        assert_eq!(chunks_to_write(&spans, 0), vec![0, 1, 2, 3]);
    }
}
