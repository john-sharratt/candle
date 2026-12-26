//! The prefill rows of a wave, as the attention launches take them.
//!
//! A speculative step's verify blocks and a decode's static runs are a few rows
//! each over a whole conversation, and the prefill kernel serves a launch of
//! only such spans by fanning each row's walk of its history over up to 64
//! shards. The fan-out is the launch's, set by its widest span: with a prompt's
//! rows in the same launch the grid is already full, nothing is split, and one
//! block walks a deep row's selection alone. On BlackWorld (2026-12-26, a
//! conversation at 360K positions) an attention layer took 10.6 ms in a step
//! that carried 400 rows of a prompt and 0.9 ms in one that did not.
//!
//! So a wave holding both launches them apart: the short spans that lead, then
//! the rest. Either group reads and writes its own rows alone, so which launch
//! a span rides changes no byte of it but its own fan-out's rounding.

use std::ops::Range;

use crate::models::batched_layer::BatchedAttentionParams;
use crate::models::delta_net::TIMELINE_ROWS;

/// Consecutive prefill spans one attention launch serves.
pub struct PrefillGroup<'a> {
    /// Its spans, by their place among the wave's prefill spans.
    pub seqs: Range<usize>,
    /// Its rows, by their place among the wave's prefill rows.
    pub rows: Range<usize>,
    /// Each span's offset.
    pub offsets: &'a [usize],
    pub params: BatchedAttentionParams<'a>,
    /// Whether every span is short: verify blocks and static runs.
    pub short: bool,
}

/// Where a wave's prefill spans of `q_lens` rows are cut into launches: the
/// spans of each, and its rows. The short spans that lead — at most
/// [`TIMELINE_ROWS`] rows, which every verify block and static run is — are a
/// launch of their own when a longer one follows them. None for no span.
pub fn prefill_cuts(q_lens: &[usize]) -> Vec<(Range<usize>, Range<usize>)> {
    let lead = q_lens.iter().take_while(|&&q| q <= TIMELINE_ROWS).count();
    let rows = |r: Range<usize>| q_lens[r].iter().sum::<usize>();
    let (n, all) = (q_lens.len(), rows(0..q_lens.len()));
    if n == 0 {
        return Vec::new();
    }
    if lead == 0 || lead == n {
        return vec![(0..n, 0..all)];
    }
    let cut = rows(0..lead);
    vec![(0..lead, 0..cut), (lead..n, cut..all)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The short spans that lead a wide one launch apart**, each launch its
    /// own spans and rows, end to end.
    #[test]
    fn short_spans_ahead_of_a_wide_one_launch_apart() {
        assert_eq!(
            prefill_cuts(&[4, 3, 416, 2]),
            [(0..2, 0..7), (2..4, 7..425)]
        );
    }

    /// One launch when nothing is gained by two: a verify wave, a prompt's
    /// wave, and a wide span that leads.
    #[test]
    fn a_wave_of_one_kind_is_one_launch() {
        assert_eq!(prefill_cuts(&[4, 3, 8]), [(0..3, 0..15)]);
        assert_eq!(prefill_cuts(&[4096]), [(0..1, 0..4096)]);
        assert_eq!(prefill_cuts(&[9, 4]), [(0..2, 0..13)]);
        assert!(prefill_cuts(&[]).is_empty());
    }
}
