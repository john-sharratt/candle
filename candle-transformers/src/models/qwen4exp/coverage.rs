//! The agreement between a sequence's QSA index and the K/V it holds.
//!
//! Every attention layer's index cache has to account for exactly the tokens
//! the sequence holds — as injected pages, skipped (unindexed) spans, completed
//! blocks, and the open block's carried rows. `IndexCache::indexed_tokens`
//! counts all four, so at the moment a wave enters, before any layer has
//! appended its rows, the two numbers are equal or the index is misplaced.
//!
//! Exact, not within a block. A cache off by fewer tokens than the compression
//! ratio still resolves every query through a block that starts somewhere else:
//! the selection names the wrong cells and the rotation it scores with is taken
//! at the wrong distance, and nothing errors. A tolerance of one block is the
//! blind spot where that failure lives.
//!
//! A sweep runs in layer windows, so the moment is per window: each KV layer is
//! checked as the window that runs it enters, before it has appended this wave's
//! rows ([`window_disagreements`]). A layer no window of the sequence runs is
//! never read by it, and is not checked.

use std::ops::Range;

/// [`coverage_disagreements`] over the KV layers `window` runs alone.
pub fn window_disagreements(
    indexed: impl IntoIterator<Item = (usize, usize)>,
    window: Range<usize>,
    held: usize,
) -> Vec<(usize, usize)> {
    coverage_disagreements(
        indexed
            .into_iter()
            .filter(|(layer, _)| window.contains(layer)),
        held,
    )
}

/// The layers whose index does not cover exactly `held` tokens, as
/// `(kv layer, tokens indexed)`, in the order given.
///
/// `indexed` is one `(kv layer, tokens indexed)` pair per attention layer.
/// Short means K/V arrived without its rows and the select refuses past the
/// identity threshold; long means rows claim positions the sequence does not
/// hold, which selects against them without erroring. Either is reported.
pub fn coverage_disagreements(
    indexed: impl IntoIterator<Item = (usize, usize)>,
    held: usize,
) -> Vec<(usize, usize)> {
    indexed
        .into_iter()
        .filter(|&(_, have)| have != held)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{coverage_disagreements, window_disagreements};

    /// A section's own prefill on its second pass: its own KV layers 0–1 hold
    /// and index the 6,144 rows the first pass wrote, and the layers above hold
    /// the section's borrowed rows with no index. Its window runs 0–1 alone, so
    /// nothing is reported; a window over the whole stack reports the rest.
    #[test]
    fn a_layer_outside_the_window_is_not_checked() {
        let indexed = [(0, 6_144), (1, 6_144), (2, 0), (3, 0)];
        assert_eq!(window_disagreements(indexed, 0..2, 6_144), Vec::new());
        assert_eq!(
            window_disagreements(indexed, 0..4, 6_144),
            vec![(2, 0), (3, 0)]
        );
    }

    /// A creep's later window is checked on its own layers, which stand at
    /// the held count while the earlier window's have appended this wave.
    #[test]
    fn a_later_window_is_checked_on_its_own_layers() {
        let indexed = [(0, 612), (1, 612), (2, 100), (3, 99)];
        assert_eq!(window_disagreements(indexed, 2..4, 100), vec![(3, 99)]);
    }

    #[test]
    fn an_index_covering_exactly_the_held_tokens_reports_nothing() {
        let indexed = [(3, 7_656), (7, 7_656), (11, 7_656)];
        assert_eq!(coverage_disagreements(indexed, 7_656), Vec::new());
    }

    /// Every offset of one to three tokens, in both directions — the band a
    /// one-block tolerance at ratio 4 let through without a word.
    #[test]
    fn an_index_off_by_less_than_a_block_is_reported() {
        let indexed = [
            (0, 100),
            (1, 99),
            (2, 98),
            (3, 97),
            (4, 101),
            (5, 102),
            (6, 103),
        ];
        assert_eq!(
            coverage_disagreements(indexed, 100),
            vec![(1, 99), (2, 98), (3, 97), (4, 101), (5, 102), (6, 103)]
        );
    }

    #[test]
    fn an_index_off_by_whole_blocks_is_reported_with_its_count() {
        let indexed = [(0, 96), (1, 100), (2, 104), (3, 0)];
        assert_eq!(
            coverage_disagreements(indexed, 100),
            vec![(0, 96), (2, 104), (3, 0)]
        );
    }

    #[test]
    fn a_sequence_holding_nothing_agrees_with_an_empty_index() {
        assert_eq!(coverage_disagreements([(0, 0), (1, 0)], 0), Vec::new());
    }
}
