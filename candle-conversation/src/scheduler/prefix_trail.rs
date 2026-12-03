//! Where a section ingest's prefix put the K/V and the index, piece by piece.
//!
//! The K/V and the index advance over the same pieces by separate calls — a
//! section's chunks and its page, a hole on each side — and a piece that moves
//! one further than the other leaves every query after it off its K/V: a query
//! lands in a hole the index made, or the K/V runs past the index. The
//! failure surfaces only at the first select, with a position and nothing of
//! the piece that caused it. The trail records, for each piece, the position
//! the K/V reaches past it and where the index stands after it, so a prefix
//! whose two sides end apart names the piece where they parted.

use crate::projection::PrefixItem;

/// One piece placed: what it was, the position the K/V reaches past it, and
/// the index's coverage after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Placed {
    item: PrefixItem,
    kv: usize,
    index: Option<usize>,
}

#[derive(Debug, Default)]
pub(super) struct PrefixTrail {
    placed: Vec<Placed>,
    kv: usize,
}

impl PrefixTrail {
    /// `item` took `tokens` positions of K/V; the index now covers `index`.
    pub(super) fn placed(&mut self, item: PrefixItem, tokens: usize, index: Option<usize>) {
        self.kv += tokens;
        self.placed.push(Placed {
            item,
            kv: self.kv,
            index,
        });
    }

    /// `None` when the K/V ended at `kv`, the index at `index`, and every
    /// piece agrees with both; otherwise the first piece after which the index
    /// stood elsewhere than the K/V, and the pieces' sum against the K/V's
    /// end — the line a log names the culprit by.
    pub(super) fn parted(&self, kv: Option<usize>, index: Option<usize>) -> Option<String> {
        let first = self
            .placed
            .iter()
            .enumerate()
            .find(|(_, p)| p.index != Some(p.kv));
        if first.is_none() && kv == Some(self.kv) && index == kv {
            return None;
        }
        let at = match first {
            Some((i, p)) => format!(
                "piece {i} of {} ({:?}) left the K/V at {} and the index at {:?}",
                self.placed.len(),
                p.item,
                p.kv,
                p.index
            ),
            None => "every piece agreed".to_string(),
        };
        Some(format!(
            "{at}; the pieces sum to {}, the K/V ended at {kv:?}, the index at {index:?}",
            self.kv
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::SectionId;

    /// **A prefix whose sides agree says nothing**: 10 tokens, a hole of 4,
    /// 6 tokens — both sides at 10, 14, 20.
    #[test]
    fn a_prefix_whose_sides_agree_is_silent() {
        let mut t = PrefixTrail::default();
        t.placed(PrefixItem::Section(SectionId::new(1)), 10, Some(10));
        t.placed(PrefixItem::Hole(4), 4, Some(14));
        t.placed(PrefixItem::Section(SectionId::new(2)), 6, Some(20));
        assert_eq!(t.parted(Some(20), Some(20)), None);
    }

    /// **The first piece the index overshoots is named**: section 2's page
    /// covers 11 where its K/V holds 6, so the index stands at 25 against 20,
    /// and every piece after it inherits the 5.
    #[test]
    fn the_piece_the_index_overshoots_is_named() {
        let mut t = PrefixTrail::default();
        t.placed(PrefixItem::Section(SectionId::new(1)), 10, Some(10));
        t.placed(PrefixItem::Section(SectionId::new(2)), 6, Some(21));
        t.placed(PrefixItem::Hole(4), 4, Some(25));
        assert_eq!(
            t.parted(Some(20), Some(25)).unwrap(),
            "piece 1 of 3 (Section(SectionId(2))) left the K/V at 16 and the index at Some(21); \
             the pieces sum to 20, the K/V ended at Some(20), the index at Some(25)"
        );
    }

    /// **A K/V that ends off the pieces' sum is reported though every piece
    /// agreed**: the injection, not a page, moved it.
    #[test]
    fn a_kv_off_the_pieces_sum_is_reported() {
        let mut t = PrefixTrail::default();
        t.placed(PrefixItem::Section(SectionId::new(1)), 10, Some(10));
        assert_eq!(
            t.parted(Some(15), Some(10)).unwrap(),
            "every piece agreed; the pieces sum to 10, the K/V ended at Some(15), the index at \
             Some(10)"
        );
    }
}
