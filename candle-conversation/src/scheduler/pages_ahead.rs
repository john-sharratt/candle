//! The index pages of everything one pass seals, read off the card together.
//!
//! A turn or a section is sealed one at a time, and its index pages are read back from
//! the card as part of it. Each read waits for the device's stream, so a pass that seals
//! several would wait once for each. The pass reads them all first, behind one wait
//! (`ManagedBatchedModel::seal_positional_tail_spans`, `seal_positional_states`), and
//! each seal takes its own from here.
//!
//! What is here is only what its seal would read itself: a seal that finds nothing of its
//! own, or a turn whose width is not the one read, reads for itself. The pass drops what
//! no seal took before it ends, since the slots go on to hold something else.

use std::collections::HashMap;

use super::*;

/// A turn's index pages in order, each with the tokens it covers.
pub(super) type TurnPages = Vec<(usize, Vec<u8>)>;

/// What the pass under way read ahead of its seals, by slot.
#[derive(Default)]
pub(super) struct PagesAhead {
    /// The tokens of the turn each was read for, and its pages.
    turns: HashMap<usize, (usize, candle::Result<TurnPages>)>,
    /// A section's one page, `None` where the model holds no state for its slot.
    sections: HashMap<usize, candle::Result<Option<Vec<u8>>>>,
}

impl PagesAhead {
    /// The pages read for the turn of `tokens` tokens on `slot`. What was read for
    /// another width is dropped.
    fn take_turn(&mut self, slot: usize, tokens: usize) -> Option<candle::Result<TurnPages>> {
        self.turns
            .remove(&slot)
            .filter(|(read, _)| *read == tokens)
            .map(|(_, pages)| pages)
    }
}

impl Scheduler {
    /// Read the index pages of the `turns` this pass seals, each the last `tokens` of its
    /// slot.
    pub(super) fn read_turn_pages_ahead(&mut self, turns: &[(usize, usize)]) {
        if turns.is_empty() {
            return;
        }
        match self.model.seal_positional_tail_spans(turns) {
            Ok(read) => {
                self.pages_ahead.turns = turns
                    .iter()
                    .zip(read)
                    .map(|(&(slot, tokens), pages)| (slot, (tokens, pages)))
                    .collect();
            }
            Err(e) => tracing::warn!(
                turns = turns.len(),
                "the turns' index pages were not read together ({e}); each seal reads its own"
            ),
        }
    }

    /// Close and read the index of each slot in `slots`, whose section this pass seals.
    pub(super) fn read_section_pages_ahead(&mut self, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        match self.model.seal_positional_states(slots) {
            Ok(read) => self.pages_ahead.sections = slots.iter().copied().zip(read).collect(),
            Err(e) => tracing::warn!(
                sections = slots.len(),
                "the sections' index pages were not read together ({e}); each seal reads its own"
            ),
        }
    }

    /// Drop what no seal of the pass took.
    pub(super) fn end_pages_ahead(&mut self) {
        self.pages_ahead = PagesAhead::default();
    }

    /// The index pages of the turn of `tokens` tokens that ends `slot`.
    pub(super) fn turn_pages(&mut self, slot: usize, tokens: usize) -> candle::Result<TurnPages> {
        match self.pages_ahead.take_turn(slot, tokens) {
            Some(pages) => pages,
            None => self.model.seal_positional_tail_span(slot, tokens),
        }
    }

    /// The index page of the section on `slot`.
    pub(super) fn section_page(&mut self, slot: usize) -> candle::Result<Option<Vec<u8>>> {
        match self.pages_ahead.sections.remove(&slot) {
            Some(page) => page,
            None => self.model.seal_positional_state(slot),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A turn takes the pages read for it, once; a turn of another width than was read
    /// takes none and the stale read is gone.
    #[test]
    fn a_turn_takes_only_the_pages_read_for_its_width() {
        let mut ahead = PagesAhead::default();
        ahead.turns.insert(3, (40, Ok(vec![(40, vec![7u8])])));
        ahead.turns.insert(4, (40, Ok(vec![(40, vec![8u8])])));

        let taken = ahead.take_turn(3, 40).expect("read").expect("pages");
        assert_eq!(taken, vec![(40, vec![7u8])]);
        assert!(ahead.take_turn(3, 40).is_none(), "taken once");

        assert!(ahead.take_turn(4, 41).is_none(), "another width");
        assert!(ahead.take_turn(4, 40).is_none(), "dropped with the miss");
    }
}
