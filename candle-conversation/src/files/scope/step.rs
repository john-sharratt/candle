//! A range's entries from its sections' hit rates
//! (`docs/placed_section_layout.md` §3.4).
//!
//! **The opening** places the mandatory sections, then the ranked sections,
//! strongest first, each that fits; the projection then orders the range by
//! relevance, the mandatory ones among the rest. **At a step after it**, a
//! section out of scope at or above the entry bar enters at once, strongest
//! first, into the positions a boundary cleared for it
//! ([`RangeScope::make_room`]): nothing placed moves for an entry, and the
//! next boundary takes it to its rank. A step's decision is the layout the
//! next step reads.

use super::bars::Bars;
use super::range_scope::RangeScope;
use crate::files::key::{FileKey, SectionKey};

/// A section that may enter: its key, its positions, and where it sits in its
/// file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub key: SectionKey,
    pub tokens: usize,
    /// The file it is a section of.
    pub file: FileKey,
    /// Its first line in the file.
    pub first: u32,
    /// Its file's head ([`super::Entry::head`]).
    pub head: bool,
}

impl Candidate {
    /// A section that is a file of its own: the file keyed as the section,
    /// line 1. What a test of the range's moves that are not a file's places
    /// its sections as.
    #[cfg(test)]
    pub fn alone(key: SectionKey, tokens: usize) -> Candidate {
        Candidate {
            key,
            tokens,
            file: FileKey(key.0),
            first: 1,
            head: false,
        }
    }
}

impl RangeScope {
    /// Open an empty range on `mandatory` — in their order — then `ranked`,
    /// strongest first: each that fits in what is left enters, the first at
    /// the top. The sections that entered, in order.
    pub fn open(&mut self, mandatory: &[Candidate], ranked: &[Candidate]) -> Vec<SectionKey> {
        let mut entered = Vec::new();
        for (c, is_mandatory) in mandatory
            .iter()
            .map(|c| (c, true))
            .chain(ranked.iter().map(|c| (c, false)))
        {
            if self.holds(c.key) || c.tokens > self.positions.saturating_sub(self.used()) {
                continue;
            }
            if self.enter(*c, is_mandatory).is_some() {
                entered.push(c.key);
            }
        }
        entered
    }

    /// Admit every candidate out of scope at or above the entry bar by its
    /// step `rate`, strongest first, each into the range's empty positions, so
    /// nothing placed moves or leaves for it ([`RangeScope::enter_free`]); one
    /// that does not fit them waits. The sections that entered, in order. **A
    /// section that enters brings its `group`** (`files::groups`): each of the
    /// other sections of its part of the file that fits enters behind it.
    pub fn admit(
        &mut self,
        rate: impl Fn(SectionKey) -> f32,
        locked: impl Fn(SectionKey) -> bool,
        group: impl Fn(SectionKey) -> Vec<Candidate>,
        candidates: &[Candidate],
        bars: &Bars,
    ) -> Vec<SectionKey> {
        let mut entered = Vec::new();
        let mut entering: Vec<(Candidate, f32)> = candidates
            .iter()
            .filter(|c| !self.holds(c.key))
            .map(|&c| (c, rate(c.key)))
            .filter(|&(_, r)| r >= bars.entry)
            .collect();
        entering.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.key.cmp(&b.0.key)));
        for (c, _) in entering {
            if !self.enter_free(c, &locked) {
                continue;
            }
            entered.push(c.key);
            for m in group(c.key) {
                if self.enter_free(m, &locked) {
                    entered.push(m.key);
                }
            }
        }
        entered
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(key: u64, tokens: usize) -> Candidate {
        Candidate::alone(SectionKey(key), tokens)
    }

    fn keys(s: &RangeScope) -> Vec<u64> {
        s.sections().map(|e| e.key.0).collect()
    }

    /// **The opening places the mandatory sections, then the ranked ones that
    /// fit, the first at the top**: m (30), then a (40) and c (20); b (50)
    /// does not fit the 30 left after a and is passed over.
    #[test]
    fn the_opening_places_mandatory_then_ranked_that_fit() {
        let mut s = RangeScope::new(100);
        let entered = s.open(&[c(9, 30)], &[c(1, 40), c(2, 50), c(3, 20)]);
        assert_eq!(entered, vec![SectionKey(9), SectionKey(1), SectionKey(3)]);
        assert_eq!(keys(&s), vec![9, 1, 3]);
        assert!(s.entry(SectionKey(9)).unwrap().mandatory);
    }

    /// **Candidates at or over the entry bar take the empty positions,
    /// strongest first, and nothing placed moves**: in an 80-range holding a
    /// (30) and b (20), c (900) enters in front of them, then d (850), which
    /// needs 25 of the 20 left, waits, and e (820, 15) takes it; f (799) is
    /// under the bar.
    #[test]
    fn candidates_over_the_bar_take_the_empty_positions() {
        let mut s = RangeScope::new(80);
        s.open(&[], &[c(1, 30), c(2, 20)]);
        let rate = |k: SectionKey| match k.0 {
            3 => 900.0,
            4 => 850.0,
            5 => 820.0,
            6 => 799.0,
            _ => 0.0,
        };
        let entered = s.admit(
            rate,
            |_| false,
            |_| Vec::new(),
            &[c(6, 1), c(5, 15), c(4, 25), c(3, 10)],
            &Bars::DEFAULT,
        );
        assert_eq!(entered, vec![SectionKey(3), SectionKey(5)]);
        assert_eq!(keys(&s), vec![1, 2, 3, 5]);
    }

    /// A section of file 7 starting at line `first`.
    fn of7(key: u64, tokens: usize, first: u32) -> Candidate {
        Candidate {
            key: SectionKey(key),
            tokens,
            file: FileKey(7),
            first,
            head: false,
        }
    }

    /// **A section that enters brings its group, each member that fits**: in a
    /// 100-range holding a (30), file 7's section 2 (20) enters and brings 1
    /// (20) and 3 (20); 4 (20) finds 10 left and waits.
    #[test]
    fn a_section_that_enters_brings_its_group() {
        let mut s = RangeScope::new(100);
        s.open(&[], &[c(1, 30)]);
        let group = |k: SectionKey| match k.0 {
            12 => vec![of7(11, 20, 1), of7(13, 20, 401), of7(14, 20, 601)],
            _ => Vec::new(),
        };
        let entered = s.admit(
            |_| 900.0,
            |_| false,
            group,
            &[of7(12, 20, 201)],
            &Bars::DEFAULT,
        );
        assert_eq!(
            entered,
            vec![SectionKey(12), SectionKey(11), SectionKey(13)]
        );
        assert_eq!(keys(&s), vec![1, 12, 11, 13]);
    }
}
