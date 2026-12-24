//! A range's entries from its sections' hit rates
//! (`docs/placed_section_layout.md` §3.4).
//!
//! **The opening** places the mandatory sections, in their order, then the
//! ranked ones that fit, the strongest beside the question
//! ([`RangeScope::fill`]). **At a step after it**, a section out of scope at or
//! above the entry bar enters at once at the top of the range, into the
//! positions a boundary cleared for it ([`RangeScope::make_room`]): nothing
//! placed leaves for an entry. A step's decision is the layout the next step
//! reads.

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
    /// Open an empty range on `mandatory`, in their order from its front, then
    /// `ranked`, strongest first ([`Self::fill`]). The mandatory sections stand
    /// at the front, the same run for every conversation, whose heads they then
    /// share. The sections that entered.
    pub fn open(&mut self, mandatory: &[Candidate], ranked: &[Candidate]) -> Vec<SectionKey> {
        let mut entered: Vec<SectionKey> = mandatory
            .iter()
            .filter(|c| self.enter(**c, true))
            .map(|c| c.key)
            .collect();
        entered.extend(self.fill(ranked));
        entered
    }

    /// Admit every candidate out of scope at or above the entry bar by its
    /// step `rate`, strongest first, each into what is free, so nothing placed
    /// leaves for it, until `room` tokens have entered: one enters while less
    /// than that has. One that does not enter waits. The sections that entered.
    /// **A section that enters brings its `group`** (`files::groups`): each of
    /// the other sections of its part of the file that fits.
    pub fn admit(
        &mut self,
        rate: impl Fn(SectionKey) -> f32,
        group: impl Fn(SectionKey) -> Vec<Candidate>,
        candidates: &[Candidate],
        bars: &Bars,
        room: usize,
    ) -> Vec<SectionKey> {
        let mut strong: Vec<(Candidate, f32)> = candidates
            .iter()
            .filter(|c| !self.holds(c.key))
            .map(|&c| (c, rate(c.key)))
            .filter(|&(_, r)| r >= bars.entry)
            .collect();
        strong.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.key.cmp(&b.0.key)));
        // What each brings enters only with it, so a section that does not fit
        // brings nothing.
        let free = self.free();
        let mut entering: Vec<Candidate> = Vec::new();
        let mut tokens = 0;
        let mut take = |c: Candidate| {
            let fits = tokens < room && tokens + c.tokens <= free;
            if fits && entering.iter().all(|e| e.key != c.key) {
                tokens += c.tokens;
                entering.push(c);
            }
            fits
        };
        for (c, _) in strong {
            if take(c) {
                for m in group(c.key).into_iter().filter(|m| !self.holds(m.key)) {
                    take(m);
                }
            }
        }
        self.fill(&entering)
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
    /// fit, the strongest at the top**: m (30), then a (40) and c (20); b (50)
    /// does not fit the 30 left after a and is passed over.
    #[test]
    fn the_opening_places_mandatory_then_ranked_that_fit() {
        let mut s = RangeScope::new(100);
        let entered = s.open(&[c(9, 30)], &[c(1, 40), c(2, 50), c(3, 20)]);
        assert_eq!(entered, vec![SectionKey(9), SectionKey(1), SectionKey(3)]);
        assert_eq!(keys(&s), vec![1, 3, 9], "m furthest from the question");
        assert!(s.entry(SectionKey(9)).unwrap().mandatory);
    }

    /// **Candidates at or over the entry bar take the empty positions,
    /// strongest first, and nothing placed moves**: in an 80-range holding a
    /// (30) and b (20), c (900) enters, then d (850), which needs 25 of the 20
    /// left, waits, and e (820, 15) takes it; f (799) is under the bar. c, the
    /// stronger, sits nearer the question.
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
            |_| Vec::new(),
            &[c(6, 1), c(5, 15), c(4, 25), c(3, 10)],
            &Bars::DEFAULT,
            usize::MAX,
        );
        assert_eq!(entered, vec![SectionKey(3), SectionKey(5)]);
        assert_eq!(keys(&s), vec![3, 5, 1, 2]);
    }

    /// **Entries stop once the step's room is taken, the strongest first**: of
    /// a (900), b (800) and c (700), 10 tokens each, 15 of room lets a in, then
    /// b, which passes it, and c waits though the range has 60 free.
    #[test]
    fn entries_stop_once_the_room_is_taken() {
        let mut s = RangeScope::new(80);
        let rate = |k: SectionKey| 1000.0 - 100.0 * k.0 as f32;
        let entered = s.admit(
            rate,
            |_| Vec::new(),
            &[c(3, 10), c(1, 10), c(2, 10)],
            &Bars {
                entry: 0.0,
                ..Bars::DEFAULT
            },
            15,
        );
        assert_eq!(entered, vec![SectionKey(1), SectionKey(2)]);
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
            group,
            &[of7(12, 20, 201)],
            &Bars::DEFAULT,
            usize::MAX,
        );
        assert_eq!(
            entered,
            vec![SectionKey(12), SectionKey(11), SectionKey(13)]
        );
        assert_eq!(keys(&s), vec![13, 12, 11, 1]);
    }
}
