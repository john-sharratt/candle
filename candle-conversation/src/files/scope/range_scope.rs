//! A reserved range's places, top first (`docs/placed_section_layout.md`
//! §3.2).
//!
//! The top of the range is nearest the question. **What enters takes the top,
//! and nothing placed is passed or reordered**: a placed section is read under
//! a head computed behind everything placed before it
//! (`docs/section_scaffold.md`), so a section that enters last is the only one
//! whose head is to be made, and two conversations that opened alike share
//! every head of the run they have in common. Sections entering together sit by
//! file, each file's in line order, the strongest file nearest the question
//! ([`RangeScope::fill`]). A section that leaves leaves a hole where it stood,
//! which the next layout closes ([`RangeScope::compact`]); a sealed section's
//! rows are rotated where they are read, so closing it moves no K/V. Room is
//! made of the weakest sections wherever they stand
//! ([`RangeScope::make_room`]). A mandatory section never leaves.

use std::collections::HashMap;

use super::place::{Entry, Place};
use super::step::Candidate;
use crate::files::key::{FileKey, SectionKey};

/// One range's places and its size.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RangeScope {
    /// The range's positions.
    pub positions: usize,
    /// The most tokens a section's group brings with it
    /// (`docs/placed_section_layout.md` §3.5c): an eighth of the readings
    /// budget, set by the projection that lays the range out; 0, so each
    /// section enters alone, for a range no projection gave one.
    pub group_cap: usize,
    /// The places, top first: the first is nearest the question.
    places: Vec<Place>,
}

impl RangeScope {
    /// An empty range of `positions`.
    pub fn new(positions: usize) -> Self {
        Self {
            positions,
            group_cap: 0,
            places: Vec::new(),
        }
    }

    /// The places, top first.
    pub fn places(&self) -> &[Place] {
        &self.places
    }

    /// The positions the places take, holes included.
    pub fn used(&self) -> usize {
        self.places.iter().map(Place::positions).sum()
    }

    /// Whether `key` is placed.
    pub fn holds(&self, key: SectionKey) -> bool {
        self.entry(key).is_some()
    }

    /// The placed section `key`, if it is placed.
    pub fn entry(&self, key: SectionKey) -> Option<&Entry> {
        self.places
            .iter()
            .filter_map(Place::section)
            .find(|e| e.key == key)
    }

    /// The placed sections, top first.
    pub fn sections(&self) -> impl Iterator<Item = &Entry> {
        self.places.iter().filter_map(Place::section)
    }

    /// The positions no section takes, holes included.
    pub fn free(&self) -> usize {
        let held: usize = self.sections().map(|e| e.tokens).sum();
        self.positions.saturating_sub(held)
    }

    /// Enter `c` at the top, nearest the question, closing the range's holes
    /// when it needs their positions; whether it did. It does not when it is
    /// already placed or does not fit beside what is.
    pub fn enter(&mut self, c: Candidate, mandatory: bool) -> bool {
        if self.holds(c.key) || c.tokens > self.free() {
            return false;
        }
        if c.tokens > self.positions.saturating_sub(self.used()) {
            self.compact();
        }
        self.places
            .insert(0, Place::Section(entry_of(c, mandatory)));
        true
    }

    /// Enter each of `entering`, strongest first, that fits what is free with
    /// those before it, laid at the top together: by file, each file's in line
    /// order, the file whose strongest is strongest nearest the question. The
    /// sections that entered, strongest first.
    pub fn fill(&mut self, entering: &[Candidate]) -> Vec<SectionKey> {
        self.fill_over(entering, |_| None, |_| true)
    }

    /// [`Self::fill`], the weakest placed sections by `score` that nothing
    /// `keeps` leaving for one that does not fit ([`Self::make_room`]). None
    /// leaves for one that would not fit even so.
    pub fn fill_over(
        &mut self,
        entering: &[Candidate],
        score: impl Fn(SectionKey) -> Option<f32>,
        keeps: impl Fn(SectionKey) -> bool,
    ) -> Vec<SectionKey> {
        let mut taken: Vec<Candidate> = Vec::new();
        let mut tokens = 0;
        for &c in entering {
            if self.holds(c.key) || taken.iter().any(|t| t.key == c.key) {
                continue;
            }
            let need = tokens + c.tokens;
            if need > self.free() {
                let movable: usize = self
                    .sections()
                    .filter(|e| !e.mandatory && !keeps(e.key))
                    .map(|e| e.tokens)
                    .sum();
                if need > self.free() + movable {
                    continue;
                }
                self.make_room(need, &score, &keeps);
                if need > self.free() {
                    continue;
                }
            }
            tokens = need;
            taken.push(c);
        }
        let entered = taken.iter().map(|c| c.key).collect();
        // Each file ranks by the first of its sections here, its strongest.
        let mut files: Vec<(FileKey, Vec<Candidate>)> = Vec::new();
        for c in taken {
            match files.iter_mut().find(|(f, _)| *f == c.file) {
                Some((_, own)) => own.push(c),
                None => files.push((c.file, vec![c])),
            }
        }
        for (_, mut own) in files.into_iter().rev() {
            own.sort_by_key(|c| (c.first, c.key));
            for c in own {
                self.enter(c, false);
            }
        }
        entered
    }

    /// The weakest sections leave, by `score` (one with none counts as 0),
    /// until `room` positions stand clear of sections; the ones that left,
    /// weakest first. A mandatory section stays, one that `keeps` its place
    /// stays, and so does a file's head while another section of its file is
    /// placed. Of two as weak, the one further from the question goes first.
    pub fn make_room(
        &mut self,
        room: usize,
        score: impl Fn(SectionKey) -> Option<f32>,
        keeps: impl Fn(SectionKey) -> bool,
    ) -> Vec<SectionKey> {
        let mut out = Vec::new();
        loop {
            if self.free() >= room {
                return out;
            }
            let mut of_file: HashMap<FileKey, usize> = HashMap::new();
            for e in self.sections() {
                *of_file.entry(e.file).or_default() += 1;
            }
            // Front to top, so the first of equals is the furthest from the
            // question.
            let weakest = self
                .places
                .iter()
                .rev()
                .filter_map(Place::section)
                .filter(|e| !e.mandatory && !keeps(e.key) && !(e.head && of_file[&e.file] > 1))
                .min_by(|a, b| {
                    let of = |e: &Entry| score(e.key).unwrap_or(0.0);
                    of(a).total_cmp(&of(b))
                })
                .map(|e| e.key);
            let Some(key) = weakest else {
                return out;
            };
            self.leave(key);
            out.push(key);
        }
    }

    /// `key` leaves and its positions become a hole, merged with a hole
    /// beside it. A mandatory section, or one not placed, does not leave.
    pub fn leave(&mut self, key: SectionKey) -> bool {
        let Some(at) = self
            .places
            .iter()
            .position(|p| p.section().is_some_and(|e| e.key == key && !e.mandatory))
        else {
            return false;
        };
        let mut hole = self.places[at].positions();
        let mut start = at;
        if at + 1 < self.places.len() {
            if let Place::Hole(n) = self.places[at + 1] {
                hole += n;
                self.places.remove(at + 1);
            }
        }
        if at > 0 {
            if let Place::Hole(n) = self.places[at - 1] {
                hole += n;
                self.places.remove(at - 1);
                start = at - 1;
            }
        }
        self.places[start] = Place::Hole(hole);
        // A hole at the front is the front of the range, not a place.
        if matches!(self.places.last(), Some(Place::Hole(_))) {
            self.places.pop();
        }
        true
    }

    /// `key` is no longer held, mandatory or not: it leaves as
    /// [`Self::leave`] has a section leave.
    pub fn forget(&mut self, key: SectionKey) -> bool {
        for p in &mut self.places {
            if let Place::Section(e) = p {
                if e.key == key {
                    e.mandatory = false;
                }
            }
        }
        self.leave(key)
    }

    /// Close every hole, the sections keeping their order.
    pub fn compact(&mut self) {
        self.places.retain(|p| matches!(p, Place::Section(_)));
    }

    /// The range from its bottom to its top, as the prompt holds it: the
    /// front's empty positions as a hole, then each place from the front to
    /// the top.
    pub fn layout(&self) -> Vec<Place> {
        let mut out = Vec::with_capacity(self.places.len() + 1);
        let front = self.positions.saturating_sub(self.used());
        if front > 0 {
            out.push(Place::Hole(front));
        }
        out.extend(self.places.iter().rev().copied());
        out
    }
}

/// The place `c` takes.
fn entry_of(c: Candidate, mandatory: bool) -> Entry {
    Entry {
        key: c.key,
        tokens: c.tokens,
        mandatory,
        file: c.file,
        first: c.first,
        head: c.head,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alone(k: u64, tokens: usize) -> Candidate {
        Candidate::alone(SectionKey(k), tokens)
    }

    /// Section `k` of `file`, starting at line `first`.
    fn of(k: u64, file: u64, first: u32, tokens: usize) -> Candidate {
        Candidate {
            key: SectionKey(k),
            tokens,
            file: FileKey(file),
            first,
            head: false,
        }
    }

    /// The sections from the front of the range to its top.
    fn front(s: &RangeScope) -> Vec<u64> {
        let mut out: Vec<u64> = s.sections().map(|e| e.key.0).collect();
        out.reverse();
        out
    }

    fn shape(s: &RangeScope) -> Vec<(char, usize)> {
        s.layout()
            .iter()
            .map(|p| match p {
                Place::Section(e) => (char::from(b'a' + e.key.0 as u8), e.tokens),
                Place::Hole(n) => ('_', *n),
            })
            .collect()
    }

    /// **Each entry takes the top and nothing placed is passed**: a (30), then
    /// b (20) after it, then c (10) beside the question, the front 40 positions
    /// of the 100 a hole.
    #[test]
    fn each_entry_takes_the_top_and_nothing_placed_is_passed() {
        let mut s = RangeScope::new(100);
        for (k, t) in [(0, 30), (1, 20), (2, 10)] {
            assert!(s.enter(alone(k, t), false));
        }
        assert_eq!(shape(&s), vec![('_', 40), ('a', 30), ('b', 20), ('c', 10)]);
        assert_eq!(s.used(), 60);
        assert!(!s.enter(alone(1, 20), false), "already placed");
        assert!(!s.enter(alone(3, 41), false), "it does not fit");
    }

    /// **A section that leaves leaves a hole where it stood**, merged with a
    /// hole beside it; one at the front returns to the front.
    #[test]
    fn a_section_that_leaves_leaves_a_hole() {
        let mut s = RangeScope::new(100);
        for (k, t) in [(3, 5), (2, 10), (1, 20), (0, 30)] {
            s.enter(alone(k, t), false);
        }
        assert!(s.leave(SectionKey(1)));
        assert_eq!(
            shape(&s),
            vec![('_', 35), ('d', 5), ('c', 10), ('_', 20), ('a', 30)]
        );
        assert!(s.leave(SectionKey(2)));
        assert_eq!(shape(&s), vec![('_', 35), ('d', 5), ('_', 30), ('a', 30)]);
        assert!(s.leave(SectionKey(3)));
        assert_eq!(
            shape(&s),
            vec![('_', 70), ('a', 30)],
            "the front is no place"
        );
        assert!(!s.leave(SectionKey(9)));
    }

    /// **An entry that needs a hole's positions closes the holes**: a (40), b
    /// (30) and c (30) fill 100; b leaves; d (25) has 30 free, all of it b's.
    #[test]
    fn an_entry_closes_the_holes_it_needs() {
        let mut s = RangeScope::new(100);
        for (k, t) in [(0, 40), (1, 30), (2, 30)] {
            s.enter(alone(k, t), false);
        }
        s.leave(SectionKey(1));
        assert!(s.enter(alone(3, 25), false));
        assert_eq!(shape(&s), vec![('_', 5), ('a', 40), ('c', 30), ('d', 25)]);
    }

    /// **Compaction closes every hole**, the sections keeping their order.
    #[test]
    fn compaction_closes_every_hole() {
        let mut s = RangeScope::new(100);
        for (k, t) in [(0, 30), (1, 20), (2, 10)] {
            s.enter(alone(k, t), false);
        }
        s.leave(SectionKey(1));
        s.compact();
        assert_eq!(shape(&s), vec![('_', 60), ('a', 30), ('c', 10)]);
    }

    /// **What enters together sits by file, in line order, the strongest file
    /// beside the question, after everything placed**: a (file 9) stands; file
    /// 7's e (lines 201) is strongest, then file 8's b, then 7's c (lines 401)
    /// and d (lines 1). File 8 goes in first, then 7's d, e, c.
    #[test]
    fn what_enters_together_sits_by_file_in_line_order() {
        let mut s = RangeScope::new(100);
        s.enter(of(0, 9, 1, 10), false);
        let entering = [
            of(4, 7, 201, 10),
            of(1, 8, 1, 10),
            of(2, 7, 401, 10),
            of(3, 7, 1, 10),
        ];
        let entered = s.fill(&entering);
        assert_eq!(entered, [4, 1, 2, 3].map(SectionKey).to_vec());
        assert_eq!(front(&s), vec![0, 1, 3, 4, 2]);
        assert!(s.fill(&entering).is_empty(), "already placed");
    }

    /// **A fill passes over what does not fit and nothing leaves for it.**
    #[test]
    fn a_fill_passes_over_what_does_not_fit() {
        let mut s = RangeScope::new(50);
        s.enter(alone(0, 20), false);
        let entered = s.fill(&[alone(1, 25), alone(2, 10), alone(3, 5)]);
        assert_eq!(entered, vec![SectionKey(1), SectionKey(3)]);
        assert_eq!(front(&s), vec![0, 3, 1]);
    }

    /// **A fill over a full range sends out the weakest that nothing keeps, and
    /// no more than it needs**: m (mandatory, 1), a (900), k (2, kept) and w
    /// (4), 25 each. d (20) sends w out; e (30) with it needs 50 of the 25
    /// that leaves, so a goes too; f (60) would not fit with everything that
    /// may go gone, and sends nothing out.
    #[test]
    fn a_fill_over_a_full_range_sends_out_the_weakest() {
        let full = || {
            let mut s = RangeScope::new(100);
            s.enter(alone(0, 25), true);
            for k in 1..4 {
                s.enter(alone(k, 25), false);
            }
            s
        };
        let score = |k: SectionKey| Some([1.0, 900.0, 2.0, 4.0][k.0 as usize]);
        let keeps = |k: SectionKey| k.0 == 2;
        let mut s = full();
        assert_eq!(
            s.fill_over(&[alone(4, 20)], score, keeps),
            vec![SectionKey(4)]
        );
        assert_eq!(front(&s), vec![0, 1, 2, 4]);
        let mut s = full();
        assert_eq!(
            s.fill_over(&[alone(4, 20), alone(5, 30)], score, keeps)
                .len(),
            2
        );
        assert_eq!(front(&s), vec![0, 2, 5, 4]);
        let mut s = full();
        assert!(s.fill_over(&[alone(6, 60)], score, keeps).is_empty());
        assert_eq!(front(&s), vec![0, 1, 2, 3]);
    }

    /// **A mandatory section never leaves, unless it is no longer held.**
    #[test]
    fn a_mandatory_section_never_leaves() {
        let mut s = RangeScope::new(100);
        s.enter(alone(0, 30), true);
        assert!(!s.leave(SectionKey(0)));
        assert!(s.forget(SectionKey(0)));
        assert!(front(&s).is_empty());
    }

    /// **Room is made of the weakest that may leave, and no more than is
    /// asked**: a 100-range filled by m (mandatory, 1), a (900), l (locked,
    /// 2), h (3, a file's head) with r (500, the head's file), and w (4), 20
    /// positions each but h and w's 10. Asked for 10, w alone leaves: m, l and
    /// h stay though each is weaker. Asked for 25, r goes next, and with it
    /// gone the head may go too, but 30 is clear and it stays.
    #[test]
    fn room_is_made_of_the_weakest_that_may_leave() {
        let mut s = RangeScope::new(100);
        s.enter(alone(0, 20), true);
        s.enter(alone(1, 20), false);
        s.enter(alone(2, 20), false);
        s.enter(
            Candidate {
                head: true,
                ..of(3, 7, 1, 10)
            },
            false,
        );
        s.enter(of(4, 7, 201, 20), false);
        s.enter(alone(5, 10), false);
        let score = |k: SectionKey| Some([1.0, 900.0, 2.0, 3.0, 500.0, 4.0][k.0 as usize]);
        let locked = |k: SectionKey| k.0 == 2;
        assert_eq!(s.make_room(10, score, locked), vec![SectionKey(5)]);
        assert!(s.make_room(10, score, locked).is_empty(), "clear already");
        assert_eq!(s.make_room(25, score, locked), vec![SectionKey(4)]);
        assert_eq!(front(&s), vec![0, 1, 2, 3]);
        assert_eq!(
            s.make_room(100, score, locked),
            vec![SectionKey(3), SectionKey(1)],
            "what may not leave stays, however much is asked"
        );
    }
}
