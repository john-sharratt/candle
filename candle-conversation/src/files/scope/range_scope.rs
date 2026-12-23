//! A reserved range's places, top first (`docs/placed_section_layout.md`
//! §3.2).
//!
//! The top of the range is nearest the question. **A file's placed sections
//! stand together, in line order** — its earliest lines furthest from the
//! question, its last beside the next file's, as a file's sections are sealed
//! (§3.5b) — and **the files are held in relevance order**: the file whose
//! strongest section is strongest at the top, each weaker one further from the
//! question ([`RangeScope::reorder`]). A section enters **in front** —
//! immediately below the lowest placed — and the next reorder takes it to its
//! file. A section that leaves leaves a hole where it stood, closed by the next
//! reorder. A decode step's entry takes empty positions alone
//! ([`RangeScope::enter_free`]), which each boundary clears of the weakest
//! sections ([`RangeScope::make_room`]). A boundary's fill of a full range
//! makes room from its front: the places furthest from the question that may
//! go, holes and sections alike, leave. A mandatory section never leaves, but
//! is ordered like any other.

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

/// A file's placed sections as the reorder moves them: one block, in line
/// order top first (its last lines nearest the question).
struct Block {
    entries: Vec<Entry>,
    /// The offset from the top its highest section stands at, when one of its
    /// sections is locked: the block keeps that top.
    pinned: Option<usize>,
    /// Its strongest section's score.
    score: f32,
}

impl Block {
    fn tokens(&self) -> usize {
        self.entries.iter().map(|e| e.tokens).sum()
    }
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

    /// Enter `c` in front of every placed section, and return the sections a
    /// full range let go from its front to make room, furthest from the
    /// question first. `None`, and nothing changed, when it cannot fit even
    /// with every place that may go gone, or it is already placed.
    pub fn enter(&mut self, c: Candidate, mandatory: bool) -> Option<Vec<SectionKey>> {
        self.enter_past(c, mandatory, |_| false)
    }

    /// [`Self::enter`] beside `locked` sections: room is made only in front of
    /// the lowest locked one, since a place that went above it would move it
    /// up, and a section that would push another locked file down does not
    /// enter ([`Self::grows_into_locked`]).
    pub fn enter_locked(
        &mut self,
        c: Candidate,
        locked: impl Fn(SectionKey) -> bool,
    ) -> Option<Vec<SectionKey>> {
        if self.grows_into_locked(&c, &locked) {
            return None;
        }
        self.enter_past(c, false, locked)
    }

    /// Enter `c` in front, the places in front of the lowest `locked` section
    /// leaving from the front to make its room.
    fn enter_past(
        &mut self,
        c: Candidate,
        mandatory: bool,
        locked: impl Fn(SectionKey) -> bool,
    ) -> Option<Vec<SectionKey>> {
        if self.holds(c.key) {
            return None;
        }
        let free = self.positions.saturating_sub(self.used());
        let kept = self
            .places
            .iter()
            .rposition(|p| p.section().is_some_and(|e| locked(e.key)))
            .map_or(0, |at| at + 1);
        let movable: usize = self.places[kept..]
            .iter()
            .filter(|p| p.section().is_none_or(|e| !e.mandatory))
            .map(Place::positions)
            .sum();
        if c.tokens > free + movable {
            return None;
        }
        let mut free = free;
        let mut out = Vec::new();
        while c.tokens > free {
            let at = self
                .places
                .iter()
                .rposition(|p| p.section().is_none_or(|e| !e.mandatory))
                .expect("the movable places cover the entry");
            let gone = self.places.remove(at);
            free += gone.positions();
            if let Place::Section(e) = gone {
                out.push(e.key);
            }
        }
        self.places.push(Place::Section(entry_of(c, mandatory)));
        Some(out)
    }

    /// Whether `c` would grow its own file, one of the `locked`, into the next
    /// locked file below it, which would then have to move down
    /// ([`Self::reorder_locked`]).
    fn grows_into_locked(&self, c: &Candidate, locked: impl Fn(SectionKey) -> bool) -> bool {
        // Each file's top, tokens and whether it is locked.
        let mut files: HashMap<FileKey, (usize, usize, bool)> = HashMap::new();
        let mut at = 0;
        for p in &self.places {
            if let Place::Section(e) = p {
                let f = files.entry(e.file).or_insert((at, 0, false));
                f.1 += e.tokens;
                f.2 |= locked(e.key);
            }
            at += p.positions();
        }
        let Some(&(top, tokens, true)) = files.get(&c.file) else {
            return false;
        };
        files
            .iter()
            .filter(|(f, &(at, _, pinned))| **f != c.file && pinned && at > top)
            .any(|(_, &(at, _, _))| top + tokens + c.tokens > at)
    }

    /// Enter `c` in the empty positions in front of every placed section, so
    /// nothing placed moves and nothing leaves; whether it did. It waits when
    /// it does not fit them, and when it would push a locked file down at the
    /// next reorder ([`Self::grows_into_locked`]).
    pub fn enter_free(&mut self, c: Candidate, locked: impl Fn(SectionKey) -> bool) -> bool {
        let fits = c.tokens <= self.positions.saturating_sub(self.used());
        if !fits || self.holds(c.key) || self.grows_into_locked(&c, locked) {
            return false;
        }
        self.places.push(Place::Section(entry_of(c, false)));
        true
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
            let held: usize = self.sections().map(|e| e.tokens).sum();
            if self.positions.saturating_sub(held) >= room {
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

    /// Close every hole: each section moves up toward the top, in order.
    pub fn compact(&mut self) {
        self.places.retain(|p| matches!(p, Place::Section(_)));
    }

    /// Order the range's files by `score`, strongest at the top, each file's
    /// sections together in line order, and close its holes; whether anything
    /// moved. A file ranks by its strongest section; it passes the one above
    /// it only when that beats the other's by more than `margin`, so two a
    /// hair apart keep their places; a section with no score yet counts as 0.
    /// Mandatory sections are ordered like any other.
    pub fn reorder(&mut self, score: impl Fn(SectionKey) -> Option<f32>, margin: f32) -> bool {
        self.reorder_locked(score, margin, |_| false)
    }

    /// [`Self::reorder`] with the files of `locked` sections pinned: each such
    /// file keeps the top its highest section stands at, so its K/V is read
    /// where it was read, and the rest move around it. A pinned file that
    /// gains a section takes it in line order — one earlier in the file below
    /// its sections, one later above them, which moves them down by its
    /// tokens — and a pinned file that grows into the next pinned one moves
    /// that one down too. The unpinned files, in relevance order (passing only
    /// by more than `margin`), fill the gaps between the pinned ones from the
    /// top down — into each the strongest that fit whole, a file too big for
    /// one going on to the next, what none fills staying a hole — and the rest
    /// lie packed in order below the last pinned one. The range fragments
    /// while files are locked and closes up as they unlock. Nothing changes if
    /// the rest would not fit below the last pinned one.
    pub fn reorder_locked(
        &mut self,
        score: impl Fn(SectionKey) -> Option<f32>,
        margin: f32,
        locked: impl Fn(SectionKey) -> bool,
    ) -> bool {
        match self.laid_out(score, margin, locked) {
            Some(places) => {
                let moved = places != self.places;
                self.places = places;
                moved
            }
            None => false,
        }
    }

    /// The places [`Self::reorder_locked`] lays the range out as; `None` when
    /// the unpinned files would not fit below the last pinned one.
    fn laid_out(
        &self,
        score: impl Fn(SectionKey) -> Option<f32>,
        margin: f32,
        locked: impl Fn(SectionKey) -> bool,
    ) -> Option<Vec<Place>> {
        // Each file's sections as one block, the files in the order their
        // highest sections stand, each block's top by its offset from the top.
        let mut blocks: Vec<Block> = Vec::new();
        let mut of_file: HashMap<FileKey, usize> = HashMap::new();
        let mut top: Vec<usize> = Vec::new();
        let mut at = 0;
        for p in &self.places {
            if let Place::Section(e) = p {
                let b = *of_file.entry(e.file).or_insert_with(|| {
                    blocks.push(Block {
                        entries: Vec::new(),
                        pinned: None,
                        score: 0.0,
                    });
                    top.push(at);
                    blocks.len() - 1
                });
                blocks[b].entries.push(*e);
                if locked(e.key) {
                    blocks[b].pinned = Some(top[b]);
                }
            }
            at += p.positions();
        }
        for b in &mut blocks {
            // Line order, top first: the last lines nearest the question.
            b.entries
                .sort_by(|x, y| y.first.cmp(&x.first).then(x.key.cmp(&y.key)));
            b.score = b
                .entries
                .iter()
                .map(|e| score(e.key).unwrap_or(0.0))
                .fold(0.0, f32::max);
        }
        let (mut pinned, mut free): (Vec<Block>, Vec<Block>) =
            blocks.into_iter().partition(|b| b.pinned.is_some());
        pinned.sort_by_key(|b| b.pinned);
        for i in 1..free.len() {
            let mut j = i;
            while j > 0 && free[j].score > free[j - 1].score + margin {
                free.swap(j, j - 1);
                j -= 1;
            }
        }
        let mut left: Vec<Option<Block>> = free.into_iter().map(Some).collect();
        let mut out: Vec<Place> = Vec::with_capacity(self.places.len());
        let mut cursor = 0;
        for b in &pinned {
            let start = b.pinned.expect("a pinned block has a top").max(cursor);
            let room = start - cursor;
            let mut used = 0;
            for slot in left.iter_mut() {
                if slot.as_ref().is_some_and(|f| f.tokens() <= room - used) {
                    let f = slot.take().expect("checked above");
                    used += f.tokens();
                    out.extend(f.entries.into_iter().map(Place::Section));
                }
            }
            if room > used {
                out.push(Place::Hole(room - used));
            }
            out.extend(b.entries.iter().copied().map(Place::Section));
            cursor = start + b.tokens();
        }
        let rest: Vec<Block> = left.into_iter().flatten().collect();
        if cursor + rest.iter().map(Block::tokens).sum::<usize>() > self.positions {
            return None;
        }
        out.extend(rest.into_iter().flat_map(|b| b.entries).map(Place::Section));
        Some(out)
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

    fn keys(s: &RangeScope) -> Vec<u64> {
        s.sections().map(|e| e.key.0).collect()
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

    /// **The first entry takes the top, each after it enters in front, and
    /// nothing placed moves**: a (30) at the top, b (20) below it, c (10)
    /// below b, the front 40 positions of the 100 a hole.
    #[test]
    fn each_entry_enters_in_front_and_nothing_placed_moves() {
        let mut s = RangeScope::new(100);
        assert_eq!(s.enter(alone(0, 30), false), Some(vec![]));
        assert_eq!(s.enter(alone(1, 20), false), Some(vec![]));
        assert_eq!(s.enter(alone(2, 10), false), Some(vec![]));
        assert_eq!(shape(&s), vec![('_', 40), ('c', 10), ('b', 20), ('a', 30)]);
        assert_eq!(s.used(), 60);
        assert_eq!(s.enter(alone(1, 20), false), None, "already placed");
    }

    /// **A section that leaves leaves a hole where it stood**, merged with a
    /// hole beside it; one at the front returns to the front.
    #[test]
    fn a_section_that_leaves_leaves_a_hole() {
        let mut s = RangeScope::new(100);
        for (k, t) in [(0, 30), (1, 20), (2, 10), (3, 5)] {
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

    /// **A full range makes room from its front**: the places furthest from
    /// the question that may go leave — d, then the hole c left — and the
    /// entry takes the front; a, mandatory, stays.
    #[test]
    fn a_full_range_makes_room_from_its_front() {
        let mut s = RangeScope::new(100);
        s.enter(alone(0, 30), true);
        s.enter(alone(1, 20), false);
        s.enter(alone(2, 30), false);
        s.enter(alone(3, 20), false);
        s.leave(SectionKey(2));
        assert_eq!(s.used(), 100);
        // 25 more: d (20) at the front, then the 30-position hole, go.
        assert_eq!(s.enter(alone(4, 25), false), Some(vec![SectionKey(3)]));
        assert_eq!(shape(&s), vec![('_', 25), ('e', 25), ('b', 20), ('a', 30)]);
        // 40 more: e, now the front, goes; a, mandatory, stays.
        assert_eq!(s.enter(alone(5, 40), false), Some(vec![SectionKey(4)]));
        assert_eq!(shape(&s), vec![('_', 10), ('f', 40), ('b', 20), ('a', 30)]);
        // Nothing fits that would need the mandatory section's room.
        assert_eq!(s.enter(alone(6, 71), false), None);
        assert_eq!(keys(&s), vec![0, 1, 5]);
        assert!(!s.leave(SectionKey(0)), "a mandatory section never leaves");
        assert!(s.forget(SectionKey(0)), "unless it is no longer held");
        assert_eq!(keys(&s), vec![1, 5]);
    }

    /// **The range is ordered strongest at the top, the mandatory section
    /// with the rest, its holes closed**: a (mandatory, 100), b (900), c
    /// (500), with a hole where d left, reorder to b, c, a.
    #[test]
    fn the_range_is_ordered_strongest_at_the_top() {
        let mut s = RangeScope::new(100);
        s.enter(alone(0, 10), true);
        s.enter(alone(1, 10), false);
        s.enter(alone(3, 10), false);
        s.enter(alone(2, 10), false);
        s.leave(SectionKey(3));
        let score = |k: SectionKey| match k.0 {
            0 => Some(100.0),
            1 => Some(900.0),
            2 => Some(500.0),
            _ => None,
        };
        assert!(s.reorder(score, 50.0));
        assert_eq!(keys(&s), vec![1, 2, 0]);
        assert_eq!(shape(&s), vec![('_', 70), ('a', 10), ('c', 10), ('b', 10)]);
        assert!(!s.reorder(score, 50.0), "an ordered range does not move");
    }

    /// **A section passes the one above it only by more than the margin**:
    /// b at 540 stays under a at 500 with a margin of 50, and passes it at
    /// 551; one with no score yet counts as 0 and sinks below a scored one.
    #[test]
    fn a_section_passes_only_by_more_than_the_margin() {
        let mut s = RangeScope::new(100);
        s.enter(alone(0, 10), false);
        s.enter(alone(1, 10), false);
        s.enter(alone(2, 10), false);
        let near = |k: SectionKey| match k.0 {
            0 => Some(500.0),
            1 => Some(540.0),
            _ => Some(0.0),
        };
        assert!(!s.reorder(near, 50.0));
        assert_eq!(keys(&s), vec![0, 1, 2]);
        let past = |k: SectionKey| match k.0 {
            0 => Some(500.0),
            1 => Some(551.0),
            2 => Some(60.0),
            _ => None,
        };
        assert!(s.reorder(past, 50.0));
        assert_eq!(keys(&s), vec![1, 0, 2]);
        let unscored = |k: SectionKey| match k.0 {
            0 => None,
            _ => Some(100.0),
        };
        assert!(s.reorder(unscored, 50.0));
        assert_eq!(keys(&s), vec![1, 2, 0]);
    }

    /// The positions each placed section starts at, from the top, by key.
    fn offsets(s: &RangeScope) -> Vec<(u64, usize)> {
        let mut at = 0;
        let mut out = Vec::new();
        for p in s.places() {
            if let Place::Section(e) = p {
                out.push((e.key.0, at));
            }
            at += p.positions();
        }
        out
    }

    /// **A locked section keeps its positions and the rest flow around it**:
    /// top first a (300, locked), b (200), c (500, locked), d (900), ten
    /// positions each. d, the strongest free one, fills the gap above c; b
    /// goes below. c never moves. With a unlocked, d and a fill the twenty
    /// positions above c and c still stands at 20.
    #[test]
    fn a_locked_section_keeps_its_positions() {
        let mut s = RangeScope::new(100);
        for k in 0..4 {
            s.enter(alone(k, 10), false);
        }
        assert_eq!(offsets(&s), vec![(0, 0), (1, 10), (2, 20), (3, 30)]);
        let score = |k: SectionKey| match k.0 {
            0 => Some(300.0),
            1 => Some(200.0),
            2 => Some(500.0),
            _ => Some(900.0),
        };
        let lock_ac = |k: SectionKey| k.0 == 0 || k.0 == 2;
        assert!(s.reorder_locked(score, 50.0, lock_ac));
        assert_eq!(offsets(&s), vec![(0, 0), (3, 10), (2, 20), (1, 30)]);
        assert!(
            !s.reorder_locked(score, 50.0, lock_ac),
            "nothing moves while the locks hold"
        );
        let lock_c = |k: SectionKey| k.0 == 2;
        assert!(s.reorder_locked(score, 50.0, lock_c));
        assert_eq!(offsets(&s), vec![(3, 0), (0, 10), (2, 20), (1, 30)]);
    }

    /// **The range fragments while locked and closes up as it unlocks**: top
    /// first a (10), b (10, locked), c (20), d (10). a leaves, a 10-hole above
    /// b. c (900) is too big for it and d (100) fills it: b stands at 10.
    /// Without d's fit — d gone too — the hole stays. Unlocked, the range
    /// closes up: c at the top, b after it.
    #[test]
    fn the_range_fragments_while_locked_and_closes_as_it_unlocks() {
        let mut s = RangeScope::new(100);
        for (k, t) in [(0, 10), (1, 10), (2, 20), (3, 10)] {
            s.enter(alone(k, t), false);
        }
        let score = |k: SectionKey| match k.0 {
            1 => Some(400.0),
            2 => Some(900.0),
            3 => Some(100.0),
            _ => None,
        };
        let lock_b = |k: SectionKey| k.0 == 1;
        assert!(s.leave(SectionKey(0)));
        assert!(s.reorder_locked(score, 50.0, lock_b));
        assert_eq!(offsets(&s), vec![(3, 0), (1, 10), (2, 20)]);
        let mut t = RangeScope::new(100);
        for (k, n) in [(0, 10), (1, 10), (2, 20)] {
            t.enter(alone(k, n), false);
        }
        assert!(t.leave(SectionKey(0)));
        assert!(!t.reorder_locked(score, 50.0, lock_b), "the hole stays");
        assert_eq!(offsets(&t), vec![(1, 10), (2, 20)]);
        assert!(t.reorder_locked(score, 50.0, |_| false));
        assert_eq!(
            offsets(&t),
            vec![(2, 0), (1, 20)],
            "closed up, by relevance"
        );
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
        assert_eq!(shape(&s), vec![('_', 60), ('c', 10), ('a', 30)]);
    }

    /// **A file's sections stand together in line order, and the files by
    /// their strongest section**: file 7's sections a (lines 1, score 100),
    /// c (lines 401, 50) and e (lines 201, 900), file 8's b (lines 1, 600)
    /// and d (lines 201, 0), entered a, b, c, d, e. File 7 ranks by e (900)
    /// over file 8 by b (600), so top first: file 7's c, e, a — its last lines
    /// nearest the question — then file 8's d, b.
    #[test]
    fn a_files_sections_stand_together_in_line_order() {
        let mut s = RangeScope::new(100);
        for c in [
            of(0, 7, 1, 10),
            of(1, 8, 1, 10),
            of(2, 7, 401, 10),
            of(3, 8, 201, 10),
            of(4, 7, 201, 10),
        ] {
            s.enter(c, false);
        }
        let score = |k: SectionKey| match k.0 {
            0 => Some(100.0),
            1 => Some(600.0),
            2 => Some(50.0),
            3 => Some(0.0),
            4 => Some(900.0),
            _ => None,
        };
        assert!(s.reorder(score, 50.0));
        assert_eq!(keys(&s), vec![2, 4, 0, 3, 1]);
        assert!(!s.reorder(score, 50.0), "an ordered range does not move");
    }

    /// **A file passes the one above it only by more than the margin, on its
    /// strongest section**: file 8 (b 540) stays under file 7 (a 500, c 10)
    /// at a margin of 50 and passes it at 551, its two sections together.
    #[test]
    fn a_file_passes_only_by_more_than_the_margin() {
        let mut s = RangeScope::new(100);
        for c in [
            of(0, 7, 1, 10),
            of(1, 8, 1, 10),
            of(2, 7, 201, 10),
            of(3, 8, 201, 10),
        ] {
            s.enter(c, false);
        }
        let at = |b: f32| {
            move |k: SectionKey| match k.0 {
                0 => Some(500.0),
                1 => Some(b),
                2 => Some(10.0),
                _ => Some(0.0),
            }
        };
        assert!(s.reorder(at(540.0), 50.0), "the files gather");
        assert_eq!(keys(&s), vec![2, 0, 3, 1]);
        assert!(!s.reorder(at(540.0), 50.0));
        assert!(s.reorder(at(551.0), 50.0));
        assert_eq!(keys(&s), vec![3, 1, 2, 0]);
    }

    /// **A locked file keeps its top, and takes a new section in line
    /// order**: file 7's a (lines 201, locked) stands at the top. Its section
    /// b (lines 1) enters below it and nothing moves; its section c (lines
    /// 401) enters and takes the top, moving a and b down by its 10 tokens
    /// while the file's top stays at 0. File 8's d, unlocked, stays below.
    #[test]
    fn a_locked_file_keeps_its_top_and_grows_in_line_order() {
        let mut s = RangeScope::new(100);
        s.enter(of(0, 7, 201, 10), false);
        s.enter(of(3, 8, 1, 10), false);
        let score = |k: SectionKey| match k.0 {
            0 => Some(900.0),
            3 => Some(100.0),
            _ => None,
        };
        let lock_a = |k: SectionKey| k.0 == 0;
        assert!(!s.reorder_locked(score, 50.0, lock_a));
        assert_eq!(offsets(&s), vec![(0, 0), (3, 10)]);
        assert!(s.enter_free(of(1, 7, 1, 10), lock_a));
        assert_eq!(offsets(&s), vec![(0, 0), (3, 10), (1, 20)], "in front");
        assert!(s.reorder_locked(score, 50.0, lock_a), "then to its file");
        assert_eq!(offsets(&s), vec![(0, 0), (1, 10), (3, 20)]);
        assert!(s.enter_free(of(2, 7, 401, 10), lock_a));
        assert!(s.reorder_locked(score, 50.0, lock_a));
        assert_eq!(offsets(&s), vec![(2, 0), (0, 10), (1, 20), (3, 30)]);
    }

    /// **An entry takes empty positions, and nothing placed moves or leaves
    /// for it**: in a 50-range of a (20) and b (20), c (15) waits and d (10)
    /// enters in front of both.
    #[test]
    fn an_entry_takes_empty_positions_alone() {
        let mut s = RangeScope::new(50);
        s.enter(alone(0, 20), false);
        s.enter(alone(1, 20), false);
        assert!(!s.enter_free(alone(2, 15), |_| false));
        assert_eq!(offsets(&s), vec![(0, 0), (1, 20)]);
        assert!(s.enter_free(alone(3, 10), |_| false));
        assert_eq!(offsets(&s), vec![(0, 0), (1, 20), (3, 40)]);
        assert!(!s.enter_free(alone(3, 10), |_| false), "already placed");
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
        assert_eq!(keys(&s), vec![0, 1, 2, 3]);
        assert_eq!(
            s.make_room(100, score, locked),
            vec![SectionKey(3), SectionKey(1)],
            "what may not leave stays, however much is asked"
        );
    }

    /// **An entry that would push the next locked file down stays out**: file
    /// 7's a (10) at 0 and file 8's b (10) at 10, both locked. File 7's c
    /// (lines 401, 10) has no room between them and does not enter, by a step
    /// or a boundary. File 9's d enters below them; with b unlocked, c enters
    /// and the next reorder takes it above a, b going below.
    #[test]
    fn an_entry_never_pushes_a_locked_file_down() {
        let mut s = RangeScope::new(100);
        s.enter(of(0, 7, 1, 10), false);
        s.enter(of(1, 8, 1, 10), false);
        let score = |k: SectionKey| {
            Some(match k.0 {
                0 => 900.0,
                1 => 800.0,
                _ => 500.0,
            })
        };
        let lock = |k: SectionKey| k.0 < 2;
        let c = of(2, 7, 401, 10);
        assert!(!s.enter_free(c, lock));
        assert_eq!(s.enter_locked(c, lock), None);
        assert_eq!(offsets(&s), vec![(0, 0), (1, 10)]);
        assert!(s.enter_free(of(3, 9, 1, 10), lock));
        assert_eq!(offsets(&s), vec![(0, 0), (1, 10), (3, 20)]);
        let lock_a = |k: SectionKey| k.0 == 0;
        assert!(s.enter_free(c, lock_a));
        assert!(s.reorder_locked(score, 50.0, lock_a));
        assert_eq!(offsets(&s), vec![(2, 0), (0, 10), (1, 20), (3, 30)]);
    }

    /// **A boundary's entry makes room in front of the locked sections only**:
    /// a 60-range of a (20), b (20, locked) and c (20). d (20) pushes c out;
    /// e (30) would need b's room or a's, whose going would move b up, and
    /// does not enter, where with nothing locked it does.
    #[test]
    fn a_boundarys_entry_leaves_the_locked_where_they_stand() {
        let mut s = RangeScope::new(60);
        for k in 0..3 {
            s.enter(alone(k, 20), false);
        }
        let lock_b = |k: SectionKey| k.0 == 1;
        assert_eq!(
            s.enter_locked(alone(3, 20), lock_b),
            Some(vec![SectionKey(2)])
        );
        assert_eq!(offsets(&s), vec![(0, 0), (1, 20), (3, 40)]);
        assert_eq!(s.enter_locked(alone(4, 30), lock_b), None);
        assert_eq!(offsets(&s), vec![(0, 0), (1, 20), (3, 40)]);
        assert_eq!(
            s.enter_locked(alone(4, 30), |_| false),
            Some(vec![SectionKey(3), SectionKey(1)])
        );
    }
}
