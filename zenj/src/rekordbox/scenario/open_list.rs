//! Which of rekordbox's track lists shows the playlist open (§6.2).
//!
//! rekordbox keeps two `TrackList`s alive, and each holds the rows it last
//! showed while the other shows the playlist open: on BlackWorld
//! (2026-12-03) one kept 2000's R&B Party's 50 rows, still whole and
//! consistent, while the other showed John NYE's 41. Neither the objects nor
//! their counts tell which is on the screen. So each list known is *marked*
//! — its objects, its rows' storage and its first row (`browser::mark`) —
//! with the playlist it showed as the keys leave that playlist, and with no
//! playlist when the keys see it away from one (at the top, in a tree): rows
//! that were there before a playlist was entered. A mark is left once, at
//! the first place it is seen to belong, so the rows a list keeps from one
//! playlist are never taken for the next's. At a playlist the open
//! list is the one known list whose mark was left at no other place: rows
//! made since, or this playlist's own from before.

use std::collections::VecDeque;

use crate::deck::browser::{Found, Mark};

/// The most marks kept.
const MARKS: usize = 64;

/// The track lists known, and the marks they had where they were seen.
#[derive(Debug, Default)]
pub struct OpenList {
    known: Vec<Found>,
    /// Each mark with the playlist it was left at; none for rows seen away
    /// from any.
    left: VecDeque<(Option<String>, Mark)>,
    /// Where the keys were at the last look, and whether in a list.
    place: Option<(String, bool)>,
}

impl OpenList {
    /// Whether any list is known.
    pub fn knows(&self) -> bool {
        !self.known.is_empty()
    }

    /// Lists found by a search: those not known are known after.
    pub fn learn(&mut self, found: Vec<Found>) {
        for f in found {
            if !self.known.iter().any(|k| k.list == f.list) {
                self.known.push(f);
            }
        }
    }

    /// The keys at `place`, in a list or not, `mark` reading a list's mark.
    /// Each mark is left once, where it is first seen to belong: leaving a
    /// list, at that list; away from any, at none.
    pub fn at(&mut self, place: &str, list: bool, mark: &dyn Fn(&Found) -> Mark) {
        let was = self.place.replace((place.to_string(), list));
        if let Some((was, true)) = was.filter(|(p, _)| p != place) {
            self.leave(Some(was), mark);
        }
        if !list {
            self.leave(None, mark);
        }
        while self.left.len() > MARKS {
            self.left.pop_front();
        }
    }

    /// Each known list's mark left `at`, when it was left nowhere before.
    fn leave(&mut self, at: Option<String>, mark: &dyn Fn(&Found) -> Mark) {
        for f in &self.known {
            let m = mark(f);
            if !self.left.iter().any(|(_, k)| *k == m) {
                self.left.push_back((at.clone(), m));
            }
        }
    }

    /// The list open at `place`: the one known list that shows rows (`live`)
    /// and whose mark was left at no other place; none when none is, or more
    /// than one.
    pub fn open(
        &self,
        place: &str,
        live: &dyn Fn(&Found) -> bool,
        mark: &dyn Fn(&Found) -> Mark,
    ) -> Option<Found> {
        let mut open = self.known.iter().filter(|f| {
            let m = mark(f);
            live(f)
                && !self
                    .left
                    .iter()
                    .any(|(p, k)| p.as_deref() != Some(place) && *k == m)
        });
        let f = *open.next()?;
        open.next().is_none().then_some(f)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::HashMap;

    use super::*;

    const A: usize = 0xA000;
    const B: usize = 0xB000;

    fn list(at: usize) -> Found {
        Found {
            list: at,
            rows: at + 0x100,
            display: None,
        }
    }

    /// Lists, each with the first row its rows begin with now; 0 for none.
    struct Lists(RefCell<HashMap<usize, u64>>);

    impl Lists {
        fn show(&self, l: usize, first: u64) {
            self.0.borrow_mut().insert(l, first);
        }

        fn mark(&self, f: &Found) -> Mark {
            let first = self.0.borrow().get(&f.list).copied().unwrap_or(0);
            (f.list, f.rows, 0x5000 + first, first)
        }

        fn live(&self, f: &Found) -> bool {
            self.0.borrow().get(&f.list).is_some_and(|&r| r != 0)
        }
    }

    /// **The open list is the one with rows made since the keys came**: the
    /// lists seen in the tree are passed over until one's rows change; the
    /// list that kept the last playlist's rows is passed over at the next
    /// and found again back at its own; a list emptied is not open.
    #[test]
    fn the_open_list_has_rows_made_since() {
        let lists = Lists(RefCell::new(HashMap::new()));
        let (mark, live) = (|f: &Found| lists.mark(f), |f: &Found| lists.live(f));
        let mut o = OpenList::default();
        // Both lists hold rows from before, seen in the tree.
        lists.show(A, 0x10);
        lists.show(B, 0x77);
        o.learn(vec![list(A), list(B), list(A)]);
        assert_eq!(o.known.len(), 2);
        o.at("Tidal", false, &mark);
        o.at("2000's R&B Party", true, &mark);
        assert_eq!(o.open("2000's R&B Party", &live, &mark), None);
        lists.show(A, 0x50);
        assert_eq!(o.open("2000's R&B Party", &live, &mark), Some(list(A)));
        o.at("2000's R&B Party", true, &mark);
        o.at("Tidal", false, &mark);
        o.at("John NYE", true, &mark);
        assert_eq!(o.open("John NYE", &live, &mark), None, "nothing new yet");
        // John NYE's rows come into B: B is open; A, kept, is not.
        lists.show(B, 0x41);
        assert_eq!(o.open("John NYE", &live, &mark), Some(list(B)));
        // Back to 2000's R&B Party, its rows still in A: A is open.
        o.at("Tidal", false, &mark);
        o.at("2000's R&B Party", true, &mark);
        assert_eq!(o.open("2000's R&B Party", &live, &mark), Some(list(A)));
        // A list emptied is not open.
        lists.show(A, 0);
        assert_eq!(o.open("2000's R&B Party", &live, &mark), None);
    }

    /// Lists first seen in a list, never away from one, tell nothing: both
    /// are new to the place.
    #[test]
    fn lists_seen_only_in_the_list_tell_nothing() {
        let lists = Lists(RefCell::new(HashMap::new()));
        let (mark, live) = (|f: &Found| lists.mark(f), |f: &Found| lists.live(f));
        let mut o = OpenList::default();
        lists.show(A, 0x13);
        lists.show(B, 0x77);
        o.learn(vec![list(A), list(B)]);
        o.at("John NYE", true, &mark);
        assert_eq!(o.open("John NYE", &live, &mark), None);
    }
}
