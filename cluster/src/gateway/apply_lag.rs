//! Whether a member applies what this gateway relays to it in time (§6.4a).
//!
//! A member serves a request only once every record relayed ahead of it is
//! applied, for at most `APPLY_WAIT`, and then serves it anyway. A member
//! applying a backlog therefore answers late, and past the wait it answers
//! from what it holds without what it was sent. WhiteWorld's zend, applying
//! BlackWorld's re-ingest behind its own seals, did both for every request
//! routed to it (2026-12-23).
//!
//! So the gateway marks, every [`MARK_EVERY`], the highest `oseq` it has
//! relayed live to each member of each origin, and reads the member's `ACK`s
//! against those marks. The oldest mark they do not cover is how far behind
//! the member is. Past [`BEHIND_AFTER`] it is **behind**: routed no new
//! request, though still asked for its status and still serving the
//! conversations it holds, until it is back within [`CAUGHT_UP_WITHIN`].
//!
//! It is a measure of time, not of count. A member a few hundred records
//! behind a busy writer applies them in milliseconds, and a count would have
//! taken it off the routing for as long as the other member ingested.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

/// How long the oldest record relayed to a member may go unapplied before it
/// is routed nothing new.
pub const BEHIND_AFTER: Duration = Duration::from_secs(5);

/// How close behind a member must be again before it is routed requests.
pub const CAUGHT_UP_WITHIN: Duration = Duration::from_secs(1);

/// How often what has been relayed is marked.
pub const MARK_EVERY: Duration = Duration::from_millis(250);

/// The most marks kept. A member whose `ACK`s cover none of them for this
/// long keeps its oldest, which says how far behind it is, and the newest.
const MARKS_CAP: usize = 1024;

/// What one member has been relayed live, and when.
#[derive(Debug, Default)]
pub struct RelayMarks {
    /// The highest `oseq` relayed of each origin.
    top: BTreeMap<u64, u64>,
    /// `top` changed since the last mark.
    dirty: bool,
    /// Each mark: when, and `top` then. Oldest first.
    marks: VecDeque<(Instant, BTreeMap<u64, u64>)>,
}

impl RelayMarks {
    /// A live record of `origin` at `oseq` was queued for the member.
    pub fn relayed(&mut self, origin: u64, oseq: u64) {
        let top = self.top.entry(origin).or_default();
        if oseq > *top {
            *top = oseq;
            self.dirty = true;
        }
    }

    /// Mark what has been relayed, when there is something new and the last
    /// mark is [`MARK_EVERY`] old.
    pub fn mark(&mut self, now: Instant) {
        if !self.dirty {
            return;
        }
        let due = self
            .marks
            .back()
            .is_none_or(|(at, _)| now.saturating_duration_since(*at) >= MARK_EVERY);
        if !due {
            return;
        }
        if self.marks.len() >= MARKS_CAP {
            self.marks.remove(1);
        }
        self.marks.push_back((now, self.top.clone()));
        self.dirty = false;
    }

    /// How long the oldest mark the member has not applied has stood, with
    /// `covered` saying whether it holds `origin` through `oseq`. Every mark
    /// it has applied goes; one mark's records include every older one's.
    pub fn behind(&mut self, now: Instant, covered: impl Fn(u64, u64) -> bool) -> Duration {
        while let Some((_, top)) = self.marks.front() {
            if !top.iter().all(|(origin, oseq)| covered(*origin, *oseq)) {
                break;
            }
            self.marks.pop_front();
        }
        self.marks
            .front()
            .map_or(Duration::ZERO, |(at, _)| now.saturating_duration_since(*at))
    }
}

/// Whether a member `behind` by that much, and `was` behind or not, is behind
/// now: past [`BEHIND_AFTER`] it goes behind, and within [`CAUGHT_UP_WITHIN`]
/// it comes back; between the two it stays as it was.
pub fn is_behind(was: bool, behind: Duration) -> bool {
    match was {
        false => behind >= BEHIND_AFTER,
        true => behind > CAUGHT_UP_WITHIN,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(t0: Instant, ms: u64) -> Instant {
        t0 + Duration::from_millis(ms)
    }

    /// **The oldest mark not applied is how far behind it is**: records
    /// relayed at 0 and 300 ms, the member's `ACK`s covering the first only,
    /// read at 6 s, put it 5.7 s behind; once they cover both, nothing.
    #[test]
    fn the_oldest_unapplied_mark_is_the_lag() {
        let t0 = Instant::now();
        let mut m = RelayMarks::default();
        m.relayed(7, 10);
        m.mark(t0);
        m.relayed(7, 20);
        m.relayed(9, 3);
        m.mark(at(t0, 300));
        let first_only = |o: u64, s: u64| o == 7 && s <= 10;
        assert_eq!(
            m.behind(at(t0, 6_000), first_only),
            Duration::from_millis(5_700)
        );
        let all = |o: u64, s: u64| (o == 7 && s <= 20) || (o == 9 && s <= 3);
        assert_eq!(m.behind(at(t0, 6_000), all), Duration::ZERO);
        assert!(m.marks.is_empty(), "every applied mark goes");
    }

    /// **A mark is taken only for something new, and at most every 250 ms**:
    /// a record relayed 100 ms after the last mark waits for the next one, and
    /// nothing relayed takes no mark.
    #[test]
    fn marks_are_paced_and_only_for_new_records() {
        let t0 = Instant::now();
        let mut m = RelayMarks::default();
        m.mark(t0);
        assert!(m.marks.is_empty(), "nothing relayed");
        m.relayed(1, 5);
        m.mark(t0);
        m.relayed(1, 6);
        m.mark(at(t0, 100));
        assert_eq!(m.marks.len(), 1, "too soon after the last");
        m.mark(at(t0, 250));
        assert_eq!(m.marks.len(), 2);
        assert_eq!(m.marks[1].1.get(&1), Some(&6));
        m.relayed(1, 4);
        m.mark(at(t0, 600));
        assert_eq!(m.marks.len(), 2, "an older record changes nothing");
    }

    /// **Past the cap the oldest mark stays**, so how long the member has
    /// been behind still reads from it.
    #[test]
    fn the_cap_keeps_the_oldest_mark() {
        let t0 = Instant::now();
        let mut m = RelayMarks::default();
        for i in 0..(MARKS_CAP as u64 + 10) {
            m.relayed(1, i + 1);
            m.mark(at(t0, i * 250));
        }
        assert_eq!(m.marks.len(), MARKS_CAP);
        assert_eq!(m.marks[0].0, t0);
        let none = |_: u64, _: u64| false;
        let read = at(t0, (MARKS_CAP as u64 + 10) * 250);
        assert_eq!(m.behind(read, none), read - t0);
    }

    /// **Behind past 5 s, back within 1 s, and as it was between.**
    #[test]
    fn behind_has_a_way_in_and_a_way_out() {
        let s = Duration::from_millis;
        assert!(!is_behind(false, s(4_999)));
        assert!(is_behind(false, s(5_000)));
        assert!(is_behind(true, s(3_000)), "still behind between the two");
        assert!(is_behind(true, s(1_001)));
        assert!(!is_behind(true, s(1_000)));
        assert!(!is_behind(false, s(3_000)), "not behind until past 5 s");
    }
}
