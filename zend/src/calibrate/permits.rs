//! A counting gate: at most its width of holders at once, the rest waiting.
//!
//! A calibration's draft places its file up to its section, so drafts are
//! held to a width of their own (`tuning::DRAFT_WIDTH`); its thinking and prefill carry only
//! the system prompt and a question, so more units are in flight than drafts,
//! and a unit thinking does not hold a draft's place.
//!
//! The width is a [`Tunable`], read on every admission, so it is set while the
//! gate is in use: a wider width lets a waiting holder in within
//! [`RECHECK`], and a narrower one takes no place from anyone — holders past
//! the new width keep theirs until they hand them back, and none is let in
//! until the count is under it.

use std::sync::{Condvar, Mutex};
use std::time::Duration;

use candle_conversation::tuning::Tunable;

/// How long a waiter waits for a place handed back before it reads the width
/// again — what a wider width is noticed within.
const RECHECK: Duration = Duration::from_millis(50);

/// At most its width of holders at once.
pub struct Permits {
    width: &'static Tunable,
    held: Mutex<usize>,
    freed: Condvar,
}

/// A held permit, returned when dropped.
pub struct Permit<'a> {
    of: &'a Permits,
}

impl Permits {
    /// A gate admitting `width` holders at once.
    pub const fn new(width: &'static Tunable) -> Self {
        Permits {
            width,
            held: Mutex::new(0),
            freed: Condvar::new(),
        }
    }

    /// The width the gate admits to now: at least one, so the gate never
    /// closes on work already queued behind it.
    pub fn width(&self) -> usize {
        self.width.count().max(1)
    }

    /// Wait for a permit and hold it.
    pub fn acquire(&self) -> Permit<'_> {
        let mut held = self.held.lock().unwrap();
        while *held >= self.width() {
            held = self.freed.wait_timeout(held, RECHECK).unwrap().0;
        }
        *held += 1;
        Permit { of: self }
    }

    /// One more place for a holder that already holds `held`: waited for when
    /// it holds none, taken only if one is free when it holds some.
    ///
    /// A holder that waited while it held places would keep them from the
    /// holders it waits on, and holders that each keep some and want more
    /// deadlock with the gate full. Taking without waiting, a holder with
    /// places goes on to finish the work they cover, which hands them back.
    pub fn next_place(&self, held: usize) -> Option<Permit<'_>> {
        if held == 0 {
            return Some(self.acquire());
        }
        let mut now = self.held.lock().unwrap();
        if *now >= self.width() {
            return None;
        }
        *now += 1;
        Some(Permit { of: self })
    }

    /// Permits not held now.
    pub fn available(&self) -> usize {
        self.width().saturating_sub(*self.held.lock().unwrap())
    }

    /// Permits held now.
    pub fn held(&self) -> usize {
        *self.held.lock().unwrap()
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        *self.of.held.lock().unwrap() -= 1;
        self.of.freed.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// A width of its own, so no test moves another's.
    fn width(n: usize) -> &'static Tunable {
        Box::leak(Box::new(Tunable::new(
            "test.width",
            "",
            n as f64,
            0.0,
            1024.0,
        )))
    }

    /// A permit is returned when dropped.
    #[test]
    fn a_permit_is_returned_when_dropped() {
        let p = Permits::new(width(2));
        let a = p.acquire();
        let b = p.acquire();
        assert_eq!(p.available(), 0);
        drop(a);
        assert_eq!(p.available(), 1);
        drop(b);
        assert_eq!(p.available(), 2);
    }

    /// **A narrower width takes no place from anyone**: the holders past it
    /// keep theirs, and no one is let in until the count is under it.
    #[test]
    fn a_narrower_width_takes_no_place_and_admits_none_until_under_it() {
        let w = width(3);
        let p = Permits::new(w);
        let mut held: Vec<_> = (0..3).map(|_| p.acquire()).collect();
        w.set(None, 1.0).unwrap();
        assert_eq!((p.width(), p.held(), p.available()), (1, 3, 0));
        assert!(p.next_place(1).is_none(), "over the width: none");
        held.truncate(1);
        assert!(p.next_place(1).is_none(), "at the width: none");
        held.clear();
        assert!(p.next_place(1).is_some(), "under it: one");
    }

    /// **A wider width lets a waiting holder in**, without a place handed back.
    #[test]
    fn a_wider_width_lets_a_waiter_in() {
        let w = width(1);
        let p = Permits::new(w);
        let _first = p.acquire();
        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                let _second = p.acquire();
                p.held()
            });
            w.set(None, 2.0).unwrap();
            assert_eq!(waiter.join().unwrap(), 2);
        });
    }

    /// **A width of none admits one**: a gate of none would close on the work
    /// queued behind it.
    #[test]
    fn a_width_of_none_admits_one() {
        let p = Permits::new(width(0));
        assert_eq!(p.width(), 1);
        let _one = p.acquire();
    }

    /// **A holder with places never waits for another**, and one with none
    /// does: the gate full, a holder holding some is told there is none.
    #[test]
    fn a_holder_with_places_is_never_made_to_wait() {
        let p = Permits::new(width(2));
        let first = p.next_place(0).expect("an empty holder waits and gets one");
        let second = p.next_place(1).expect("one is free");
        assert!(p.next_place(2).is_none(), "the gate is full");
        drop(first);
        assert!(p.next_place(1).is_some());
        drop(second);
    }

    /// **Units sharing the gate never hold more than it allows, and all
    /// finish**: each tops its window up without waiting while it holds
    /// places, waits only when it holds none, and gives a place back as each
    /// of its turns ends.
    #[test]
    fn units_sharing_the_gate_stay_within_it_and_all_finish() {
        let p = Permits::new(width(4));
        let (now, most, done) = (
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        );
        std::thread::scope(|s| {
            for _ in 0..9 {
                s.spawn(|| {
                    let (mut submitted, mut held) = (0, Vec::new());
                    while submitted < 30 || !held.is_empty() {
                        while submitted < 30 {
                            let Some(place) = p.next_place(held.len()) else {
                                break;
                            };
                            let n = now.fetch_add(1, Ordering::SeqCst) + 1;
                            most.fetch_max(n, Ordering::SeqCst);
                            held.push(place);
                            submitted += 1;
                        }
                        std::thread::yield_now();
                        // Counted out before the place goes back, so the
                        // count never trails a place another thread holds.
                        if let Some(place) = held.pop() {
                            now.fetch_sub(1, Ordering::SeqCst);
                            done.fetch_add(1, Ordering::SeqCst);
                            drop(place);
                        }
                    }
                });
            }
        });
        assert_eq!(done.load(Ordering::SeqCst), 9 * 30);
        let most = most.load(Ordering::SeqCst);
        assert!((1..=4).contains(&most), "{most} held at once");
        assert_eq!(p.available(), 4);
    }

    /// **Never more than its width hold at once**, however many threads ask.
    #[test]
    fn never_more_than_its_width_hold_at_once() {
        let p = Permits::new(width(3));
        let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for _ in 0..12 {
                s.spawn(|| {
                    for _ in 0..50 {
                        let _held = p.acquire();
                        let n = now.fetch_add(1, Ordering::SeqCst) + 1;
                        most.fetch_max(n, Ordering::SeqCst);
                        std::thread::yield_now();
                        now.fetch_sub(1, Ordering::SeqCst);
                    }
                });
            }
        });
        let most = most.load(Ordering::SeqCst);
        assert!((1..=3).contains(&most), "{most} held at once");
        assert_eq!(p.available(), 3);
    }
}
