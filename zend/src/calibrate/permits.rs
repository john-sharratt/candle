//! A counting gate: at most its width of holders at once, the rest waiting.
//!
//! A calibration's draft forks from its unit's whole reading, so drafts are
//! held to the width the layer reads at; its thinking and prefill carry only
//! the system prompt and a question, so more units are in flight than drafts,
//! and a unit thinking does not hold a draft's place.
//!
//! The width can be changed while the gate is in use ([`Permits::set_width`]):
//! a wider gate lets waiting holders in at once, and a narrower one takes no
//! place from anyone — holders past the new width keep theirs until they hand
//! them back, and none is let in until the count is under it.

use std::sync::{Condvar, Mutex};

/// How many may hold, and how many do.
struct Gate {
    width: usize,
    held: usize,
}

/// At most its width of holders at once.
pub struct Permits {
    gate: Mutex<Gate>,
    freed: Condvar,
}

/// A held permit, returned when dropped.
pub struct Permit<'a> {
    of: &'a Permits,
}

impl Permits {
    pub const fn new(width: usize) -> Self {
        Permits {
            gate: Mutex::new(Gate { width, held: 0 }),
            freed: Condvar::new(),
        }
    }

    /// The width the gate admits to.
    pub fn width(&self) -> usize {
        self.gate.lock().unwrap().width
    }

    /// Admit at most `width` holders from now on — at least one, so the gate
    /// never closes on work already queued behind it.
    pub fn set_width(&self, width: usize) {
        self.gate.lock().unwrap().width = width.max(1);
        self.freed.notify_all();
    }

    /// Wait for a permit and hold it.
    pub fn acquire(&self) -> Permit<'_> {
        let mut gate = self.gate.lock().unwrap();
        while gate.held >= gate.width {
            gate = self.freed.wait(gate).unwrap();
        }
        gate.held += 1;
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
        let mut gate = self.gate.lock().unwrap();
        if gate.held >= gate.width {
            return None;
        }
        gate.held += 1;
        Some(Permit { of: self })
    }

    /// Permits not held now.
    pub fn available(&self) -> usize {
        let gate = self.gate.lock().unwrap();
        gate.width.saturating_sub(gate.held)
    }

    /// Permits held now.
    pub fn held(&self) -> usize {
        self.gate.lock().unwrap().held
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        self.of.gate.lock().unwrap().held -= 1;
        self.of.freed.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// A permit is returned when dropped.
    #[test]
    fn a_permit_is_returned_when_dropped() {
        let p = Permits::new(2);
        let a = p.acquire();
        let b = p.acquire();
        assert_eq!(p.available(), 0);
        drop(a);
        assert_eq!(p.available(), 1);
        drop(b);
        assert_eq!(p.available(), 2);
    }

    /// **A narrower gate takes no place from anyone**: the holders past the
    /// new width keep theirs, and no one is let in until the count is under it.
    #[test]
    fn a_narrower_gate_takes_no_place_and_admits_none_until_under_it() {
        let p = Permits::new(3);
        let held: Vec<_> = (0..3).map(|_| p.acquire()).collect();
        p.set_width(1);
        assert_eq!((p.width(), p.held(), p.available()), (1, 3, 0));
        assert!(p.next_place(1).is_none(), "over the width: none");
        let mut held = held;
        held.truncate(1);
        assert_eq!(p.held(), 1);
        assert!(p.next_place(1).is_none(), "at the width: none");
        held.clear();
        assert!(p.next_place(1).is_some(), "under it: one");
    }

    /// **A wider gate lets a waiting holder in at once.**
    #[test]
    fn a_wider_gate_lets_a_waiter_in() {
        let p = Permits::new(1);
        let _first = p.acquire();
        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                let _second = p.acquire();
                p.held()
            });
            while !waiter.is_finished() {
                p.set_width(2);
                std::thread::yield_now();
            }
            assert_eq!(waiter.join().unwrap(), 2);
        });
        assert_eq!(p.width(), 2);
    }

    /// **The width is never set to nothing**: a gate of none would close on
    /// the work queued behind it.
    #[test]
    fn the_width_is_never_none() {
        let p = Permits::new(4);
        p.set_width(0);
        assert_eq!(p.width(), 1);
    }

    /// **A holder with places never waits for another**, and one with none
    /// does: the gate full, a holder holding some is told there is none.
    #[test]
    fn a_holder_with_places_is_never_made_to_wait() {
        let p = Permits::new(2);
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
        let p = Permits::new(4);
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

    /// **Never more than `n` hold at once**, however many threads ask.
    #[test]
    fn never_more_than_n_hold_at_once() {
        let p = Permits::new(3);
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
