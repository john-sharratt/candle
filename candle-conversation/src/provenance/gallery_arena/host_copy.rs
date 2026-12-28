//! A copy of every uploaded turn's pages in ordinary host memory, so a turn the
//! card gave up goes back with one copy over the link.
//!
//! Without it an evicted turn is read from the log and transposed again: 20,000
//! turns, 7 GiB, took 11 s on BlackWorld (2026-12-28), nearly all of it the
//! reads, with every conversation waiting. The pages are held exactly as the card
//! holds them — the tokens the turn's mask keeps, the layer groups its readers
//! weigh, at the slot stride — so putting them back computes nothing.
//!
//! **Pageable, never pinned.** Page-locked memory is the expert cache's: experts
//! stream every step, and these pages move only when the card took its ground
//! back.
//!
//! A copy answers only for the content, groups and tokens it was made from, and it
//! goes when no scan can read its turn any more (`gallery_sweep`), so it is bounded
//! by what the substrates declare. Kept only on a machine with memory to spare
//! ([`kept_on`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use crate::persistence::streams::StreamId;

use super::dedup::KeepMask;
use super::groups::GroupSet;
use super::held::{Held, Standing};
use super::reports::ResidentRun;

/// The least host memory a machine needs to keep the copies: 128 GiB.
pub const HOST_COPY_MIN_RAM: u64 = 128 << 30;

/// Whether a machine with `ram` bytes of memory keeps the copies. They are as large
/// as the gallery, 7 GiB on BlackWorld's 189 GB; on a 64 GB machine that is memory
/// the expert cache and the engine's own heap already need
/// (`candle::vram::HostRamBudget`).
pub fn kept_on(ram: u64) -> bool {
    ram >= HOST_COPY_MIN_RAM
}

/// One turn's pages, as the card holds them.
pub(super) struct HostTurn {
    fingerprint: u64,
    held: Held,
    mask: Arc<KeepMask>,
    pages: Vec<u64>,
    made: Instant,
}

impl HostTurn {
    pub(super) fn new(fingerprint: u64, held: Held, mask: Arc<KeepMask>, pages: Vec<u64>) -> Self {
        Self {
            fingerprint,
            held,
            mask,
            pages,
            made: Instant::now(),
        }
    }

    /// The pages, `stride_words` a page, laid end to end.
    pub(super) fn pages(&self) -> &[u64] {
        &self.pages
    }

    fn bytes(&self) -> u64 {
        std::mem::size_of_val(self.pages.as_slice()) as u64
    }
}

/// Every turn's copy. Its lock is a leaf: nothing is taken under it.
pub(super) struct HostCopies {
    kept: bool,
    turns: Mutex<HashMap<StreamId, Arc<HostTurn>>>,
}

impl HostCopies {
    pub(super) fn new(kept: bool) -> Self {
        Self {
            kept,
            turns: Mutex::new(HashMap::new()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<StreamId, Arc<HostTurn>>> {
        self.turns.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether this machine keeps copies at all.
    pub(super) fn kept(&self) -> bool {
        self.kept
    }

    /// Hold `turn` as `sid`'s copy, in place of any older one.
    pub(super) fn keep(&self, sid: StreamId, turn: HostTurn) {
        if self.kept {
            self.lock().insert(sid, Arc::new(turn));
        }
    }

    /// `sid`'s copy, when it is of the content `fingerprint` names and holds
    /// exactly `groups` of the tokens `mask` keeps.
    pub(super) fn serving(
        &self,
        sid: StreamId,
        fingerprint: u64,
        groups: GroupSet,
        mask: &KeepMask,
    ) -> Option<Arc<HostTurn>> {
        let turn = self.lock().get(&sid).cloned()?;
        (turn.fingerprint == fingerprint && turn.held.groups == groups && *turn.mask == *mask)
            .then_some(turn)
    }

    /// What `sid`'s copy holds: an upload of a turn the card gave up widens over it,
    /// as one still resident is widened over, so the copy goes on serving a reader
    /// that weighs less than the readers before it did.
    pub(super) fn standing(&self, sid: StreamId) -> Option<Standing> {
        self.lock().get(&sid).map(|t| Standing {
            fingerprint: t.fingerprint,
            held: t.held,
        })
    }

    /// Give up `sid`'s copy, answering whether there was one.
    pub(super) fn forget(&self, sid: StreamId) -> bool {
        self.lock().remove(&sid).is_some()
    }

    /// Bytes the copies hold.
    pub(super) fn bytes(&self) -> u64 {
        self.lock().values().map(|t| t.bytes()).sum()
    }

    /// The turns held here for which `resident` answers no, as the sweep judges
    /// them.
    pub(super) fn runs_without(&self, resident: impl Fn(&StreamId) -> bool) -> Vec<ResidentRun> {
        self.lock()
            .iter()
            .filter(|(sid, _)| !resident(sid))
            .map(|(sid, t)| ResidentRun {
                sid: *sid,
                bytes: t.bytes(),
                idle: t.made.elapsed(),
                holder: t.held.holder,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::dedup::Keep;
    use super::super::holder::Holder;
    use super::*;
    use crate::persistence::content_hash::turn_stream_id;

    fn turn(fingerprint: u64, groups: GroupSet, mask: KeepMask, pages: Vec<u64>) -> HostTurn {
        let held = Held {
            holder: Holder::Shared,
            groups,
            keep: Keep::All,
        };
        HostTurn::new(fingerprint, held, Arc::new(mask), pages)
    }

    /// Kept at 128 GiB and above: BlackWorld's 189 GB, not WhiteWorld's 64 or the
    /// laptop's 32.
    #[test]
    fn only_a_machine_with_memory_to_spare_keeps_copies() {
        let gib = 1u64 << 30;
        assert!(kept_on(189 * gib));
        assert!(kept_on(128 * gib));
        assert!(!kept_on(128 * gib - 1));
        assert!(!kept_on(64 * gib));
        assert!(!kept_on(32 * gib));
    }

    /// **A copy answers for exactly what it was made from**: another content,
    /// another set of groups or another choice of tokens is not served, and a newer
    /// copy replaces the older.
    #[test]
    fn a_copy_serves_only_what_it_was_made_from() {
        let copies = HostCopies::new(true);
        let sid = turn_stream_id(1, 1);
        let all = GroupSet::all(3);
        let one = GroupSet::default().with(1);
        copies.keep(sid, turn(7, all, KeepMask::all(40), vec![1, 2, 3]));
        let serves = |fp, groups, mask: &KeepMask| {
            copies
                .serving(sid, fp, groups, mask)
                .map(|t| t.pages().to_vec())
        };
        assert_eq!(serves(7, all, &KeepMask::all(40)), Some(vec![1, 2, 3]));
        assert_eq!(serves(8, all, &KeepMask::all(40)), None);
        assert_eq!(serves(7, one, &KeepMask::all(40)), None);
        assert_eq!(serves(7, all, &KeepMask::all(39)), None);
        let some = KeepMask::from_bools(&[true, false, true]);
        assert_eq!(serves(7, all, &some), None);
        assert_eq!(copies.bytes(), 24);

        copies.keep(sid, turn(8, one, some.clone(), vec![9]));
        assert_eq!(serves(7, all, &KeepMask::all(40)), None);
        assert_eq!(serves(8, one, &some), Some(vec![9]));
        assert_eq!(copies.bytes(), 8);
        assert!(copies.forget(sid));
        assert!(!copies.forget(sid));
        assert_eq!(copies.bytes(), 0);
    }

    /// The sweep is told of the copies whose turns the card does not hold.
    #[test]
    fn the_sweep_hears_of_turns_only_the_host_holds() {
        let copies = HostCopies::new(true);
        let (on_card, off) = (turn_stream_id(1, 1), turn_stream_id(1, 2));
        for sid in [on_card, off] {
            copies.keep(sid, turn(7, GroupSet::all(3), KeepMask::all(1), vec![0; 4]));
        }
        let runs = copies.runs_without(|sid| *sid == on_card);
        assert_eq!(runs.len(), 1);
        assert_eq!((runs[0].sid, runs[0].bytes), (off, 32));
    }

    /// A machine that keeps none holds none.
    #[test]
    fn a_small_machine_holds_nothing() {
        let copies = HostCopies::new(false);
        let sid = turn_stream_id(1, 1);
        copies.keep(sid, turn(7, GroupSet::all(3), KeepMask::all(1), vec![0; 4]));
        assert_eq!(copies.bytes(), 0);
        assert!(copies.standing(sid).is_none());
    }
}
