//! What each segment ordinal held the last time a wave of the same kind
//! reached it — the prediction a segment's mode is decided by before it is
//! recorded (`hub::start_segment`).
//!
//! **Kept per kind of wave, not per ordinal alone.** A decode step opens
//! several waves of its own — the draft walk, the verify, the forward — one
//! after another, and each puts different launches at the same ordinal. Kept
//! by ordinal alone, the prediction for a verify segment was what the draft
//! walk put there a moment earlier: a key the segment never has. Every trial
//! counts its hits on the prediction, so the shapes the library held were
//! credited only on the rare wave that followed one of its own kind — on `.5`
//! (2026-10-17) four trials judged 1,472 shapes and banned every one as
//! rarely hit while those same shapes recurred at a handful of widths. A wave's
//! kind is where it was opened: the `#[track_caller]` location of
//! `CudaDevice::begin_wave_capture`.

use super::exec::{NodeDims, NodeKey};
use std::collections::HashMap;
use std::panic::Location;

/// A recorded segment's `(topology, shape)`: the topology is what the library
/// judges (`regime::Key`), the shape what the diagnostics compare.
pub(super) type Recorded = (u64, u64);

/// Where a wave was opened: the file, line and column of its
/// `begin_wave_capture`.
pub(super) type WaveKind = (&'static str, u32, u32);

/// The kind of the wave `at` opens.
pub(super) fn wave_kind(at: &'static Location<'static>) -> WaveKind {
    (at.file(), at.line(), at.column())
}

/// One wave kind's history, by segment ordinal.
#[derive(Default)]
pub(super) struct Ordinals {
    /// The topology each ordinal held in the last wave that recorded it —
    /// what a new topology is compared against when it is logged.
    pub(super) topology: Vec<Vec<NodeKey>>,
    /// The node dimensions each ordinal held in the last wave that recorded
    /// it — what a new shape of the same topology is compared against.
    pub(super) dims: Vec<Vec<NodeDims>>,
    /// What each ordinal held in the last wave that recorded it — the
    /// prediction a segment's mode is decided by.
    pub(super) key: Vec<Option<Recorded>>,
    /// Whether each ordinal's last two recordings held the same topology: its
    /// prediction has held at least once, so an eager run of it is likely what
    /// was predicted ([`Self::stable`]).
    stable: Vec<bool>,
    /// Segments each ordinal has run eagerly in a row on its prediction alone
    /// (`hub::RECHECK_EVERY`).
    pub(super) eager_runs: Vec<u32>,
    /// Recordings in a row of each ordinal that the library held nothing for
    /// — each run once and dropped ([`Self::missed_twice`]).
    misses: Vec<u32>,
}

impl Ordinals {
    /// What `ordinal` is predicted to hold.
    pub(super) fn predicted(&self, ordinal: usize) -> Option<Recorded> {
        self.key.get(ordinal).copied().flatten()
    }

    /// `ordinal` recorded `what`: it becomes the prediction, stable if its
    /// topology is the one the prediction already named — at whatever shape,
    /// since every shape of a topology folds into one executable and the
    /// regime judges topologies.
    pub(super) fn recorded(&mut self, ordinal: usize, what: Recorded) {
        self.reach(ordinal);
        self.stable[ordinal] = self.key[ordinal].map(|(topology, _)| topology) == Some(what.0);
        self.key[ordinal] = Some(what);
    }

    /// Whether `ordinal`'s prediction held the last time it was recorded.
    ///
    /// **What an eager run of a trial is credited by.** An eager segment is
    /// never recorded, so its real topology is unknown and its timing goes to
    /// the prediction; on `.5` (2026-10-17) about a fifth of a trial's
    /// recorded candidates had been predicted as something else, and their
    /// eager twins' timings landed on the wrong topology's median. A prediction
    /// that has held at least once is the evidence an eager run is what it
    /// was predicted to be.
    pub(super) fn stable(&self, ordinal: usize) -> bool {
        self.stable.get(ordinal).copied().unwrap_or(false)
    }

    /// `ordinal`'s recording just ran: kept or folded (`missed` false), or
    /// instantiated for its one launch because the library held nothing for
    /// it (`missed` true).
    pub(super) fn ran(&mut self, ordinal: usize, missed: bool) {
        self.reach(ordinal);
        self.misses[ordinal] = if missed {
            self.misses[ordinal].saturating_add(1)
        } else {
            0
        };
    }

    /// Whether `ordinal`'s last two recordings both missed the library.
    ///
    /// **What running an ordinal as issued on its prediction is trusted by.**
    /// Unrecorded, a prediction never changes until the ordinal's periodic
    /// recheck, so one miss trusted sent the ordinal eager for
    /// `hub::RECHECK_EVERY` waves: on Qwen4-35B decode on the RTX 3090
    /// (2026-12-14) a profiling sample one forward in 40 put event records into
    /// every segment of its wave, each ordinal predicted that unheld topology,
    /// and the lock graphed 0.6 of ~4.3 segments a wave. After one miss the
    /// ordinal records again and is back on what the library holds; one that
    /// misses twice running — whatever topologies it met — has really moved.
    pub(super) fn missed_twice(&self, ordinal: usize) -> bool {
        self.misses.get(ordinal).is_some_and(|&m| m >= 2)
    }

    /// Grow every table to hold `ordinal`.
    pub(super) fn reach(&mut self, ordinal: usize) {
        let n = ordinal + 1;
        if self.topology.len() < n {
            self.topology.resize_with(n, Vec::new);
        }
        if self.dims.len() < n {
            self.dims.resize_with(n, Vec::new);
        }
        if self.key.len() < n {
            self.key.resize(n, None);
        }
        if self.stable.len() < n {
            self.stable.resize(n, false);
        }
        if self.eager_runs.len() < n {
            self.eager_runs.resize(n, 0);
        }
        if self.misses.len() < n {
            self.misses.resize(n, 0);
        }
    }
}

/// Every wave kind's [`Ordinals`].
#[derive(Default)]
pub(super) struct OrdinalHistory {
    by_kind: HashMap<WaveKind, Ordinals>,
}

impl OrdinalHistory {
    /// `kind`'s history, grown to hold `ordinal`.
    pub(super) fn at(&mut self, kind: WaveKind, ordinal: usize) -> &mut Ordinals {
        let o = self.by_kind.entry(kind).or_default();
        o.reach(ordinal);
        o
    }

    /// Forget every prediction.
    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.by_kind.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VERIFY: WaveKind = ("spec.rs", 338, 9);
    const DRAFT: WaveKind = ("draft_walk.rs", 171, 9);

    /// **Each kind of wave predicts from its own history**: a draft wave
    /// recording ordinal 0 between two verify waves leaves the verify's
    /// prediction for ordinal 0 standing.
    #[test]
    fn kinds_of_wave_keep_their_own_predictions() {
        let mut h = OrdinalHistory::default();
        h.at(VERIFY, 0).key[0] = Some((1, 10));
        h.at(DRAFT, 0).key[0] = Some((2, 20));
        assert_eq!(h.at(VERIFY, 0).predicted(0), Some((1, 10)));
        assert_eq!(h.at(DRAFT, 0).predicted(0), Some((2, 20)));
    }

    /// An ordinal no wave of the kind has reached predicts nothing, and
    /// reaching it grows every table.
    #[test]
    fn an_unreached_ordinal_predicts_nothing() {
        let mut h = OrdinalHistory::default();
        let o = h.at(VERIFY, 3);
        assert_eq!(o.predicted(3), None);
        assert_eq!(o.predicted(7), None);
        assert_eq!(
            (
                o.topology.len(),
                o.dims.len(),
                o.key.len(),
                o.eager_runs.len()
            ),
            (4, 4, 4, 4)
        );
    }

    /// **A prediction is stable once its topology has held**: the first
    /// recording of an ordinal is not, the same topology recorded again is —
    /// at another shape too — and another topology recorded next is not.
    #[test]
    fn a_prediction_is_stable_once_it_has_held() {
        let mut h = OrdinalHistory::default();
        let o = h.at(VERIFY, 2);
        assert!(!o.stable(2), "never recorded");
        o.recorded(2, (1, 10));
        assert!(!o.stable(2), "recorded once: nothing to have held");
        o.recorded(2, (1, 10));
        assert!(o.stable(2), "the same again: held");
        o.recorded(2, (1, 11));
        assert!(o.stable(2), "another shape of the topology: still held");
        assert_eq!(o.predicted(2), Some((1, 11)));
        o.recorded(2, (2, 11));
        assert!(!o.stable(2), "another topology: the prediction missed");
        assert!(!o.stable(9), "past the end: not stable");
    }

    /// **An ordinal has missed twice only when its last two recordings both
    /// missed**: one miss is not enough, a fold or a kept instantiation between
    /// two misses starts the count again, and misses of different topologies
    /// count alike.
    #[test]
    fn an_ordinal_has_missed_twice_only_on_two_misses_running() {
        let mut h = OrdinalHistory::default();
        let o = h.at(VERIFY, 1);
        assert!(!o.missed_twice(1), "never recorded");
        o.ran(1, true);
        assert!(!o.missed_twice(1), "one miss");
        o.ran(1, false);
        o.ran(1, true);
        assert!(!o.missed_twice(1), "a fold between two misses");
        o.recorded(1, (7, 70));
        o.ran(1, true);
        assert!(o.missed_twice(1), "two misses running, of any topologies");
        o.ran(1, true);
        assert!(o.missed_twice(1), "and every miss after them");
        o.ran(1, false);
        assert!(!o.missed_twice(1), "a fold clears it");
        assert!(!o.missed_twice(9), "past the end");
    }

    /// A clear forgets every kind's predictions.
    #[test]
    fn a_clear_forgets_every_prediction() {
        let mut h = OrdinalHistory::default();
        h.at(VERIFY, 0).key[0] = Some((1, 10));
        h.clear();
        assert_eq!(h.at(VERIFY, 0).predicted(0), None);
    }
}
