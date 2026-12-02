//! One belief-scan launch as owned data — what a thread that is not the
//! arena's scan thread sends there to run ([`super::BeliefArena`]).
//!
//! A [`PagedSegment`] borrows its turns' signatures from the scan that built
//! it. Held, a stored window is its shared blob (a reference count, not a
//! copy) and decoded signatures are copied once; the arena's thread reads the
//! held launch back as the very segments it was built from.

use std::sync::Arc;
use std::time::Instant;

use super::super::sig_v2::{ProbeRows, SigRecord};
use super::super::{SigWindow, VoteLaw};
use super::scan_split::{self, ArenaScanSplit};
use super::{
    GalleryArena, GroupSet, Holder, Keep, PagedSegment, PagedWindow, ScanPlan, TokenStats,
    TokenVotes, TurnSigs,
};
use crate::persistence::streams::StreamId;

/// A turn's signatures, held.
#[derive(Clone, Debug)]
pub(super) enum HeldSigs {
    Decoded(Arc<[SigRecord]>),
    Encoded(SigWindow),
}

impl HeldSigs {
    fn of(sigs: TurnSigs<'_>) -> Self {
        match sigs {
            TurnSigs::Decoded(s) => Self::Decoded(Arc::from(s)),
            TurnSigs::Encoded(w) => Self::Encoded(w.clone()),
        }
    }

    fn view(&self) -> TurnSigs<'_> {
        match self {
            Self::Decoded(s) => TurnSigs::Decoded(s),
            Self::Encoded(w) => TurnSigs::Encoded(w),
        }
    }
}

/// A [`PagedWindow`], held.
#[derive(Clone, Debug)]
pub(super) struct HeldWindow {
    pub(super) sid: StreamId,
    pub(super) fingerprint: u64,
    pub(super) turn: HeldSigs,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) case: usize,
}

/// A [`PagedSegment`], held.
#[derive(Clone, Debug)]
pub struct HeldSegment {
    pub(super) windows: Vec<HeldWindow>,
    pub(super) n_cases: usize,
    pub(super) holder: Holder,
    pub(super) groups: GroupSet,
    pub(super) keep: Keep,
    pub(super) law: VoteLaw,
}

impl HeldSegment {
    pub fn of(segment: &PagedSegment<'_>) -> Self {
        Self {
            windows: segment
                .windows
                .iter()
                .map(|w| HeldWindow {
                    sid: w.sid,
                    fingerprint: w.fingerprint,
                    turn: HeldSigs::of(w.turn),
                    start: w.start,
                    end: w.end,
                    case: w.case,
                })
                .collect(),
            n_cases: segment.n_cases,
            holder: segment.holder,
            groups: segment.groups,
            keep: segment.keep,
            law: segment.law,
        }
    }

    /// The segment this was held from.
    pub fn view(&self) -> PagedSegment<'_> {
        PagedSegment {
            windows: self
                .windows
                .iter()
                .map(|w| PagedWindow {
                    sid: w.sid,
                    fingerprint: w.fingerprint,
                    turn: w.turn.view(),
                    start: w.start,
                    end: w.end,
                    case: w.case,
                })
                .collect(),
            n_cases: self.n_cases,
            holder: self.holder,
            groups: self.groups,
            keep: self.keep,
            law: self.law,
        }
    }
}

/// Which launch, and what it weighs.
#[derive(Clone, Debug)]
pub(super) enum Launch {
    Weighted(Vec<f32>),
    SegmentWeighted(Vec<Vec<f32>>),
    /// [`GalleryArena::scan_keyed`] under `plan`'s index: with no segments
    /// held, run only on an index cached under it ([`ScanAnswer::Unindexed`]
    /// otherwise); with them, built from them when none is.
    Keyed {
        plan: ScanPlan,
        weights: Vec<Vec<f32>>,
    },
    Votes,
    Stats,
}

/// One launch of [`super::BeliefArena`], held. See the module documentation.
#[derive(Clone, Debug)]
pub struct HeldScan {
    pub(super) segments: Vec<HeldSegment>,
    pub(super) probes: Vec<Vec<ProbeRows>>,
    pub(super) launch: Launch,
    /// When the launch was held, ready to send.
    pub(super) sent: Instant,
    /// What holding it cost the sending thread.
    pub(super) hold_us: u64,
}

/// What a [`HeldScan`] answers, its error as text: a launch's error crosses a
/// thread, and only what it says is read on the other side.
#[derive(Debug, PartialEq)]
pub enum ScanAnswer {
    Scores(Result<Vec<Vec<f32>>, String>),
    Votes(Result<TokenVotes, String>),
    Stats(Result<TokenStats, String>),
    /// A keyed launch sent without its segments found no index cached under
    /// its plan: send them, and it is built.
    Unindexed,
}

/// A [`HeldScan`]'s answer, and where the arena's time went running it — the
/// scan that sent it counts that as its own ([`scan_split::merge`]).
#[derive(Debug, PartialEq)]
pub struct ScanReply {
    pub answer: ScanAnswer,
    pub split: ArenaScanSplit,
}

impl HeldScan {
    fn held(segments: &[PagedSegment], probes: &[&[ProbeRows]], launch: Launch) -> Self {
        let t_hold = Instant::now();
        let segments = segments.iter().map(HeldSegment::of).collect();
        let probes = probes.iter().map(|p| p.to_vec()).collect();
        Self {
            segments,
            probes,
            launch,
            sent: Instant::now(),
            hold_us: t_hold.elapsed().as_micros() as u64,
        }
    }

    /// [`GalleryArena::scan_weighted`], held.
    pub fn weighted(segments: &[PagedSegment], probes: &[&[ProbeRows]], weights: &[f32]) -> Self {
        Self::held(segments, probes, Launch::Weighted(weights.to_vec()))
    }

    /// [`GalleryArena::scan_segment_weighted`], held.
    pub fn segment_weighted(
        segments: &[PagedSegment],
        probes: &[&[ProbeRows]],
        weights: &[&[f32]],
    ) -> Self {
        Self::held(
            segments,
            probes,
            Launch::SegmentWeighted(weights.iter().map(|w| w.to_vec()).collect()),
        )
    }

    /// [`GalleryArena::scan_votes`], held.
    pub fn votes(segments: &[PagedSegment], probes: &[&[ProbeRows]]) -> Self {
        Self::held(segments, probes, Launch::Votes)
    }

    /// [`GalleryArena::scan_stats`], held.
    pub fn stats(segments: &[PagedSegment], probes: &[&[ProbeRows]]) -> Self {
        Self::held(segments, probes, Launch::Stats)
    }

    /// [`GalleryArena::scan_keyed`], held: under `plan`'s index, built from
    /// `segments` when none is cached — or, with no segments, run only on a
    /// cached one.
    pub fn keyed(
        plan: &ScanPlan,
        segments: &[PagedSegment],
        probes: &[&[ProbeRows]],
        weights: &[&[f32]],
    ) -> Self {
        Self::held(
            segments,
            probes,
            Launch::Keyed {
                plan: plan.clone(),
                weights: weights.iter().map(|w| w.to_vec()).collect(),
            },
        )
    }

    /// The segments, as the scan that sent them built them.
    pub fn segments(&self) -> Vec<PagedSegment<'_>> {
        self.segments.iter().map(HeldSegment::view).collect()
    }

    /// The probes, as the scan that sent them passed them.
    pub fn probes(&self) -> Vec<&[ProbeRows]> {
        self.probes.iter().map(Vec::as_slice).collect()
    }

    /// Run the launch on `arena` — on its scan thread — counting its time
    /// apart from that thread's own scans.
    pub fn run(&self, arena: &GalleryArena) -> ScanReply {
        let queue_us = self.sent.elapsed().as_micros() as u64;
        let t_view = Instant::now();
        let segments = self.segments();
        let probes = self.probes();
        let view_us = t_view.elapsed().as_micros() as u64;
        let text = |e: candle::Error| e.to_string();
        let (answer, split) = scan_split::apart(|| match &self.launch {
            Launch::Weighted(w) => {
                ScanAnswer::Scores(arena.scan_weighted(&segments, &probes, w).map_err(text))
            }
            Launch::SegmentWeighted(w) => {
                let w: Vec<&[f32]> = w.iter().map(Vec::as_slice).collect();
                ScanAnswer::Scores(
                    arena
                        .scan_segment_weighted(&segments, &probes, &w)
                        .map_err(text),
                )
            }
            Launch::Keyed { plan, weights } => {
                let w: Vec<&[f32]> = weights.iter().map(Vec::as_slice).collect();
                if self.segments.is_empty() {
                    match arena.scan_reused(plan, &probes, &w) {
                        Some(scored) => ScanAnswer::Scores(scored.map_err(text)),
                        None => ScanAnswer::Unindexed,
                    }
                } else {
                    let build = || self.segments();
                    ScanAnswer::Scores(arena.scan_keyed(plan, &build, &probes, &w).map_err(text))
                }
            }
            Launch::Votes => ScanAnswer::Votes(arena.scan_votes(&segments, &probes).map_err(text)),
            Launch::Stats => ScanAnswer::Stats(arena.scan_stats(&segments, &probes).map_err(text)),
        });
        ScanReply {
            answer,
            split: self.counted(split, queue_us, view_us),
        }
    }

    /// `split` with this launch counted as held: what holding it cost the
    /// sender, its `queue_us` waiting for the scan thread and its `view_us`
    /// laid back out there.
    fn counted(&self, mut split: ArenaScanSplit, queue_us: u64, view_us: u64) -> ArenaScanSplit {
        split.held += 1;
        split.hold_us += self.hold_us;
        split.queue_us += queue_us;
        split.view_us += view_us;
        split
    }

    /// The answer when there is no arena to run on: the scheduler that said it
    /// had one has since lost it. Says so in the shape the launch answers.
    pub fn no_arena(&self) -> ScanReply {
        let gone = "the scheduler has no gallery arena".to_string();
        ScanReply {
            answer: match self.launch {
                Launch::Votes => ScanAnswer::Votes(Err(gone)),
                Launch::Stats => ScanAnswer::Stats(Err(gone)),
                _ => ScanAnswer::Scores(Err(gone)),
            },
            split: ArenaScanSplit::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::sig_v2::{encode_history, models::qwen4exp, SIG_BYTES};

    fn sig(fill: u8) -> SigRecord {
        SigRecord([fill; SIG_BYTES])
    }

    fn probe(fill: i8) -> ProbeRows {
        ProbeRows {
            values: std::array::from_fn(|_| vec![fill; 512]),
            scales: std::array::from_fn(|_| vec![1.0; 2]),
        }
    }

    /// **A held segment reads back as the segment it was held from**: every
    /// window's stream, fingerprint, range, case and signatures, the case
    /// count, holder, groups and keep — for a stored window and decoded
    /// signatures alike.
    #[test]
    fn a_held_segment_reads_back_as_itself() {
        let decoded = vec![sig(1), sig(2), sig(3)];
        let stored = SigWindow::new(Arc::from(encode_history(
            &qwen4exp::params(),
            &[sig(7), sig(8)],
        )))
        .unwrap();
        let segment = PagedSegment {
            windows: vec![
                PagedWindow {
                    sid: StreamId(11),
                    fingerprint: 0xF00D,
                    turn: TurnSigs::from(&decoded),
                    start: 1,
                    end: 3,
                    case: 0,
                },
                PagedWindow {
                    sid: StreamId(12),
                    fingerprint: stored.fingerprint(),
                    turn: TurnSigs::from(&stored),
                    start: 0,
                    end: 2,
                    case: 4,
                },
            ],
            n_cases: 5,
            holder: Holder::Shared,
            groups: GroupSet::all(3),
            keep: Keep::All,
            law: VoteLaw {
                top_k: 8,
                power: 0.5,
            },
        };
        let held = HeldSegment::of(&segment);
        drop(decoded);
        let back = held.view();
        assert_eq!(back.n_cases, 5);
        assert_eq!(back.holder, Holder::Shared);
        assert_eq!(
            back.law,
            VoteLaw {
                top_k: 8,
                power: 0.5
            }
        );
        assert_eq!(back.groups, GroupSet::all(3));
        assert_eq!(back.keep, Keep::All);
        let fields: Vec<(u64, u64, usize, usize, usize)> = back
            .windows
            .iter()
            .map(|w| (w.sid.0, w.fingerprint, w.start, w.end, w.case))
            .collect();
        assert_eq!(
            fields,
            vec![(11, 0xF00D, 1, 3, 0), (12, stored.fingerprint(), 0, 2, 4)]
        );
        assert_eq!(
            back.windows[0].turn.with_decoded(<[SigRecord]>::to_vec),
            vec![sig(1), sig(2), sig(3)]
        );
        assert_eq!(
            back.windows[1].turn.with_decoded(<[SigRecord]>::to_vec),
            vec![sig(7), sig(8)]
        );
    }

    /// **A held scan keeps its probes and weights**, in order.
    #[test]
    fn a_held_scan_keeps_its_probes_and_weights() {
        let tail = vec![probe(1), probe(2)];
        let question = vec![probe(3)];
        let held = HeldScan::segment_weighted(&[], &[&tail, &question], &[&[1.0, 0.5], &[2.0]]);
        assert_eq!(held.probes(), vec![tail.as_slice(), question.as_slice()]);
        assert!(held.segments().is_empty());
        match &held.launch {
            Launch::SegmentWeighted(w) => assert_eq!(w, &vec![vec![1.0, 0.5], vec![2.0]]),
            other => panic!("a segment-weighted launch, got {other:?}"),
        }
        match &HeldScan::weighted(&[], &[&tail], &[0.25]).launch {
            Launch::Weighted(w) => assert_eq!(w, &vec![0.25]),
            other => panic!("a weighted launch, got {other:?}"),
        }
    }

    /// **A held launch's reply counts it as held**, with what holding it cost
    /// the sender, its wait for the scan thread and its layout there, on top
    /// of the arena's own split.
    #[test]
    fn a_held_launchs_reply_counts_its_hold_wait_and_layout() {
        let tail = vec![probe(1)];
        let mut held = HeldScan::weighted(&[], &[&tail], &[1.0]);
        held.hold_us = 40;
        let arena = ArenaScanSplit {
            scans: 1,
            kernel_us: 9,
            ..ArenaScanSplit::default()
        };
        assert_eq!(
            held.counted(arena, 700, 30),
            ArenaScanSplit {
                scans: 1,
                kernel_us: 9,
                held: 1,
                hold_us: 40,
                queue_us: 700,
                view_us: 30,
                ..ArenaScanSplit::default()
            }
        );
    }
}
