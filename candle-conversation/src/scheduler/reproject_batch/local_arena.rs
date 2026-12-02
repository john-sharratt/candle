//! The gallery arena as a reprojection batch's threads reach it.
//!
//! A batch runs its belief scans side by side, each on its own thread, while
//! the arena stays on the scheduler thread — its one scan thread. A
//! [`LocalArena`] hands each launch to that thread over the batch's own
//! channel, where it is served beside the other scans' launches and merged
//! with any that read the same segments (`serve`), and waits for its answer.

use flume::Sender;

use super::super::remote_arena::{scan_keyed_through, scores_of, stats_of, votes_of};
use crate::provenance::gallery_arena::{
    scan_split, BeliefArena, HeldScan, PagedSegment, ScanAnswer, ScanPlan, ScanReply, TokenStats,
    TokenVotes,
};
use crate::provenance::ProbeRows;

/// One launch asked of the scheduler thread, and where its answer goes.
pub(super) type Asked = (HeldScan, Sender<ScanReply>);

/// See the module documentation.
pub(super) struct LocalArena {
    tx: Sender<Asked>,
    n_groups: usize,
}

impl LocalArena {
    pub(super) fn new(tx: Sender<Asked>, n_groups: usize) -> Self {
        Self { tx, n_groups }
    }

    /// Run `scan` on the scheduler thread and wait for it, folding the arena's
    /// time into this thread's split.
    fn ask(&self, scan: HeldScan) -> candle::Result<ScanAnswer> {
        let (response_tx, response_rx) = flume::bounded(1);
        self.tx
            .send((scan, response_tx))
            .map_err(|_| candle::Error::Msg("arena scan: the batch is gone".into()))?;
        let ScanReply { answer, split } = response_rx
            .recv()
            .map_err(|_| candle::Error::Msg("arena scan: the batch is gone".into()))?;
        scan_split::merge(split);
        Ok(answer)
    }
}

impl BeliefArena for LocalArena {
    fn n_groups(&self) -> usize {
        self.n_groups
    }

    fn scan_weighted(
        &self,
        segments: &[PagedSegment],
        probes: &[&[ProbeRows]],
        group_weights: &[f32],
    ) -> candle::Result<Vec<Vec<f32>>> {
        scores_of(self.ask(HeldScan::weighted(segments, probes, group_weights))?)
    }

    fn scan_segment_weighted(
        &self,
        segments: &[PagedSegment],
        probes: &[&[ProbeRows]],
        segment_weights: &[&[f32]],
    ) -> candle::Result<Vec<Vec<f32>>> {
        scores_of(self.ask(HeldScan::segment_weighted(
            segments,
            probes,
            segment_weights,
        ))?)
    }

    fn scan_keyed<'s>(
        &self,
        plan: &ScanPlan,
        build: &dyn Fn() -> Vec<PagedSegment<'s>>,
        probes: &[&[ProbeRows]],
        segment_weights: &[&[f32]],
    ) -> candle::Result<Vec<Vec<f32>>> {
        scan_keyed_through(|s| self.ask(s), plan, build, probes, segment_weights)
    }

    fn scan_votes(
        &self,
        segments: &[PagedSegment],
        probes: &[&[ProbeRows]],
    ) -> candle::Result<TokenVotes> {
        votes_of(self.ask(HeldScan::votes(segments, probes))?)
    }

    fn scan_stats(
        &self,
        segments: &[PagedSegment],
        probes: &[&[ProbeRows]],
    ) -> candle::Result<TokenStats> {
        stats_of(self.ask(HeldScan::stats(segments, probes))?)
    }
}
