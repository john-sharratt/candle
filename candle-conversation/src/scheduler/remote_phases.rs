//! The three phases' launches, reached from another thread
//! (`docs/provenance_selection_v2.md` §9.10).
//!
//! A [`RemotePhases`] is a [`PhaseLaunches`] whose lock, reverse and forward
//! launches run on the scheduler's wave thread — the gallery arena's one
//! thread — while the pool, the exact matches and the placement run on the
//! caller's. The selection probe runs its questions through it, and so does a
//! reasoning window's widening (`reasoning_widen`), so neither holds the wave
//! loop for more than its launches.

use std::sync::Arc;

use flume::Sender;

use super::SchedulerRequest;
use crate::provenance::gallery_arena::{
    ForwardScan, HeldLockTurn, Keep, LockScores, LockTurn, ReverseScan, ReverseStage,
};
use crate::provenance::three_phase::run::PhaseLaunches;
use crate::provenance::ProbeRows;
use crate::reply_wait::replied;

/// See the module documentation.
pub(crate) struct RemotePhases<'a>(pub(crate) &'a Sender<SchedulerRequest>);

impl RemotePhases<'_> {
    fn ask<T>(
        &self,
        request: impl FnOnce(Sender<Result<T, String>>) -> SchedulerRequest,
    ) -> Result<T, String> {
        let (tx, rx) = flume::bounded(1);
        self.0
            .send(request(tx))
            .map_err(|_| "the scheduler is gone".to_string())?;
        replied(&rx).map_err(|_| "the scheduler is gone".to_string())?
    }
}

impl PhaseLaunches for RemotePhases<'_> {
    fn lock(
        &self,
        pool: Vec<HeldLockTurn>,
        rows: Vec<ProbeRows>,
        q_rows: Vec<usize>,
        theta: i32,
        beta: f64,
        keep: Keep,
    ) -> Result<LockScores, String> {
        self.ask(|response_tx| SchedulerRequest::ArenaLockScore {
            pool,
            rows,
            q_rows,
            theta,
            beta,
            keep,
            response_tx,
        })
    }

    fn reverse(
        &self,
        pool: Vec<HeldLockTurn>,
        keys: Vec<ProbeRows>,
        temps: Vec<f32>,
    ) -> Result<ReverseScan, String> {
        // The pages are laid here, off the wave thread: it uploads them.
        let stage = {
            let turns: Vec<LockTurn<'_>> = pool.iter().map(HeldLockTurn::view).collect();
            ReverseStage::lay(&turns)
        };
        self.ask(|response_tx| SchedulerRequest::ArenaReverse {
            pool,
            keys,
            temps,
            stage,
            response_tx,
        })
    }

    fn forward(
        &self,
        pool: Vec<HeldLockTurn>,
        strips: Vec<Arc<Vec<u8>>>,
        queries: Vec<f32>,
        q_rows: Vec<usize>,
        pairs: Vec<(usize, usize)>,
    ) -> Result<ForwardScan, String> {
        self.ask(|response_tx| SchedulerRequest::ArenaForward {
            pool,
            strips,
            queries,
            q_rows,
            pairs,
            response_tx,
        })
    }
}
