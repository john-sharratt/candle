//! The selection probe (`docs/provenance_selection_v2.md` §9.10): typed
//! questions run through the three phases on the real path, answered with what
//! production places and with every phase's raw data.
//!
//! Each question is captured as [`ProbeCtx::probe_q`] captures it — its
//! signatures, raw Q and raw K — and read over the window a first reading
//! reads, and the pool is every file section with a
//! signature window, those of files no deeper than the option's limit. The
//! phases are the live first reading's ([`three_phase::run`]), their launches
//! sent to the scheduler thread, where the gallery arena is; the data is the
//! [`Dump`] an offline evaluation reads. Persists nothing.
//!
//! [`three_phase::run`]: crate::provenance::three_phase::run

use std::sync::Arc;
use std::time::Instant;

use super::*;
use crate::provenance::gallery_arena::{ForwardScan, HeldLockTurn, LockScores, ReverseScan};
use crate::provenance::sig_v2::{active_params, stored_probe};
use crate::provenance::three_phase::dials::Dials;
use crate::provenance::three_phase::dump::Dump;
use crate::provenance::three_phase::place::Placement;
use crate::provenance::three_phase::question_window::question_window;
pub use crate::provenance::three_phase::run::SelectionTimings;
use crate::provenance::three_phase::run::{
    Asked, CalibrationEntries, Captured, KbPool, PhaseLaunches,
};

/// One question, and the files that answer it, as the knowledge base names
/// them (`candle/docs/a.md`).
#[derive(Debug, Clone)]
pub struct SelectionQuestion {
    pub id: String,
    pub text: String,
    pub answers: Vec<String>,
}

/// How a selection probe runs.
#[derive(Debug, Clone)]
pub struct SelectionOptions {
    /// Tokens of the answer decoded after each captured question.
    pub decode: usize,
    /// Pool only the files no deeper than this below their repository.
    pub max_depth: Option<usize>,
    /// The settings placement is computed under; its shortlist is also how
    /// many files' sections phases 2 and 3 read, so an offline reading of the
    /// dump can take any shortlist up to it.
    pub dials: Dials,
    /// Phase 1's run threshold, in levels (`sig_v2::lock_score::THETA` in
    /// production).
    pub theta: i32,
    /// How strongly phase 1 weighs a common row down
    /// (`sig_v2::lock_weights::LOCK_BETA` in production).
    pub beta: f64,
    /// The calibration questions phase 1 locks beside each section's content
    /// (`docs/calibration_ranking.md` §5): none when absent, as production
    /// runs; every one at 0; a ranked section's best `k` at `k`, an unranked
    /// section's every one. A section's lock is then the best of its
    /// content's and its kept questions'.
    pub questions_per_section: Option<usize>,
}

/// A selection probe's answer: the data, what production placed for each
/// question, and the cost.
#[derive(Debug, Clone)]
pub struct SelectionReport {
    pub dump: Dump,
    pub placements: Vec<Placement>,
    pub timings: SelectionTimings,
}

/// The three phases' launches sent to the scheduler thread, each answered
/// there by the gallery arena.
struct ToScheduler<'a>(&'a Sender<SchedulerRequest>);

impl ToScheduler<'_> {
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

impl PhaseLaunches for ToScheduler<'_> {
    fn lock(
        &self,
        pool: Vec<HeldLockTurn>,
        rows: Vec<ProbeRows>,
        q_rows: Vec<usize>,
        theta: i32,
        beta: f64,
    ) -> Result<LockScores, String> {
        self.ask(|response_tx| SchedulerRequest::ArenaLockScore {
            pool,
            rows,
            q_rows,
            theta,
            beta,
            response_tx,
        })
    }

    fn reverse(
        &self,
        pool: Vec<HeldLockTurn>,
        keys: Vec<ProbeRows>,
        temps: Vec<f32>,
    ) -> Result<ReverseScan, String> {
        self.ask(|response_tx| SchedulerRequest::ArenaReverse {
            pool,
            keys,
            temps,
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

impl ProbeCtx {
    /// Run `questions` through the three phases against every file section
    /// of the knowledge base — those of files no deeper than
    /// `opts.max_depth` — and answer with the data and production's
    /// placement. Each question is read as a first reading reads it, by the
    /// last tokens of its turn's user half ([`question_window`]).
    pub fn selection_probe(
        &self,
        questions: &[SelectionQuestion],
        opts: SelectionOptions,
    ) -> crate::Result<SelectionReport> {
        let fail = |m: String| ConversationError::Model(candle::Error::Msg(m));
        let params = active_params()
            .ok_or_else(|| fail("selection probe: no signature parameters published".into()))?;
        let mut timings = SelectionTimings::default();

        // The questions, captured.
        let t = Instant::now();
        let mut caps: Vec<Captured> = Vec::with_capacity(questions.len());
        for q in questions {
            let window = question_window(probe_user_half(&self.tokenizer, &self.dialect, &q.text)?);
            let (capture, turn) = self.probe_q(&q.text, opts.decode)?;
            if window.is_empty() || turn < window.end || capture.sigs.len() < window.end {
                return Err(fail(format!(
                    "selection probe: {} is {turn} tokens with {} signatures, its question \
                     at {window:?}",
                    q.id,
                    capture.sigs.len(),
                )));
            }
            let (qb, kb) = capture
                .qk
                .ok_or_else(|| fail(format!("selection probe: {} captured no Q or K", q.id)))?;
            let rows = stored_probe(&capture.sigs[..window.end]);
            let ids = probe_turn_tokens(&self.tokenizer, &self.dialect, &q.text)?;
            caps.push(
                Captured::of(&rows, &qb, &kb, params, window.clone(), &ids[window])
                    .map_err(ConversationError::Model)?,
            );
        }
        timings.capture_ms = t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        let pool: KbPool = self.substrate.kb_pool(opts.max_depth);
        // Phase 1's calibration entries: each kept question of each section,
        // and the pool section it is.
        let cal = match opts.questions_per_section {
            None => CalibrationEntries::default(),
            Some(k) => self.calibration_entries(&pool.turns, k),
        };
        timings.pool_ms = t.elapsed().as_secs_f64() * 1e3;

        let asked: Vec<Asked> = questions
            .iter()
            .map(|q| Asked {
                id: q.id.clone(),
                answers: q.answers.clone(),
            })
            .collect();
        let (dump, placements) = self.substrate.three_phases(
            &caps,
            &asked,
            &pool,
            &cal,
            &opts.dials,
            opts.theta,
            opts.beta,
            params,
            &ToScheduler(&self.scheduler_tx),
            &mut timings,
        )?;
        Ok(SelectionReport {
            dump,
            placements,
            timings,
        })
    }
}
