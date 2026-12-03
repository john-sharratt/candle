//! The phase-lock score of typed questions against the knowledge base, on the
//! card (`docs/provenance_selection_v2.md` §5).
//!
//! Each question is captured as [`ProbeCtx::probe_q`] captures it, and its
//! question tokens' own signatures are its rows. The pool is every file
//! section with a signature window, scored where the gallery holds it: the
//! scheduler makes the pool resident whole and launches the lock kernel over
//! its pages. A question's files take their best section, and each answer file
//! named is ranked among them. Persists nothing.

use std::time::Instant;

use super::lock_ranking::{answer_rank, file_scores, kb_depth, kb_file_path, top_files};
use super::*;
use crate::persistence::streams::StreamDecl;
use crate::provenance::gallery_arena::{
    HeldLockTurn, LockScores, LOCK_LAUNCH_ROWS, LOCK_QUESTION_ROWS,
};
use crate::provenance::sig_v2::stored_probe;

/// One question to score, and the files that answer it, as the knowledge base
/// names them (`candle/docs/a.md`).
#[derive(Debug, Clone)]
pub struct LockQuestion {
    pub id: String,
    pub text: String,
    pub answers: Vec<String>,
}

/// One question's place in the pool.
#[derive(Debug, Clone)]
pub struct LockQuestionScore {
    pub id: String,
    /// Its rows: the question turn's tokens.
    pub rows: usize,
    pub capture_ms: f64,
    /// The best rank, from 1, of an answer file among the pool's files;
    /// `None` when none of them is in the pool with a run at θ.
    pub answer_rank: Option<usize>,
    /// Each answer file's score, 0 for one the pool lacks.
    pub answer_scores: Vec<(String, u32)>,
    /// The best files, best first.
    pub top: Vec<(String, u32)>,
    /// Files with any run at θ.
    pub locked_files: usize,
}

/// What a lock-score pass found and cost.
#[derive(Debug, Clone)]
pub struct LockReport {
    pub questions: Vec<LockQuestionScore>,
    pub pool_sections: usize,
    pub pool_files: usize,
    pub pool_ms: f64,
    /// Each launch's own figures, its score arrays left out.
    pub launches: Vec<LockScores>,
}

impl ProbeCtx {
    /// Score `questions` by the phase lock against every file section of the
    /// knowledge base — those of files no deeper than `max_depth` below their
    /// repository, when it is given — `top` best files reported a question.
    /// Questions go in launches of at most [`LOCK_LAUNCH_ROWS`] rows; one
    /// longer than [`LOCK_QUESTION_ROWS`] is refused before anything is
    /// scored.
    pub fn lock_score(
        &self,
        questions: &[LockQuestion],
        decode: usize,
        top: usize,
        max_depth: Option<usize>,
    ) -> crate::Result<LockReport> {
        let fail = |m: String| ConversationError::Model(candle::Error::Msg(m));
        // The questions, captured.
        let mut captured: Vec<(Vec<ProbeRows>, f64)> = Vec::with_capacity(questions.len());
        for q in questions {
            let t = Instant::now();
            let (capture, n) = self.probe_q(&q.text, decode)?;
            if n == 0 || capture.sigs.len() < n {
                return Err(fail(format!(
                    "lock score: {} captured {} signatures for its {n} question tokens",
                    q.id,
                    capture.sigs.len()
                )));
            }
            if n > LOCK_QUESTION_ROWS {
                return Err(fail(format!(
                    "lock score: {} is {n} tokens, more than the kernel's \
                     {LOCK_QUESTION_ROWS} rows a question",
                    q.id
                )));
            }
            captured.push((
                stored_probe(&capture.sigs[..n]),
                t.elapsed().as_secs_f64() * 1e3,
            ));
        }

        // The pool: every file section with a window, and its file.
        let t_pool = Instant::now();
        let (pool, paths): (Vec<HeldLockTurn>, Vec<String>) = {
            let view = self.substrate.read();
            view.all_streams()
                .filter_map(|(sid, e)| {
                    let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
                        return None;
                    };
                    let path = kb_file_path(&d.debug_name)?.to_string();
                    if max_depth.is_some_and(|m| kb_depth(&path) > m) {
                        return None;
                    }
                    let window = view.wide_sig_window(sid)?;
                    Some((HeldLockTurn { sid, window }, path))
                })
                .unzip()
        };
        let pool_ms = t_pool.elapsed().as_secs_f64() * 1e3;
        let path_refs: Vec<&str> = paths.iter().map(String::as_str).collect();

        // The launches, each as many questions as fit.
        let mut launches: Vec<LockScores> = Vec::new();
        let mut out: Vec<LockQuestionScore> = Vec::with_capacity(questions.len());
        let mut at = 0usize;
        while at < questions.len() {
            let mut end = at;
            let mut rows = 0usize;
            while end < questions.len() && rows + captured[end].0.len() <= LOCK_LAUNCH_ROWS {
                rows += captured[end].0.len();
                end += 1;
            }
            let batch_rows: Vec<ProbeRows> = captured[at..end]
                .iter()
                .flat_map(|(r, _)| r.iter().cloned())
                .collect();
            let q_rows: Vec<usize> = captured[at..end].iter().map(|(r, _)| r.len()).collect();
            let (tx, rx) = flume::bounded(1);
            self.scheduler_tx
                .send(SchedulerRequest::ArenaLockScore {
                    pool: pool.clone(),
                    rows: batch_rows,
                    q_rows,
                    response_tx: tx,
                })
                .map_err(|_| ConversationError::SchedulerGone)?;
            let mut scores = replied(&rx)
                .map_err(|_| ConversationError::SchedulerGone)?
                .map_err(fail)?;
            for (k, qi) in (at..end).enumerate() {
                let q = &questions[qi];
                let own = &scores.scores[k * pool.len()..(k + 1) * pool.len()];
                let files = file_scores(&path_refs, own);
                out.push(LockQuestionScore {
                    id: q.id.clone(),
                    rows: captured[qi].0.len(),
                    capture_ms: captured[qi].1,
                    answer_rank: answer_rank(&files, &q.answers),
                    answer_scores: q
                        .answers
                        .iter()
                        .map(|a| (a.clone(), files.get(a.as_str()).copied().unwrap_or(0)))
                        .collect(),
                    top: top_files(&files, top)
                        .into_iter()
                        .map(|(p, s)| (p.to_string(), s))
                        .collect(),
                    locked_files: files.values().filter(|&&s| s > 0).count(),
                });
            }
            scores.scores = Vec::new();
            launches.push(scores);
            at = end;
        }
        let pool_files = {
            let mut p = path_refs.clone();
            p.sort_unstable();
            p.dedup();
            p.len()
        };
        Ok(LockReport {
            questions: out,
            pool_sections: pool.len(),
            pool_files,
            pool_ms,
            launches,
        })
    }
}
