//! The phase-lock score of typed questions against the knowledge base, on the
//! card (`docs/provenance_selection_v2.md` §5).
//!
//! Each question is captured as [`ProbeCtx::probe_q`] captures it, and its
//! question tokens' own signatures are its rows — or it brings those
//! signatures itself, so a launch can be scored on exactly the records another
//! scorer read. The pool is every file section with a signature window, scored
//! where the gallery holds it: the scheduler makes the pool resident whole and
//! launches the lock kernel over its pages. A question's files take their best
//! section, and each answer file named is ranked among them. With
//! [`LockOptions::check`], every section of each question's answer files and
//! best files is scored again on the host ([`super::lock_check`]) from the
//! launch's own spreads, each score that differs is reported, and each
//! launch's first row's spreads are measured on the host beside the kernel's.
//! Persists nothing.

use std::collections::HashSet;
use std::time::Instant;

use super::lock_check::{host_spread, reference_score};
use super::lock_ranking::{answer_rank, file_scores, kb_depth, kb_file_path, top_files};
use super::*;
use crate::persistence::streams::StreamDecl;
use crate::provenance::gallery_arena::{
    HeldLockTurn, LockScores, LOCK_LAUNCH_ROWS, LOCK_QUESTION_ROWS,
};
use crate::provenance::sig_v2::lock_score::THETA;
use crate::provenance::sig_v2::lock_weights::LOCK_BETA;
use crate::provenance::sig_v2::{active_params, stored_probe, SigRecord, SIG_LAYERS};

/// One question to score, and the files that answer it, as the knowledge base
/// names them (`candle/docs/a.md`).
#[derive(Debug, Clone)]
pub struct LockQuestion {
    pub id: String,
    pub text: String,
    pub answers: Vec<String>,
    /// The question tokens' own signatures, when it brings them: scored as
    /// they are, and `text` is not captured.
    pub records: Option<Vec<SigRecord>>,
}

/// How a pass scores.
#[derive(Debug, Clone, Copy)]
pub struct LockOptions {
    /// Tokens of the answer decoded after each captured question.
    pub decode: usize,
    /// Best files reported a question.
    pub top: usize,
    /// Pool only the files no deeper than this below their repository.
    pub max_depth: Option<usize>,
    /// Score each question's answer files' and best files' sections again on
    /// the host and report every difference.
    pub check: bool,
}

/// A section the launch scored otherwise than the host reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockMismatch {
    pub path: String,
    pub device: u32,
    pub host: u32,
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
    /// Sections scored again on the host, with [`LockOptions::check`].
    pub checked: usize,
    /// Their levels at the clamp, every layer.
    pub clamped: usize,
    /// The best float score among the answer files' sections, in spreads
    /// (`lock_check::Reference::float_score`).
    pub answer_float: f32,
    /// Those the launch scored otherwise.
    pub mismatches: Vec<LockMismatch>,
}

/// One launch's first row's spread at each signed layer, as the kernel
/// measured it and as the host does, with [`LockOptions::check`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpreadCheck {
    pub device: [f32; 3],
    pub host: [f32; 3],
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
    /// Each launch's spread check, with [`LockOptions::check`].
    pub spreads: Vec<SpreadCheck>,
}

impl ProbeCtx {
    /// Score `questions` by the phase lock against every file section of the
    /// knowledge base — those of files no deeper than `opts.max_depth` below
    /// their repository, when it is given — `opts.top` best files reported a
    /// question. Questions go in launches of at most [`LOCK_LAUNCH_ROWS`]
    /// rows; one longer than [`LOCK_QUESTION_ROWS`] is refused before
    /// anything is scored.
    pub fn lock_score(
        &self,
        questions: &[LockQuestion],
        opts: LockOptions,
    ) -> crate::Result<LockReport> {
        let fail = |m: String| ConversationError::Model(candle::Error::Msg(m));
        // The questions' rows: brought, or captured.
        let mut captured: Vec<(Vec<ProbeRows>, f64)> = Vec::with_capacity(questions.len());
        for q in questions {
            let t = Instant::now();
            let rows = match &q.records {
                Some(recs) => stored_probe(recs),
                None => {
                    let (capture, n) = self.probe_q(&q.text, opts.decode)?;
                    if n == 0 || capture.sigs.len() < n {
                        return Err(fail(format!(
                            "lock score: {} captured {} signatures for its {n} question tokens",
                            q.id,
                            capture.sigs.len()
                        )));
                    }
                    stored_probe(&capture.sigs[..n])
                }
            };
            if rows.is_empty() || rows.len() > LOCK_QUESTION_ROWS {
                return Err(fail(format!(
                    "lock score: {} is {} tokens, not 1 to the kernel's {LOCK_QUESTION_ROWS} \
                     rows a question",
                    q.id,
                    rows.len()
                )));
            }
            captured.push((rows, t.elapsed().as_secs_f64() * 1e3));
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
                    if opts.max_depth.is_some_and(|m| kb_depth(&path) > m) {
                        return None;
                    }
                    let window = view.wide_sig_window(sid)?;
                    Some((HeldLockTurn { sid, window }, path))
                })
                .unzip()
        };
        let pool_ms = t_pool.elapsed().as_secs_f64() * 1e3;
        let path_refs: Vec<&str> = paths.iter().map(String::as_str).collect();
        // The pool's records on the host, read once for every launch's spread
        // check.
        let decoded: Vec<Vec<SigRecord>> = if opts.check {
            pool.iter().map(|t| t.window.decode()).collect()
        } else {
            Vec::new()
        };

        // The launches, each as many questions as fit.
        let mut launches: Vec<LockScores> = Vec::new();
        let mut spreads: Vec<SpreadCheck> = Vec::new();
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
                    theta: THETA,
                    beta: LOCK_BETA,
                    response_tx: tx,
                })
                .map_err(|_| ConversationError::SchedulerGone)?;
            let mut scores = replied(&rx)
                .map_err(|_| ConversationError::SchedulerGone)?
                .map_err(fail)?;
            if opts.check {
                let params = active_params().expect(
                    "a lock check needs this process's signature parameters, published first",
                );
                spreads.push(SpreadCheck {
                    device: [scores.sd[0], scores.sd[1], scores.sd[2]],
                    host: host_spread(params, &captured[at].0[0], &decoded),
                });
            }
            let mut row_at = 0usize;
            for (k, qi) in (at..end).enumerate() {
                let q = &questions[qi];
                let rows_q = &captured[qi].0;
                let own = &scores.scores[k * pool.len()..(k + 1) * pool.len()];
                let files = file_scores(&path_refs, own);
                let top = top_files(&files, opts.top);
                let check = if opts.check {
                    let sd = &scores.sd[row_at * SIG_LAYERS..(row_at + rows_q.len()) * SIG_LAYERS];
                    let weights = &scores.weights[row_at..row_at + rows_q.len()];
                    let answers: HashSet<&str> = q.answers.iter().map(String::as_str).collect();
                    let named: HashSet<&str> = answers
                        .iter()
                        .copied()
                        .chain(top.iter().map(|(p, _)| *p))
                        .collect();
                    check_sections(
                        &pool, &path_refs, own, rows_q, sd, weights, &named, &answers,
                    )
                } else {
                    Checked::default()
                };
                row_at += rows_q.len();
                out.push(LockQuestionScore {
                    id: q.id.clone(),
                    rows: rows_q.len(),
                    capture_ms: captured[qi].1,
                    answer_rank: answer_rank(&files, &q.answers),
                    answer_scores: q
                        .answers
                        .iter()
                        .map(|a| (a.clone(), files.get(a.as_str()).copied().unwrap_or(0)))
                        .collect(),
                    top: top.into_iter().map(|(p, s)| (p.to_string(), s)).collect(),
                    locked_files: files.values().filter(|&&s| s > 0).count(),
                    checked: check.checked,
                    clamped: check.clamped,
                    answer_float: check.answer_float,
                    mismatches: check.mismatches,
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
            spreads,
        })
    }
}

/// What one question's check found.
#[derive(Debug, Default)]
struct Checked {
    checked: usize,
    clamped: usize,
    answer_float: f32,
    mismatches: Vec<LockMismatch>,
}

/// Every section of the files `named`, scored again on the host from the
/// question's `rows`, the launch's spreads `sd` and its row weights
/// `weights`, against the launch's `own` scores: how many were checked, their
/// levels at the clamp, the best float score among the `answers`' sections,
/// and each score that differs.
#[allow(clippy::too_many_arguments)]
fn check_sections(
    pool: &[HeldLockTurn],
    paths: &[&str],
    own: &[u32],
    rows: &[ProbeRows],
    sd: &[f32],
    weights: &[f32],
    named: &HashSet<&str>,
    answers: &HashSet<&str>,
) -> Checked {
    let params = active_params()
        .expect("a lock check needs this process's signature parameters, published first");
    let mut out = Checked::default();
    for (t, turn) in pool.iter().enumerate() {
        if !named.contains(paths[t]) {
            continue;
        }
        out.checked += 1;
        let host = reference_score(params, rows, &turn.window.decode(), sd, weights);
        out.clamped += host.clamped;
        if answers.contains(paths[t]) {
            out.answer_float = out.answer_float.max(host.float_score);
        }
        if host.score != own[t] {
            out.mismatches.push(LockMismatch {
                path: paths[t].to_string(),
                device: own[t],
                host: host.score,
            });
        }
    }
    out
}
