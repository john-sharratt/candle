//! The phase-lock score of typed questions against the knowledge base, on the
//! card (`docs/provenance_selection_v2.md` §5).
//!
//! Each question is captured as [`ProbeCtx::probe_q`] captures it, and the
//! signatures of its question window — the last tokens of its user half, as a
//! first reading reads it — are its rows; or it brings its signatures itself,
//! so a launch can be scored on exactly the records another scorer read. Each
//! row is reported with its token and how common its lock is. The pool is every file section with a signature window, scored
//! where the gallery holds it: the scheduler makes the pool resident under the
//! lock's keep (`three_phase::formulas::LOCK_KEEP`), as live selection reads it,
//! and launches the lock kernel over its pages; every host reading below reads
//! each section's kept tokens. A question's files take their best
//! section, and each answer file named is ranked among them. With
//! [`LockOptions::check`], every section of each question's answer files and
//! best files is scored again on the host ([`super::lock_check`]) from the
//! launch's own spreads, each score that differs is reported, each file's best
//! run is shown as the question text and the section text it spans, and each
//! launch's first row's spreads are measured on the host beside the kernel's.
//! Persists nothing.

use std::collections::{BTreeMap, HashSet};
use std::ops::Range;
use std::time::Instant;

use super::lock_check::{host_spread, kept_records, reference_score, Reference};
use super::lock_dump::{self, pool_text, DumpQuestion, LockCandidates};
use super::lock_ranking::{answer_rank, file_scores, kb_depth, kb_file_path, top_files};
use super::probe_assembly::probe_turn_tokens;
use super::*;
use crate::persistence::streams::StreamDecl;
use crate::provenance::gallery_arena::{
    HeldLockTurn, LockScores, LOCK_LAUNCH_ROWS, LOCK_QUESTION_ROWS,
};
use crate::provenance::sig_v2::lock_score::THETA;
use crate::provenance::sig_v2::lock_weights::LOCK_BETA;
use crate::provenance::sig_v2::{active_params, stored_probe, SigRecord, SIG_LAYERS};
use crate::provenance::three_phase::formulas::LOCK_KEEP;
use crate::provenance::three_phase::question_window::question_window;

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
    /// Lay open each question's candidates for offline scoring
    /// ([`super::lock_dump`]): its best this many files by the lock, with the
    /// answers and the files of its rarest exact matches. None at 0.
    pub dump: usize,
}

/// A section the launch scored otherwise than the host reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockMismatch {
    pub path: String,
    pub device: u32,
    pub host: u32,
}

/// Where a checked file's best run lies: its best section's score, the
/// question rows the run spans and their text, and the section text beside
/// them — the run's own tokens, and with the 12 either side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockRun {
    pub path: String,
    pub answer: bool,
    pub score: u32,
    pub rows: Range<usize>,
    pub question: String,
    pub text: String,
    pub context: String,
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
    /// Each row's token and the sample sections it reaches θ in
    /// (`sig_v2::lock_weights`).
    pub window: Vec<(String, u32)>,
    /// Each checked file's best run, best score first, with
    /// [`LockOptions::check`].
    pub runs: Vec<LockRun>,
    /// Its candidates laid open, with [`LockOptions::dump`].
    pub candidates: Option<LockCandidates>,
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
        // The questions' rows and their tokens: brought, or captured and read
        // as a first reading reads them, by the window of their user half.
        let mut captured: Vec<(Vec<ProbeRows>, Vec<u32>, f64)> =
            Vec::with_capacity(questions.len());
        for q in questions {
            let t = Instant::now();
            let (recs, tokens): (Vec<SigRecord>, Vec<u32>) = match &q.records {
                Some(recs) => (recs.clone(), recs.iter().map(SigRecord::token).collect()),
                None => {
                    let window =
                        question_window(probe_user_half(&self.tokenizer, &self.dialect, &q.text)?);
                    let turn = probe_turn_tokens(&self.tokenizer, &self.dialect, &q.text)?;
                    let (capture, n) = self.probe_q(&q.text, opts.decode)?;
                    if window.is_empty()
                        || n < window.end
                        || capture.sigs.len() < window.end
                        || turn.len() < window.end
                    {
                        return Err(fail(format!(
                            "lock score: {} captured {} signatures for its {n} turn tokens, its \
                             question at {window:?}",
                            q.id,
                            capture.sigs.len()
                        )));
                    }
                    (capture.sigs[window.clone()].to_vec(), turn[window].to_vec())
                }
            };
            let rows = stored_probe(&recs);
            if rows.is_empty() || rows.len() > LOCK_QUESTION_ROWS {
                return Err(fail(format!(
                    "lock score: {} is {} tokens, not 1 to the kernel's {LOCK_QUESTION_ROWS} \
                     rows a question",
                    q.id,
                    rows.len()
                )));
            }
            captured.push((rows, tokens, t.elapsed().as_secs_f64() * 1e3));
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
        // The pool's kept records on the host, read once, at the first launch,
        // for every launch's checks.
        let mut decoded: Vec<Vec<SigRecord>> = Vec::new();

        // The pool's tokens, read once, for the dump's rare matches.
        let text = (opts.dump > 0).then(|| {
            let tokens: Vec<Vec<u32>> = captured.iter().map(|(_, t, _)| t.clone()).collect();
            pool_text(&pool, &tokens)
        });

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
                .flat_map(|(r, _, _)| r.iter().cloned())
                .collect();
            let q_rows: Vec<usize> = captured[at..end].iter().map(|(r, _, _)| r.len()).collect();
            let (tx, rx) = flume::bounded(1);
            self.scheduler_tx
                .send(SchedulerRequest::ArenaLockScore {
                    pool: pool.clone(),
                    rows: batch_rows,
                    q_rows,
                    theta: THETA,
                    beta: LOCK_BETA,
                    keep: LOCK_KEEP,
                    response_tx: tx,
                })
                .map_err(|_| ConversationError::SchedulerGone)?;
            let mut scores = replied(&rx)
                .map_err(|_| ConversationError::SchedulerGone)?
                .map_err(fail)?;
            if opts.check && decoded.is_empty() {
                decoded = pool
                    .iter()
                    .zip(&scores.kept)
                    .map(|(t, mask)| kept_records(&t.window.decode(), mask))
                    .collect();
            }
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
                let (rows_q, tokens_q, capture_ms) = &captured[qi];
                let own = &scores.scores[k * pool.len()..(k + 1) * pool.len()];
                let files = file_scores(&path_refs, own);
                let top = top_files(&files, opts.top);
                let counts = &scores.counts[row_at..row_at + rows_q.len()];
                let window: Vec<(String, u32)> = tokens_q
                    .iter()
                    .zip(counts)
                    .map(|(&t, &c)| (self.text_of(&[t]), c))
                    .collect();
                let check = if opts.check {
                    let sd = &scores.sd[row_at * SIG_LAYERS..(row_at + rows_q.len()) * SIG_LAYERS];
                    let weights = &scores.weights[row_at..row_at + rows_q.len()];
                    let answers: HashSet<&str> = q.answers.iter().map(String::as_str).collect();
                    let named: HashSet<&str> = answers
                        .iter()
                        .copied()
                        .chain(top.iter().map(|(p, _)| *p))
                        .collect();
                    self.check_sections(
                        &decoded,
                        &path_refs,
                        own,
                        Asking {
                            rows: rows_q,
                            tokens: tokens_q,
                            sd,
                            weights,
                        },
                        &named,
                        &answers,
                    )
                } else {
                    Checked::default()
                };
                let candidates = text.as_ref().map(|text| {
                    let params = active_params().expect(
                        "a lock dump needs this process's signature parameters, published first",
                    );
                    lock_dump::candidates(
                        params,
                        &pool,
                        &scores.kept,
                        &path_refs,
                        own,
                        &DumpQuestion {
                            rows: rows_q,
                            tokens: tokens_q,
                            texts: window.iter().map(|(t, _)| t.clone()).collect(),
                            sd: &scores.sd
                                [row_at * SIG_LAYERS..(row_at + rows_q.len()) * SIG_LAYERS],
                            counts,
                        },
                        &q.answers,
                        &text.exact[qi],
                        &text.df,
                        opts.dump,
                    )
                });
                row_at += rows_q.len();
                out.push(LockQuestionScore {
                    id: q.id.clone(),
                    rows: rows_q.len(),
                    capture_ms: *capture_ms,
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
                    window,
                    runs: check.runs,
                    candidates,
                });
            }
            scores.scores = Vec::new();
            scores.kept = Vec::new();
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
    runs: Vec<LockRun>,
}

/// One question as its launch scored it: its rows and their tokens, the
/// launch's spreads for them and their weights.
struct Asking<'a> {
    rows: &'a [ProbeRows],
    tokens: &'a [u32],
    sd: &'a [f32],
    weights: &'a [f32],
}

/// Tokens of section text shown either side of a run.
const RUN_CONTEXT: usize = 12;

impl ProbeCtx {
    /// `tokens` as text.
    fn text_of(&self, tokens: &[u32]) -> String {
        self.tokenizer.decode(tokens, false).unwrap_or_default()
    }

    /// Every section of the files `named`, its kept records `pool[t]`, scored
    /// again on the host for the question `q`, against the launch's `own`
    /// scores: how many were checked, their levels at the clamp, the best
    /// float score among the `answers`' sections, each score that differs, and
    /// each file's best run, best first.
    fn check_sections(
        &self,
        pool: &[Vec<SigRecord>],
        paths: &[&str],
        own: &[u32],
        q: Asking<'_>,
        named: &HashSet<&str>,
        answers: &HashSet<&str>,
    ) -> Checked {
        let params = active_params()
            .expect("a lock check needs this process's signature parameters, published first");
        let mut out = Checked::default();
        let mut best: BTreeMap<&str, (Reference, Vec<u32>)> = BTreeMap::new();
        for (t, recs) in pool.iter().enumerate() {
            if !named.contains(paths[t]) {
                continue;
            }
            out.checked += 1;
            let host = reference_score(params, q.rows, recs, q.sd, q.weights);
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
            if best.get(paths[t]).is_none_or(|(b, _)| host.score > b.score) {
                best.insert(
                    paths[t],
                    (host, recs.iter().map(SigRecord::token).collect()),
                );
            }
        }
        out.runs = best
            .into_iter()
            .map(|(path, (host, text))| {
                let run = &host.run;
                let around = run.tokens.start.saturating_sub(RUN_CONTEXT)
                    ..(run.tokens.end + RUN_CONTEXT).min(text.len());
                LockRun {
                    path: path.to_string(),
                    answer: answers.contains(path),
                    score: host.score,
                    rows: run.rows.clone(),
                    question: self.text_of(&q.tokens[run.rows.clone()]),
                    text: self.text_of(&text[run.tokens.clone()]),
                    context: self.text_of(&text[around]),
                }
            })
            .collect();
        out.runs
            .sort_by(|a, b| b.score.cmp(&a.score).then(a.path.cmp(&b.path)));
        out
    }
}
