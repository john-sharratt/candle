//! `POST /v1/substrate/zend/lock-score` — questions scored by the phase lock
//! against every file section of the knowledge base, on this member's card
//! (`docs/provenance_selection_v2.md` §5): each question captured as
//! `/probe-q` captures it, the pool made resident in the gallery whole, one
//! kernel launch for as many questions as fit. Answers each question's
//! answer-file rank and best files, and what each launch cost. Writes nothing.

use std::sync::Arc;

use axum::{extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};

use super::substrate::off_runtime;
use crate::session::ZendSession;

/// A question and the files that answer it, as the knowledge base names them
/// (`candle/docs/a.md`).
#[derive(Deserialize)]
pub struct LockQuestionReq {
    pub id: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub answers: Vec<String>,
    /// The question's own signatures, base64 of a PSV2 history — a capture's
    /// `sigs` — scored as they are instead of capturing `text`.
    #[serde(default)]
    pub sigs: Option<String>,
    /// How many of `sigs`' records are the question's: its first `tokens`.
    /// Every record when absent.
    #[serde(default)]
    pub tokens: Option<usize>,
}

#[derive(Deserialize)]
pub struct LockScoreReq {
    pub questions: Vec<LockQuestionReq>,
    /// Tokens of the answer decoded after each question; its signatures are
    /// not scored, only the question's.
    #[serde(default = "one")]
    pub decode: usize,
    /// Best files reported a question.
    #[serde(default = "ten")]
    pub top: usize,
    /// Pool only the files no deeper than this below their repository, as
    /// the ingest's `max_depth` counts it; the whole knowledge base when
    /// absent.
    #[serde(default)]
    pub max_depth: Option<usize>,
    /// Score each question's answer files' and best files' sections again on
    /// the host, from the launch's own spreads, and report every difference.
    #[serde(default)]
    pub check: bool,
    /// Lay open each question's candidates for offline scoring: its best
    /// this many files by the lock, with the answers and the files of its
    /// rarest exact matches, each section's best runs whole. None at 0.
    #[serde(default)]
    pub dump: usize,
}

fn one() -> usize {
    1
}

fn ten() -> usize {
    10
}

/// One question's answer.
#[derive(Serialize)]
pub struct LockQuestionView {
    pub id: String,
    pub rows: usize,
    pub capture_ms: f64,
    pub answer_rank: Option<usize>,
    pub answer_scores: Vec<(String, u32)>,
    pub top: Vec<(String, u32)>,
    pub locked_files: usize,
    /// Sections scored again on the host, with `check`.
    pub checked: usize,
    /// Their levels at the clamp, every layer.
    pub clamped: usize,
    /// The best float score among the answer files' sections, in spreads.
    pub answer_float: f32,
    /// Those the launch scored otherwise: `(path, device, host)`.
    pub mismatches: Vec<(String, u32, u32)>,
    /// Each row's token and the sample sections its lock reaches θ in.
    pub window: Vec<(String, u32)>,
    /// Each checked file's best run, best first, with `check`.
    pub runs: Vec<LockRunView>,
    /// Its candidates laid open, with `dump`.
    pub candidates: Option<CandidatesView>,
}

/// One question's candidates (`candle_conversation`'s `lock_dump`).
#[derive(Serialize)]
pub struct CandidatesView {
    pub rows: Vec<DumpRowView>,
    pub files: Vec<DumpFileView>,
}

/// One question row: its token and text, its scales (two heads at each
/// signed layer), its spreads, the sample sections its lock reaches θ in, and
/// the pool's sections holding its token.
#[derive(Serialize)]
pub struct DumpRowView {
    pub token: u32,
    pub text: String,
    pub scales: [f32; 6],
    pub sd: [f32; 3],
    pub count: u32,
    pub df: u32,
}

/// One candidate file.
#[derive(Serialize)]
pub struct DumpFileView {
    pub path: String,
    pub answer: bool,
    pub score: u32,
    pub rank: usize,
    pub exact_value: f32,
    pub sections: Vec<DumpSectionView>,
}

/// One candidate section: its lock, its length, its best runs and its
/// longest exact match, each range `[from, to)`.
#[derive(Serialize)]
pub struct DumpSectionView {
    pub score: u32,
    pub tokens: usize,
    pub runs: Vec<DumpRunView>,
    pub exact_rows: (usize, usize),
    pub exact_tokens: (usize, usize),
}

/// One run whole.
#[derive(Serialize)]
pub struct DumpRunView {
    pub rows: (usize, usize),
    pub tokens: (usize, usize),
    pub values: Vec<i32>,
}

/// Where a checked file's best run lies.
#[derive(Serialize)]
pub struct LockRunView {
    pub path: String,
    pub answer: bool,
    pub score: u32,
    /// The question rows it spans, `[from, to)`, and their text.
    pub rows: (usize, usize),
    pub question: String,
    /// The section text it spans, and with 12 tokens either side.
    pub text: String,
    pub context: String,
}

/// One launch's figures.
#[derive(Serialize)]
pub struct LockLaunchView {
    pub rows: usize,
    pub tokens: usize,
    pub pages: usize,
    pub uploaded_turns: usize,
    pub uploaded_bytes: u64,
    pub gallery_bytes: u64,
    pub ensure_ms: f64,
    pub tables_ms: f64,
    pub kernel_ms: f64,
    /// Each row's spread at each signed layer, `[row × 3 + layer]`.
    pub sd: Vec<f32>,
}

#[derive(Serialize)]
pub struct LockScoreView {
    /// Why nothing was scored, when nothing was.
    pub error: Option<String>,
    pub questions: Vec<LockQuestionView>,
    pub pool_sections: usize,
    pub pool_files: usize,
    pub pool_ms: f64,
    pub launches: Vec<LockLaunchView>,
    /// Each launch's first row's spread at each signed layer, the kernel's
    /// and the host's, with `check`: `(device, host)`.
    pub spreads: Vec<([f32; 3], [f32; 3])>,
}

pub async fn lock_score(
    State(session): State<Arc<ZendSession>>,
    Json(req): Json<LockScoreReq>,
) -> Result<Json<LockScoreView>, StatusCode> {
    // Real GPU prefills, then a launch over the whole knowledge base.
    off_runtime(move || session.substrate_lock_score(req))
        .await?
        .map(Json)
        .ok_or(StatusCode::SERVICE_UNAVAILABLE)
}
