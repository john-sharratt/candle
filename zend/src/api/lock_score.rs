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
    pub text: String,
    #[serde(default)]
    pub answers: Vec<String>,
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
