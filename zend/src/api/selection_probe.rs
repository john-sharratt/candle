//! `POST /v1/substrate/zend/selection-probe` — questions run through the three
//! phases of selection on this member's real path
//! (`docs/provenance_selection_v2.md` §9.10, §9.11): the lock, reverse
//! attention and forward attention on its card over the resident pool, the
//! last over the sections' L43 K pages. Answers the selection-probe dump
//! (`candle_conversation::provenance::three_phase::dump`), binary: every
//! phase's data and what production placed for each question. What each step
//! cost is in the `x-selection-timings` header. Writes nothing.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};

use super::substrate::off_runtime;
use crate::session::ZendSession;

/// A question and the files that answer it, as the knowledge base names them
/// (`candle/docs/a.md`).
#[derive(Deserialize)]
pub struct SelectionQuestionReq {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub answers: Vec<String>,
}

#[derive(Deserialize)]
pub struct SelectionProbeReq {
    pub questions: Vec<SelectionQuestionReq>,
    /// Tokens of the answer decoded after each question; its signatures are
    /// not read, only the question's.
    #[serde(default)]
    pub decode: usize,
    /// Pool only the files no deeper than this below their repository; the
    /// whole knowledge base when absent.
    #[serde(default)]
    pub max_depth: Option<usize>,
    /// The settings to place under, each absent one production's
    /// (`three_phase::dials`): a sweep moves them here without moving the
    /// member's own. `shortlist` is also how many files' sections phases 2 and
    /// 3 read.
    #[serde(default)]
    pub shortlist: Option<usize>,
    #[serde(default)]
    pub reverse_temp: Option<usize>,
    #[serde(default)]
    pub reverse_layers: Option<Vec<usize>>,
    #[serde(default)]
    pub cut_tau: Option<f32>,
    /// Phase 1's joined score's weight in phase 2's cut; 0 is the reverse
    /// score alone.
    #[serde(default)]
    pub cut_prior: Option<f32>,
    #[serde(default)]
    pub forward_temp: Option<usize>,
    /// Phase 3's mean of the best this many query tokens; 0 the mean of all.
    #[serde(default)]
    pub forward_top: Option<usize>,
    /// Phase 2's cut score's weight in phase 3's order; 0 the forward score
    /// alone.
    #[serde(default)]
    pub order_prior: Option<f32>,
    /// Phase 1's best this many files kept whatever phase 2 reads of them.
    #[serde(default)]
    pub cut_spares: Option<usize>,
    /// The weight of a file's size taken from phase 3's order.
    #[serde(default)]
    pub order_size: Option<f32>,
    #[serde(default)]
    pub budget: Option<usize>,
    /// Phase 1's best this many files placed before phase 3's order.
    #[serde(default)]
    pub lock_reserve: Option<usize>,
    /// Phase 1's exact value's weight beside the lock; 0 is the lock alone.
    #[serde(default)]
    pub exact_weight: Option<f64>,
    /// Phase 1's run threshold, in levels.
    #[serde(default)]
    pub theta: Option<i32>,
    /// How strongly phase 1 weighs a common row down (`sig_v2::lock_weights`).
    #[serde(default)]
    pub lock_beta: Option<f64>,
    /// The calibration questions phase 1 locks beside each section's
    /// content: none when absent, every one at 0, a ranked section's best `k`.
    #[serde(default)]
    pub questions_per_section: Option<usize>,
}

/// What each step cost, in milliseconds, and what phases 2 and 3 read.
#[derive(Serialize)]
pub struct SelectionTimingsView {
    pub capture_ms: f64,
    pub pool_ms: f64,
    pub lock_ms: f64,
    pub exact_ms: f64,
    pub reverse_ms: f64,
    pub forward_ms: f64,
    pub forward_keys_ms: f64,
    pub forward_card_ms: f64,
    pub strips_built: usize,
    pub k_written: usize,
    /// Sections phase 2 read, and their tokens: every shortlisted file's.
    pub sections: usize,
    pub tokens: usize,
    /// Sections phase 3 read: those of the files each question's cut keeps.
    pub forward_sections: usize,
    pub calibrations: usize,
    pub gallery_bytes: u64,
}

/// A probe's answer, or why there is none.
pub enum SelectionAnswer {
    Dump {
        bytes: Vec<u8>,
        timings: SelectionTimingsView,
    },
    Failed(String),
}

pub async fn selection_probe(
    State(session): State<Arc<ZendSession>>,
    Json(req): Json<SelectionProbeReq>,
) -> Response {
    // Real GPU prefills, then three launches over the pool.
    match off_runtime(move || session.substrate_selection_probe(req)).await {
        Err(code) => code.into_response(),
        Ok(None) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
        Ok(Some(SelectionAnswer::Failed(e))) => {
            (StatusCode::UNPROCESSABLE_ENTITY, e).into_response()
        }
        Ok(Some(SelectionAnswer::Dump { bytes, timings })) => {
            let timings = serde_json::to_string(&timings).unwrap_or_default();
            let mut res = Bytes::from(bytes).into_response();
            let headers = res.headers_mut();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            if let Ok(v) = HeaderValue::from_str(&timings) {
                headers.insert("x-selection-timings", v);
            }
            res
        }
    }
}
