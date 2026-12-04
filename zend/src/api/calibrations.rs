//! The knowledge base's calibrations, for review (`session::file_reseal`):
//!
//! - `GET /v1/substrate/zend/calibrations?format=&offset=&limit=&flagged=` —
//!   every calibration's subject, unit, marker, questions and grounding, and
//!   every unit's recorded failures with when each count was last written
//!   (`written_ms`, so the failures of one stretch can be told apart and
//!   cleared through `retire`): `json` whole, `text` a block per
//!   calibration with its flags (`calibrate::review::render_text`), a page at
//!   a time, or `summary` counted; `flagged=true` keeps only the calibrations
//!   showing a flag;
//! - `POST /v1/substrate/zend/calibrations/probe` `{units, framings}` — each
//!   unit's draft asked under each framing, together, read back and grounded,
//!   nothing sealed (`calibrate::draft_probe`);
//! - `POST /v1/substrate/zend/calibrations/retire` `{timelines, units}` — those
//!   calibrations tombstoned and their units' failure counts cleared, so the
//!   next pass calibrates those sections again, and no other;
//! - `POST /v1/substrate/zend/files/reseal` `{paths}` — those files sealed and
//!   calibrated again, and no other.

use std::sync::Arc;

use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;

use super::substrate::off_runtime;
use crate::calibrate::review::{flags_of, render_text, summary};
use crate::calibrate::run::MAX_FAILURES;
use crate::session::draft_probe::{ProbeOutcome, ProbeReq};
use crate::session::file_reseal::{FileResealed, Recalibrated};
use crate::session::ZendSession;

/// How the review is answered.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    #[default]
    Json,
    Text,
    Summary,
}

/// A review's shape and, for `text`, its page.
#[derive(Debug, Deserialize)]
pub struct ReviewQuery {
    #[serde(default)]
    pub format: Format,
    #[serde(default)]
    pub offset: usize,
    #[serde(default = "every")]
    pub limit: usize,
    /// Only the calibrations showing a flag (`calibrate::review::flags`).
    #[serde(default)]
    pub flagged: bool,
}

fn every() -> usize {
    usize::MAX
}

/// The sections to calibrate again: their calibrations by timeline, and
/// units with no calibration by key.
#[derive(Debug, Deserialize)]
pub struct RecalibrateReq {
    #[serde(default)]
    pub timelines: Vec<u64>,
    #[serde(default)]
    pub units: Vec<String>,
}

pub async fn recalibrate(
    State(session): State<Arc<ZendSession>>,
    Json(req): Json<RecalibrateReq>,
) -> Result<Json<Recalibrated>, (StatusCode, String)> {
    match off_runtime(move || session.recalibrate(&req.timelines, &req.units))
        .await
        .map_err(|s| (s, "the retirement did not run".to_string()))?
    {
        Some(Ok(done)) => Ok(Json(done)),
        Some(Err(e)) => Err((StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}"))),
        None => Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "the model is not loaded".to_string(),
        )),
    }
}

/// The files to seal and calibrate again, by workspace path.
#[derive(Debug, Deserialize)]
pub struct ResealReq {
    pub paths: Vec<String>,
}

pub async fn review(
    State(session): State<Arc<ZendSession>>,
    Query(q): Query<ReviewQuery>,
) -> Result<Response, StatusCode> {
    let mut review = off_runtime(move || session.calibration_review())
        .await?
        .ok_or(StatusCode::SERVICE_UNAVAILABLE)?;
    if q.flagged {
        review.calibrations.retain(|c| !flags_of(c).is_empty());
    }
    Ok(match q.format {
        Format::Json => Json(review).into_response(),
        Format::Summary => Json(summary(&review, MAX_FAILURES)).into_response(),
        Format::Text => render_text(&review, q.offset, q.limit).into_response(),
    })
}

pub async fn probe(
    State(session): State<Arc<ZendSession>>,
    Json(req): Json<ProbeReq>,
) -> Result<Json<Vec<ProbeOutcome>>, (StatusCode, String)> {
    match off_runtime(move || session.probe_drafts(&req))
        .await
        .map_err(|s| (s, "the probe did not run".to_string()))?
    {
        Some(Ok(done)) => Ok(Json(done)),
        Some(Err(e)) => Err((StatusCode::BAD_REQUEST, format!("{e:#}"))),
        None => Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "the model is not loaded".to_string(),
        )),
    }
}

pub async fn reseal(
    State(session): State<Arc<ZendSession>>,
    Json(req): Json<ResealReq>,
) -> Result<Json<Vec<FileResealed>>, (StatusCode, String)> {
    match off_runtime(move || session.reseal_files(&req.paths))
        .await
        .map_err(|s| (s, "the reseal did not run".to_string()))?
    {
        Some(Ok(done)) => Ok(Json(done)),
        Some(Err(e)) => Err((StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}"))),
        None => Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "the model is not loaded".to_string(),
        )),
    }
}
