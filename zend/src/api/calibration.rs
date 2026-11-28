//! `/v1/calibration/thinking` — how many calibration questions think at once
//! on this member, read and set while a sweep runs.
//!
//! The width bounds what the calibration sweep hands the scheduler, which still
//! admits by its own rates and room; a narrower width takes no place a
//! question holds. Set for this process only: a restart is back at the
//! default (`calibrate::run`'s `THINKING_WIDTH`).

use axum::http::StatusCode;
use axum::Json;
use serde::{Deserialize, Serialize};

use crate::calibrate::run::{set_thinking_width, thinking};

/// The width and how many hold it.
#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct Thinking {
    pub width: usize,
    pub held: usize,
}

/// The width to set.
#[derive(Debug, Deserialize)]
pub struct SetThinking {
    pub width: usize,
}

fn now() -> Thinking {
    let (width, held) = thinking();
    Thinking { width, held }
}

/// `GET /v1/calibration/thinking`.
pub async fn get_thinking() -> Json<Thinking> {
    Json(now())
}

/// `PUT /v1/calibration/thinking` `{"width": N}` — `N` from 1; 0 is refused.
pub async fn put_thinking(Json(req): Json<SetThinking>) -> Result<Json<Thinking>, StatusCode> {
    if req.width == 0 {
        return Err(StatusCode::UNPROCESSABLE_ENTITY);
    }
    set_thinking_width(req.width);
    tracing::info!(
        target: "zend::calibrate",
        width = req.width,
        "calibration thinking width set"
    );
    Ok(Json(now()))
}
