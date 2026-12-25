//! `POST /v1/substrate/zend/scaffold-trial` — one question over the same placed
//! files, once for each way of storing and reading them
//! (`session::scaffold_trial`).

use std::sync::Arc;

use axum::{extract::State, http::StatusCode, Json};

use crate::session::scaffold_trial::{Trial, TrialReq};
use crate::session::ZendSession;

pub async fn run(
    State(session): State<Arc<ZendSession>>,
    Json(req): Json<TrialReq>,
) -> Result<Json<Trial>, (StatusCode, String)> {
    tokio::task::spawn_blocking(move || session.scaffold_trial(&req))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))
}
