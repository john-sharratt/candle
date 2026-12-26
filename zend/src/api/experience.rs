//! `/v1/substrate/zend/experience` — a calibration set's conversations
//! (`session::experience`): one ended, and a set read back whole.

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;

use crate::mcp::ownership::{may_open, Viewer};
use crate::session::experience::{EndReq, ReplayReq, SetRead};
use crate::session::ZendSession;

type Refused = (StatusCode, String);

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> anyhow::Result<T> + Send + 'static,
) -> Result<T, Refused> {
    let refused = |m: String| (StatusCode::INTERNAL_SERVER_ERROR, m);
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| refused(e.to_string()))?
        .map_err(|e| refused(format!("{e:#}")))
}

/// `POST …/experience/end`: `{conv_id, ended}`.
pub async fn end(
    State(session): State<Arc<ZendSession>>,
    headers: HeaderMap,
    Json(req): Json<EndReq>,
) -> Result<StatusCode, Refused> {
    if !may_open(&req.conv_id, &headers, session.roles()) {
        return Err((StatusCode::NOT_FOUND, "no such conversation".into()));
    }
    blocking(move || session.end_experience(&req)).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// `GET …/experience/sets/{set}`: the conversations of it the caller may open.
pub async fn read(
    State(session): State<Arc<ZendSession>>,
    headers: HeaderMap,
    Path(set): Path<String>,
) -> Result<Json<SetRead>, Refused> {
    let viewer = Viewer::of(&headers, session.roles());
    blocking(move || session.read_set(&set, |conv_id| viewer.may_open(conv_id)))
        .await
        .map(Json)
}

/// `POST …/experience/replay`: a set's windows through the three phases again,
/// answered as the dump of every phase's data.
pub async fn replay(
    State(session): State<Arc<ZendSession>>,
    Json(req): Json<ReplayReq>,
) -> Result<Vec<u8>, Refused> {
    blocking(move || session.replay_set(&req)).await
}
