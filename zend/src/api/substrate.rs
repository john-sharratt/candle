//! zend's substrate viewer API (`/substrate.html`). A lazy hierarchy — the
//! overview is deliberately lightweight (storage + counts + layer metadata) and
//! is the host's (`GET /v1/substrate`, zend's line built by `crate::tenant`), as
//! is the tool catalog (`GET /v1/tools`); each drill-down level is its own
//! endpoint the page fetches only when the user expands that node. The views
//! themselves are the host's, which every tenant serves over its own substrate
//! (`host::substrate_views`):
//!
//! - `GET /v1/substrate/zend/system-prompt`       — the target layer's framing.
//! - `GET|DELETE /v1/substrate/zend/files/crowded` — the files sealed behind a
//!   crowded listing; a `DELETE` retires them for the ingest to seal again.
//! - `GET /v1/substrate/zend/layer/{name}`        — the conversations in one layer.
//! - `GET /v1/substrate/zend/layer/{name}/path?at=` — one folder of a layer's
//!   knowledge-base records (`repo_map`, `code_reading`), as the page opens it.
//! - `GET /v1/substrate/zend/layer/{name}/unit?path=&blob=` — one of those
//!   units' sealed sections, decoded, as the page opens its row.
//! - `GET /v1/substrate/zend/timeline/{tl}`       — one conversation's summary forest.
//! - `GET /v1/substrate/zend/timeline/{tl}/selection` — its most recent
//!   score-density selection: which nodes made the slot, why, and the
//!   pending/token/budget counters around it. Unlike the other routes this is
//!   NOT a substrate read — it is in-memory, last-write-wins per timeline, and
//!   empties on restart.
//!
//! All read the daemon's live `Substrate` through a cloned `Conversation` handle
//! (one version of it, held for the walk, which waits on no writer), never a
//! rebuild from the multi-GB redo log, and return `503` until the model is
//! loaded.

use std::sync::Arc;

use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::files::unit_sections::SectionText;
use candle_conversation::summary_tree::SelectionOrigin;
use host::substrate_views::{LayerConversations, PathLevel, SystemPromptView, TimelineDetail};

use crate::session::ZendSession;

/// Run `read` — a walk under the substrate lock — on the blocking pool.
///
/// The lock is the engine's: a projection, a seal or the persistence thread
/// can hold it for seconds, and a view waiting on it on the async runtime's
/// worker thread held that thread too. A few such waits stalled every route
/// those workers served — the performance page beside a slow substrate page.
/// Off the runtime, only the view that needs the lock waits for it.
async fn off_runtime<T: Send + 'static>(
    read: impl FnOnce() -> T + Send + 'static,
) -> Result<T, StatusCode> {
    tokio::task::spawn_blocking(read)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

pub async fn system_prompt(
    State(session): State<Arc<ZendSession>>,
) -> Result<Json<SystemPromptView>, StatusCode> {
    off_runtime(move || session.substrate_system_prompt())
        .await?
        .map(Json)
        .ok_or(StatusCode::SERVICE_UNAVAILABLE)
}

pub async fn layer(
    State(session): State<Arc<ZendSession>>,
    Path(name): Path<String>,
) -> Result<Json<LayerConversations>, StatusCode> {
    off_runtime(move || session.substrate_layer(&name))
        .await?
        .map(Json)
        .ok_or(StatusCode::NOT_FOUND)
}

/// Which folder of a layer's records to read.
#[derive(Deserialize)]
pub struct PathQuery {
    /// The folder, `/`-ended; absent or empty for the repositories.
    #[serde(default)]
    pub at: String,
}

/// `GET /v1/substrate/zend/layer/:name/path?at=` — one folder of a layer's
/// knowledge-base records, fetched as the page opens it.
pub async fn layer_path(
    State(session): State<Arc<ZendSession>>,
    Path(name): Path<String>,
    Query(q): Query<PathQuery>,
) -> Result<Json<PathLevel>, StatusCode> {
    off_runtime(move || session.substrate_layer_path(&name, &q.at))
        .await?
        .map(Json)
        .ok_or(StatusCode::NOT_FOUND)
}

/// Which unit of a layer's records to read.
#[derive(Deserialize)]
pub struct UnitQuery {
    pub path: String,
    pub blob: String,
}

/// `GET /v1/substrate/zend/layer/:name/unit?path=&blob=` — one unit's sealed
/// sections, decoded, fetched as the page opens its row.
pub async fn layer_unit(
    State(session): State<Arc<ZendSession>>,
    Path(name): Path<String>,
    Query(q): Query<UnitQuery>,
) -> Result<Json<Vec<SectionText>>, StatusCode> {
    off_runtime(move || session.substrate_layer_unit(&name, &q.path, &q.blob))
        .await?
        .map(Json)
        .ok_or(StatusCode::NOT_FOUND)
}

/// `POST /v1/substrate/zend/layer/:name/toggle` — flip a layer's runtime projection
/// kill switch (in-memory, non-persistent). Excluding a populated layer from
/// assembly lets you A/B whether it's the source of an incoherent response.
pub async fn toggle_layer(
    State(session): State<Arc<ZendSession>>,
    Path(name): Path<String>,
) -> Result<Json<LayerToggleResult>, StatusCode> {
    session
        .toggle_projection_layer(&name)
        .map(|disabled| Json(LayerToggleResult { name, disabled }))
        .ok_or(StatusCode::NOT_FOUND)
}

#[derive(Serialize)]
pub struct LayerToggleResult {
    pub name: String,
    /// The layer's new state after the flip (`true` = now excluded).
    pub disabled: bool,
}

pub async fn project(
    State(session): State<Arc<ZendSession>>,
    Json(req): Json<ProjectReq>,
) -> Result<Json<ProjectView>, StatusCode> {
    // The probe is a real GPU prefill + belief scan, as well as a substrate read.
    off_runtime(move || session.substrate_project(&req.text, req.decode))
        .await?
        .map(Json)
        .ok_or(StatusCode::SERVICE_UNAVAILABLE)
}

pub async fn timeline(
    State(session): State<Arc<ZendSession>>,
    Path(tl): Path<String>,
) -> Result<Json<TimelineDetail>, StatusCode> {
    // Timeline ids are raw u64 — carried as a string on the wire so JS never
    // rounds them through its 2^53 float mantissa.
    let raw: u64 = tl.parse().map_err(|_| StatusCode::BAD_REQUEST)?;
    off_runtime(move || session.substrate_timeline(raw))
        .await?
        // Model not loaded, or no such timeline — either way there's nothing to
        // show; the viewer only requests this after a successful overview.
        .map(Json)
        .ok_or(StatusCode::NOT_FOUND)
}

/// `GET /v1/substrate/zend/timeline/{tl}/selection` — see the module doc.
pub async fn selection(
    State(session): State<Arc<ZendSession>>,
    Path(tl): Path<String>,
) -> Result<Json<SelectionView>, StatusCode> {
    let raw: u64 = tl.parse().map_err(|_| StatusCode::BAD_REQUEST)?;
    session
        .substrate_selection(raw)
        // Model not loaded, unknown timeline, or no projection has run for it
        // yet (or it used the rule-based path, which records no diagnostic).
        .map(Json)
        .ok_or(StatusCode::NOT_FOUND)
}

/// `DELETE /v1/substrate/zend/timeline/{tl}` — tombstone one timeline by its RAW id.
///
/// The conversation-scoped `DELETE /v1/conversations/{id}` cannot reach these.
/// It derives the timeline as `hash(conv_id)`, which only addresses dialogue
/// conversations; a derived-layer timeline (`repo_map`, `code_reading`) is
/// created with its own id and carries an empty `conv_id`, so there is no string
/// that hashes to it. This route takes the id the inspection views already
/// print.
///
/// Tombstoning is the supported repair for a conversation whose *records* are
/// intact but whose *content* is wrong — a directory ingest that sealed its
/// turns and lost the couplings joining them, a turn whose chunk count says its
/// seal was interrupted. The marker makes the timeline invisible to the resume
/// probe (`metadata_values_for_key` and `timelines_with_metadata_key` both skip
/// tombstoned timelines), so the next ingest pass no longer counts the
/// directory as done and rebuilds it properly; a following compaction then
/// reclaims the dead records.
///
/// Idempotent — tombstoning an already-dead or unknown timeline is a no-op that
/// still reports success, so a bulk repair pass can be re-run without
/// bookkeeping.
pub async fn delete_timeline(
    State(session): State<Arc<ZendSession>>,
    Path(tl): Path<String>,
) -> Result<StatusCode, StatusCode> {
    let raw: u64 = tl.parse().map_err(|_| StatusCode::BAD_REQUEST)?;
    match off_runtime(move || session.tombstone_timeline_raw(raw)).await? {
        Some(Ok(())) => Ok(StatusCode::NO_CONTENT),
        Some(Err(e)) => {
            tracing::warn!(timeline = raw, "tombstone_timeline_raw failed: {e}");
            Err(StatusCode::INTERNAL_SERVER_ERROR)
        }
        // Model not loaded yet, or the id is not a valid timeline — the same
        // shape the sibling conversation routes return.
        None => Err(StatusCode::SERVICE_UNAVAILABLE),
    }
}

/// What `DELETE /v1/substrate/zend/system-prompt` retired.
#[derive(Debug, Serialize)]
pub struct SystemPromptRetired {
    /// Persisted section streams whose generation was ended — prefilled fresh
    /// at the next start.
    pub retired_streams: usize,
    /// Schema sections this process never registered (a section-tree variant
    /// no conversation has selected yet): nothing persisted to retire, and the
    /// first request for one prefills it under the current thresholds anyway.
    pub unregistered_sections: usize,
}

/// `DELETE /v1/substrate/zend/system-prompt` — retire the persisted copy of every
/// dialogue system-prompt section so the next start prefills them fresh.
///
/// A persisted section is keyed by its content, not by how it was compressed,
/// so a section whose text is unchanged is restored as first sealed however
/// the compression thresholds have moved since. This is how a threshold change
/// reaches the system prompt. The daemon keeps serving from its resident
/// copies until it restarts.
pub async fn retire_system_prompt(
    State(session): State<Arc<ZendSession>>,
) -> Result<Json<SystemPromptRetired>, StatusCode> {
    match off_runtime(move || session.retire_system_prompt()).await? {
        Some(Ok(retired)) => Ok(Json(retired)),
        Some(Err(e)) => {
            tracing::warn!("retire_system_prompt failed: {e}");
            Err(StatusCode::INTERNAL_SERVER_ERROR)
        }
        None => Err(StatusCode::SERVICE_UNAVAILABLE),
    }
}

/// What `/v1/substrate/zend/files/crowded` found: the folder listings that
/// show a summary line (`files::listing_shown`), the files they lead, and on a
/// `DELETE` the member streams retired with them.
#[derive(Debug, Serialize)]
pub struct CrowdedListings {
    /// The crowded listings' workspace paths, in path order.
    pub folders: Vec<String>,
    /// The files those listings lead — sealed behind them while they named
    /// every child.
    pub files: usize,
    /// Member streams whose persisted generation was ended: 0 for a `GET`.
    pub retired_streams: usize,
}

/// `GET /v1/substrate/zend/files/crowded` — the crowded listings and how many
/// files they lead, retiring nothing.
pub async fn crowded_listings(
    State(session): State<Arc<ZendSession>>,
) -> Result<Json<CrowdedListings>, StatusCode> {
    crowded(session, false).await
}

/// `DELETE /v1/substrate/zend/files/crowded` — retire every file a crowded
/// listing leads, its members' persisted generations and its record, so the
/// ingest's next pass seals it again behind the listing as it now reads.
/// Resident copies serve until then.
pub async fn retire_crowded_listings(
    State(session): State<Arc<ZendSession>>,
) -> Result<Json<CrowdedListings>, StatusCode> {
    crowded(session, true).await
}

async fn crowded(
    session: Arc<ZendSession>,
    retire: bool,
) -> Result<Json<CrowdedListings>, StatusCode> {
    match off_runtime(move || session.crowded_listings(retire)).await? {
        Some(Ok(found)) => Ok(Json(found)),
        Some(Err(e)) => {
            tracing::warn!("crowded_listings failed: {e:#}");
            Err(StatusCode::INTERNAL_SERVER_ERROR)
        }
        None => Err(StatusCode::SERVICE_UNAVAILABLE),
    }
}

/// zend's live tool catalog, as its entries in `GET /v1/tools`.
#[derive(Serialize)]
pub struct ToolsView {
    pub tools: Vec<ToolView>,
}

/// One tool in the live catalog.
#[derive(Serialize)]
pub struct ToolView {
    pub name: String,
    pub description: String,
    /// `true` for high-risk tools (dropped from the Restricted tools mode).
    pub high_risk: bool,
    /// JSON Schema for the call arguments. The GUI lists every parameter on a
    /// tool-call card from it — the ones a call left out included, with the
    /// default they took — since a call names only what it overrides.
    pub parameters: Value,
}

/// `GET /v1/substrate/zend/timeline/{tl}/selection` body — the most recent
/// score-density selection recorded for this timeline.
#[derive(Serialize)]
pub struct SelectionView {
    /// In selection order — oldest first, most recent last.
    pub selected: Vec<SelectedNodeView>,
    /// Pending turns at the moment of selection (bigger pending ⇒ smaller
    /// selection region).
    pub pending_count: usize,
    /// Total token cost of the selected set (excludes pending).
    pub selected_tokens: u32,
    /// Layer window budget used, for scale.
    pub budget: u32,
}

/// One selected node: which turn/summary, why it was chosen, and the score
/// that won it the slot (`None` for a node selection never scored, such as a
/// `Pending` or `HardAnchor` origin).
#[derive(Serialize)]
pub struct SelectedNodeView {
    pub node_id: u32,
    pub origin: SelectionOrigin,
    pub effective_score: Option<f32>,
}

/// `POST /v1/substrate/zend/project` request — the typed query to project.
#[derive(Deserialize)]
pub struct ProjectReq {
    pub text: String,
    /// Tokens of the model's answer to decode after the question, the probe
    /// taking their wide-Q too — what a live turn reprojects on once it has
    /// thought. One, the least the capture needs, when absent.
    #[serde(default = "one")]
    pub decode: usize,
}

fn one() -> usize {
    1
}

/// `POST /v1/substrate/zend/probe-q` body — a probe's captured Q and K: the
/// query prefilled as `/project` prefills it, `decode` tokens of its answer
/// decoded, and every real token's raw R16 Q and K returned beside its
/// signature, so a reader can run attention either way against the
/// substrate. Writes nothing.
#[derive(Serialize)]
pub struct ProbeQView {
    /// Signatures (and Q rows) that are the prefilled turn; the rest are the
    /// decoded answer's.
    pub question: usize,
    /// The turn's wide-Q, as `encode_wide_sigs` writes it, base64.
    pub sigs: String,
    /// Capture layers, KV heads and dims a token's Q row holds.
    pub layers: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    /// Tokens of `q` and `k`; 0 when the turn's blocks held no R16 to read
    /// them from.
    pub tokens: usize,
    /// The Q, `[token][layer][kv head][dim]` F16 little-endian, base64
    /// (`ProbeBand::encode_f16`).
    pub q: String,
    /// The K, laid as `q`.
    pub k: String,
}

pub async fn probe_q(
    State(session): State<Arc<ZendSession>>,
    Json(req): Json<ProjectReq>,
) -> Result<Json<ProbeQView>, StatusCode> {
    // A real GPU prefill, like `/project`.
    off_runtime(move || session.substrate_probe_q(&req.text, req.decode))
        .await?
        .map(Json)
        .ok_or(StatusCode::SERVICE_UNAVAILABLE)
}

/// `POST /v1/substrate/zend/project` body — what the query would retrieve, as tiles.
#[derive(Serialize)]
pub struct ProjectView {
    /// Query token count (the probe's wide-Q window length).
    pub query_tokens: usize,
    /// Selected turns + scored section members, sorted by belief score descending.
    pub tiles: Vec<ProjectTile>,
    /// The probe the query was scored by — its wide-Q, one signature a token,
    /// as `encode_wide_sigs` writes it, base64 — so a harness can score the
    /// same question again offline under formulas of its own
    /// (`candle-conversation/examples/provenance_gates/lab`). Empty when nothing
    /// was probed.
    pub probe: String,
    /// Signatures of `probe` that are the prefilled turn — its opener, the
    /// question and the assistant header; the rest are the decoded answer's.
    pub question: usize,
}

/// One retrieved item — a conversation turn/summary or a scored system-prompt
/// section (collection member) the query would pull in.
#[derive(Serialize)]
pub struct ProjectTile {
    /// `"normal"` | `"sot"` | `"sos"` | `"section"`.
    pub kind: &'static str,
    pub score: f32,
    pub selected: bool,
    pub layer: String,
    pub group: String,
    /// Turn: its conversation title (label / conv_id / file path) or `#index`.
    /// Section: the section/tool name.
    pub label: String,
    pub tokens: u32,
    /// Turn identity (raw timeline id as a string) — absent for sections.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeline: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<u32>,
    /// The full body (turn text, or the tool description) — clipped by the client.
    pub text: String,
}

impl ProjectTile {
    /// Ceiling on a tile's REPORTED score.
    ///
    /// A tile's score is a belief, and a belief is deliberately unbounded
    /// (`ToolBelief::update`): a lock-on settles at `fresh/β`, measured near
    /// ~207,000, which is useless to read. The bound is applied to the tile and
    /// nowhere upstream, because a tile is rendered for a human and never
    /// consumed again — a clamp on anything read back (the accumulator, or the
    /// persisted selection `PriorBelief::from_selection` reseeds from) ties the
    /// leaders and makes the selection arbitrary.
    ///
    /// It bounds every tile kind alike: turn tiles and section tiles are both
    /// beliefs on the same normalized band.
    ///
    /// 5,000 leaves 6.25x of headroom over `CommittedToolScope`'s `min_score` of
    /// 800, so a bounded readout still separates a strong hit from a marginal
    /// one.
    pub const SCORE_CAP: f32 = 5_000.0;

    /// Bound this tile's score for the readout.
    ///
    /// Call AFTER ranking: tiles sort on the raw belief, and clamping first ties
    /// every leader past the cap, so the readout's order — the thing its margin
    /// is read for — becomes arbitrary.
    pub fn cap_score(&mut self) {
        self.score = self.score.min(Self::SCORE_CAP);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile(score: f32) -> ProjectTile {
        ProjectTile {
            kind: "section",
            score,
            selected: true,
            layer: String::new(),
            group: String::new(),
            label: String::new(),
            tokens: 0,
            timeline: None,
            index: None,
            text: String::new(),
        }
    }

    /// A score past the cap reports AT the cap; one inside it reports untouched.
    #[test]
    fn a_tile_score_is_bounded_at_the_cap_and_untouched_below_it() {
        let mut past = tile(143_035.0);
        past.cap_score();
        assert_eq!(past.score, ProjectTile::SCORE_CAP);

        let mut inside = tile(802.2);
        inside.cap_score();
        assert_eq!(inside.score, 802.2);
    }

    /// The catalog carries each tool's argument schema, so the GUI can list the
    /// parameters a call left out.
    #[test]
    fn a_tool_view_serializes_its_parameter_schema() {
        let view = ToolView {
            name: "file_read".to_string(),
            description: String::new(),
            high_risk: false,
            parameters: serde_json::json!({"properties": {"path": {"type": "string"}}}),
        };
        let json = serde_json::to_value(&view).unwrap();
        assert_eq!(json["parameters"]["properties"]["path"]["type"], "string");
    }
}
