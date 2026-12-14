//! `GET /v1/conversations` — sidebar population.
//! `GET /v1/conversations/{id}` — recovered turn history, with its projection
//!   points light; the projection panel fetches one point in full from
//!   `GET /v1/conversations/{id}/projections/{turn}/{event}` (see `projections`).
//! `POST /v1/conversations/{id}/archive` — archive (one-way): set archived = true
//!   and mark the timeline for TextOnly distillation. There is no unarchive —
//!   distillation drops the KV, so an archived conversation can't be resumed.
//! `DELETE /v1/conversations/{id}` — tombstone (permanent; reclaimed at compaction).
//!
//! Archive appends a `RecordType::ConvState` record (last-writer-wins) plus a
//! `RecordType::Distilled` marker, and updates the in-RAM substrate. The sidebar
//! filters archived entries out unless `?include_archived=true` is set on the
//! list call — that's the "show archived" checkbox at the bottom of the sidebar.

use std::collections::BTreeMap;
use std::fmt::Display;
use std::sync::Arc;

use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use candle_conversation::turn_layout::ThinkingLength;
use candle_conversation::{RecoveredMessage, Role as TurnRole};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::chat;
use super::compressed;
use crate::chatml::split_turn;
use crate::mcp::ownership::Viewer;
use crate::parts::{parts_of, Part};
use crate::projection_event::ProjectionSpanOut;
use crate::session::{ConvEntry, ConversationDials, UploadInfo, UploadStats, ZendSession};
use crate::tools::tool_catalog;
use crate::types::Role;
use crate::working_set::coverage::response_bodies;

#[derive(Debug, Default, Deserialize)]
pub struct ListQuery {
    /// When true, archived conversations are included in the response.
    /// Defaults to false — the sidebar hides archived rows behind the
    /// "show archived" checkbox.
    #[serde(default)]
    pub include_archived: bool,
}

/// Run `answer` on the blocking pool: reading a conversation back, encoding it
/// and gzipping it are tens of milliseconds for a long one, and the runtime's
/// threads are the ones `/mcp` answers on.
async fn off_runtime(answer: impl FnOnce() -> Response + Send + 'static) -> Response {
    tokio::task::spawn_blocking(answer)
        .await
        .unwrap_or_else(|e| {
            tracing::error!("a conversations reply panicked: {e}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        })
}

pub async fn list(
    State(session): State<Arc<ZendSession>>,
    headers: HeaderMap,
    Query(q): Query<ListQuery>,
) -> Response {
    off_runtime(move || {
        let viewer = Viewer::of(&headers, session.roles());
        list_response(
            session.list_conversations(q.include_archived),
            &viewer,
            &headers,
        )
    })
    .await
}

/// The listing of `rows` that `viewer` may open — a worker `/mcp` started is
/// listed to its owner and an Admin alone (`crate::mcp::ownership`) —
/// compressed for a client that takes it, and never cached.
pub fn list_response(rows: Vec<ConvEntry>, viewer: &Viewer, headers: &HeaderMap) -> Response {
    let conversations = rows
        .into_iter()
        .filter(|c| viewer.may_open(&c.id))
        .collect();
    compressed::json(&ListBody { conversations }, headers)
}

pub async fn archive(
    State(session): State<Arc<ZendSession>>,
    Path(id): Path<String>,
) -> Result<StatusCode, StatusCode> {
    change_answer(&id, "archive", session.holds_conversation(&id), || {
        session.archive_conversation(&id)
    })
}

pub async fn delete(
    State(session): State<Arc<ZendSession>>,
    Path(id): Path<String>,
) -> Result<StatusCode, StatusCode> {
    change_answer(&id, "tombstone", session.holds_conversation(&id), || {
        session.tombstone_conversation(&id)
    })
}

/// Stop conversation `id`'s running turn — the stop button. Routed to the
/// member holding the conversation, which is the one running its turn
/// ([`crate::stops`]).
pub async fn stop(
    State(session): State<Arc<ZendSession>>,
    Path(id): Path<String>,
) -> Result<StatusCode, StatusCode> {
    change_answer(&id, "stop", session.holds_conversation(&id), || {
        session.stop_conversation(&id)
    })
}

/// The answer to an archive, a delete or a stop of conversation `id`, `held` saying
/// whether this daemon holds it and `act` making the change: `503` while the
/// model loads, `404` for a conversation it does not hold — nothing would
/// change, and answering done would hide a mistyped or not-yet-written id — and
/// otherwise what `act` reports.
fn change_answer<E: Display>(
    id: &str,
    what: &str,
    held: Option<bool>,
    act: impl FnOnce() -> Option<Result<(), E>>,
) -> Result<StatusCode, StatusCode> {
    match held {
        None => return Err(StatusCode::SERVICE_UNAVAILABLE),
        Some(false) => return Err(StatusCode::NOT_FOUND),
        Some(true) => {}
    }
    match act() {
        Some(Ok(())) => Ok(StatusCode::NO_CONTENT),
        Some(Err(e)) => {
            tracing::warn!(conv_id = %id, "{what} failed: {e}");
            Err(StatusCode::INTERNAL_SERVER_ERROR)
        }
        // The model unloaded between the two calls.
        None => Err(StatusCode::SERVICE_UNAVAILABLE),
    }
}

/// `GET /v1/conversations/{id}/live` — the reply in flight, as a chat stream.
///
/// For a client that reconnected mid-turn (a reload, a dropped phone
/// connection): every frame the turn has streamed so far, then the rest as they
/// come, ending with the turn. `404` when nothing is in flight — the stored
/// conversation is then complete.
pub async fn live(
    State(session): State<Arc<ZendSession>>,
    Path(id): Path<String>,
) -> Result<Response, StatusCode> {
    let turn = session.live_turn(&id).ok_or(StatusCode::NOT_FOUND)?;
    Ok(chat::follow_sse(turn.follow()))
}

pub async fn get(
    State(session): State<Arc<ZendSession>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    off_runtime(move || {
        history_response(&session, id, &headers).unwrap_or_else(IntoResponse::into_response)
    })
    .await
}

/// The conversation `id`'s history, as `GET` answers it.
fn history_response(
    session: &ZendSession,
    id: String,
    headers: &HeaderMap,
) -> Result<Response, StatusCode> {
    // Read before the history: a turn that finishes in between is then stored
    // in full and the client's follow finds nothing to follow, rather than the
    // history missing a turn nobody says is live.
    let live = session.live_turn(&id);
    let mut history = session
        .conversation_history(&id)
        .ok_or(StatusCode::SERVICE_UNAVAILABLE)?;
    // A reply in flight is the live stream's to show, every round of it from
    // the first: the history stops where it started, and the question it
    // answers — which the substrate records only with the reply's first round —
    // is shown from the record.
    // Its sealed rounds' projection points go with it.
    let reply_assistant_turns = match &live {
        Some(turn) => cut_reply(&mut history, turn.history_before()),
        None => 0,
    };

    // Uploaded files recorded against this conversation (substrate event),
    // grouped by their turn position so a burst dropped together tiles into
    // one inline marker. Recovered with the conversation, so they replay on
    // resume. Also returned as a flat `uploads` list for the files pane.
    let recovered_uploads = session.conversation_uploads(&id);
    let uploads: Vec<UploadOut> = recovered_uploads.iter().map(UploadOut::from).collect();
    let mut groups: BTreeMap<u32, Vec<UploadOut>> = BTreeMap::new();
    for u in &recovered_uploads {
        groups
            .entry(u.turn_index)
            .or_default()
            .push(UploadOut::from(u));
    }
    // Emit an `upload` marker message for every upload group whose turn
    // boundary is `<= boundary`, draining them in turn order.
    let mut emit_uploads = |messages: &mut Vec<HistoryMessage>, boundary: u32| {
        while let Some(&k) = groups.keys().next() {
            if k > boundary {
                break;
            }
            let files = groups.remove(&k).unwrap();
            messages.push(HistoryMessage {
                role: "upload",
                content: String::new(),
                no_think: false,
                thinking: None,
                tool_tokens: Vec::new(),
                spans: Vec::new(),
                files,
                error: None,
                parts: Vec::new(),
            });
        }
    };

    // Each recovered turn is one stored ChatML stream; split it back into
    // role-attributed bubbles server-side (docs/zend_ui_redesign.md decision 9)
    // so the client renders one bubble per role without any ChatML parsing.
    // Upload markers are interleaved at their recorded turn boundaries.
    let mut messages: Vec<HistoryMessage> = Vec::new();
    emit_uploads(&mut messages, 0); // uploads before the first turn
    let turn_errors = session.conversation_turn_errors(&id);
    let mut turn_no: u32 = 0;
    for entry in history {
        turn_no += 1;
        let first_bubble = messages.len();
        let error = (entry.role == TurnRole::Assistant)
            .then(|| turn_errors.get(&entry.turn).cloned())
            .flatten();
        // The reasoning length belongs to the first assistant bubble the turn
        // splits into — the one its thinking block renders in.
        let mut thinking = entry.thinking;
        // Likewise the tool results' lengths, to the first user bubble.
        let mut tool_tokens = entry.tool_tokens;
        for (r, c) in split_turn(chat_role(entry.role), &entry.text) {
            // The turn's `no_think` belongs on the USER bubble only — a bundled
            // turn can split into both roles, so tag the assistant half `false`.
            let user_no_think = entry.no_think && r == Role::User;
            let thinking = if r == Role::Assistant {
                thinking.take()
            } else {
                None
            };
            let tool_tokens = if r == Role::User {
                std::mem::take(&mut tool_tokens)
            } else {
                Vec::new()
            };
            messages.push(HistoryMessage {
                role: role_str(r),
                content: c,
                no_think: user_no_think,
                thinking,
                tool_tokens,
                spans: Vec::new(),
                files: Vec::new(),
                error: None,
                parts: Vec::new(),
            });
        }
        attach_turn_error(&mut messages[first_bubble..], error);
        emit_uploads(&mut messages, turn_no);
    }
    // Any uploads recorded past the last turn (uploaded after the final turn)
    // append at the end.
    emit_uploads(&mut messages, u32::MAX);
    attach_parts(&mut messages);
    // A resumed turn's question is already in the history, sealed with the
    // rounds before the restart: it has none of its own to show.
    if let Some(user) = live.as_ref().and_then(|turn| turn.user()) {
        messages.push(HistoryMessage {
            role: role_str(Role::User),
            content: user.to_string(),
            no_think: false,
            thinking: None,
            tool_tokens: Vec::new(),
            spans: Vec::new(),
            files: Vec::new(),
            error: None,
            parts: Vec::new(),
        });
    }

    // Re-attach the recorded projection points, light. Records correspond to
    // the most recent decodes, so align them to the *trailing* assistant
    // bubbles — that way conversations recovered from disk (no records) keep
    // their older turns dot-free without shifting the mapping. Each point keeps
    // its `(turn, event)` address so the panel can fetch it in full.
    let mut records = session.conversation_spans(&id);
    records.truncate(records.len().saturating_sub(reply_assistant_turns));
    let assistant_idxs: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == "assistant")
        .map(|(i, _)| i)
        .collect();
    let take = records.len().min(assistant_idxs.len());
    let first = records.len() - take;
    for (j, spans) in records.drain(first..).enumerate() {
        let mi = assistant_idxs[assistant_idxs.len() - take + j];
        messages[mi].spans = spans;
    }

    let title = session.conversation_label(&id);
    let branches = session.conversation_branches(&id);
    let dials = session.conversation_dials(&id);
    let turns = session.conversation_turn_count(&id);
    Ok(compressed::json(
        &HistoryBody {
            id,
            title,
            branches,
            messages,
            uploads,
            dials,
            live: live.is_some(),
            turns,
        },
        headers,
    ))
}

/// Cut `history` back to the `history_before` entries that predate a reply in
/// flight, answering how many of the removed entries were the reply's own
/// assistant turns — each carries a projection record that must go with it.
fn cut_reply(history: &mut Vec<RecoveredMessage>, history_before: usize) -> usize {
    let cut = history_before.min(history.len());
    let assistant = history[cut..]
        .iter()
        .filter(|m| m.role == TurnRole::Assistant)
        .count();
    history.truncate(cut);
    assistant
}

/// Give every assistant bubble its parts (`crate::parts`), each call with the
/// result that answered it: the tool results of the next user bubble, in call
/// order, with their lengths. The GUI draws a reply from these and parses no
/// text.
fn attach_parts(messages: &mut [HistoryMessage]) {
    for i in 0..messages.len() {
        if messages[i].role != "assistant" {
            continue;
        }
        let results: Vec<(Value, Option<usize>)> = messages[i + 1..]
            .iter()
            .find(|m| m.role == "user" || m.role == "assistant")
            .filter(|m| m.role == "user")
            .map(|m| {
                response_bodies(&m.content)
                    .into_iter()
                    .enumerate()
                    .map(|(k, body)| {
                        let value = serde_json::from_str(body.trim())
                            .unwrap_or_else(|_| Value::String(body.to_string()));
                        (value, m.tool_tokens.get(k).map(|&t| t as usize))
                    })
                    .collect()
            })
            .unwrap_or_default();
        messages[i].parts = parts_of(&messages[i].content, tool_catalog(), &results);
    }
}

/// Put a failed turn's `error` on the last assistant bubble the turn split
/// into — where its reply stopped. `bubbles` are the turn's own.
fn attach_turn_error(bubbles: &mut [HistoryMessage], error: Option<String>) {
    if let Some(last) = bubbles.iter_mut().rev().find(|m| m.role == "assistant") {
        last.error = error;
    }
}

fn chat_role(role: TurnRole) -> Role {
    match role {
        TurnRole::User => Role::User,
        TurnRole::Assistant => Role::Assistant,
        TurnRole::System => Role::System,
    }
}

fn role_str(role: Role) -> &'static str {
    match role {
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::System => "system",
        Role::Tool => "tool",
    }
}

#[derive(Serialize)]
pub struct ListBody {
    pub conversations: Vec<ConvEntry>,
}

#[derive(Serialize)]
pub struct HistoryBody {
    pub id: String,
    /// The conversation's title, when something has labelled it — the same
    /// label the sidebar lists.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The branch this conversation works on in each repository, by
    /// repository name. Absent when it has none — a workspace with no git
    /// repository, or a conversation the model has not loaded.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub branches: BTreeMap<String, String>,
    pub messages: Vec<HistoryMessage>,
    /// Every file uploaded to this conversation (recovered from the
    /// substrate), newest-last — hydrates the files pane on resume.
    pub uploads: Vec<UploadOut>,
    /// The composer dials this conversation last ran under. The GUI sets its
    /// dials from these when the conversation is opened, so a conversation
    /// continues at the settings it was held at rather than at whatever the
    /// composer happened to be showing. Absent for one that has never taken a
    /// turn — the client keeps its own defaults there.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dials: Option<ConversationDials>,
    /// A reply is in flight: `messages` ends at its user turn and the turns it
    /// has sealed so far, and `GET /v1/conversations/{id}/live` streams the
    /// whole reply, from its start, until it ends.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub live: bool,
    /// How many turns the conversation holds — what a job's view of the task
    /// running in it says too, so the page knows when its copy is behind.
    pub turns: u32,
}

#[derive(Serialize)]
pub struct HistoryMessage {
    pub role: &'static str,
    pub content: String,
    /// Whether this turn was generated with thinking suppressed (the `/no_think`
    /// dial active at submit).  Set on USER bubbles; the GUI re-renders the
    /// `/no_think` soft-switch (`Glue.no_think`) right after `user_start` on each
    /// prior user bubble where this is true — mirroring what the engine's
    /// assembler now injects into the real model input.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_think: bool,
    /// On an assistant bubble whose turn reasoned: how long the reasoning was,
    /// in tokens — exact from the turn's record, or estimated (`exact: false`)
    /// when its K/V was dropped. The thinking block shows it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingLength>,
    /// On a user bubble that carries tool results: each result's length in
    /// tokens as it sits in the context, one per `<tool_response>` block in
    /// order. The expanded tool card's output header shows it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_tokens: Vec<u32>,
    /// Projection points for this bubble (assistant turns only), light — the
    /// timeline's fields and each point's address. Omitted from the wire when
    /// empty.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub spans: Vec<ProjectionSpanOut>,
    /// Uploaded files — set only on `role: "upload"` marker messages, which
    /// the GUI renders as an inline row of clickable file tiles. Omitted
    /// (empty) on ordinary user/assistant bubbles.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<UploadOut>,
    /// Why the turn stopped, on the last assistant bubble of a turn that
    /// failed — kept as the turn sealed, so a reload shows the failure the
    /// live stream did instead of a reply that just ends.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// On an assistant bubble: its prose, reasoning and calls, each call with
    /// its result (`crate::parts`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<Part>,
}

/// One uploaded file as the history/pane wire shape — the metadata the GUI
/// needs to render a tile and open the file's content by `id`.
#[derive(Serialize)]
pub struct UploadOut {
    pub id: u64,
    pub name: String,
    pub ext: String,
    pub kind: String,
    pub size: String,
    pub added: String,
    /// Measured throughput of the upload batch (shared by every file dropped
    /// together). Absent on older events or model-less uploads; drives the
    /// inline stat line and the file viewer's upload-time note.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stats: Option<UploadStats>,
}

impl From<&UploadInfo> for UploadOut {
    fn from(u: &UploadInfo) -> Self {
        UploadOut {
            id: u.id,
            name: u.name.clone(),
            ext: u.ext.clone(),
            kind: u.kind.clone(),
            size: u.size.clone(),
            added: u.added.clone(),
            stats: u.stats.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A change to a conversation this daemon does not hold is not found,
    /// and nothing is attempted.** An id with a stray `\r` hashes to a timeline
    /// no one holds; archiving it answered `204` and changed nothing, so 39
    /// archives were reported done that never happened.
    #[test]
    fn a_change_to_a_conversation_not_held_is_not_found() {
        let mut acted = false;
        let answer = change_answer::<String>("c-1\r", "archive", Some(false), || {
            acted = true;
            Some(Ok(()))
        });
        assert_eq!(answer, Err(StatusCode::NOT_FOUND));
        assert!(!acted);
    }

    /// A held conversation's change answers as the change went: done, failed,
    /// or the model gone; and none is attempted while the model loads.
    #[test]
    fn a_change_to_a_held_conversation_answers_as_it_went() {
        let ok = || Some(Ok::<(), String>(()));
        let failed = || Some(Err::<(), String>("disk".into()));
        assert_eq!(
            change_answer("c-1", "archive", Some(true), ok),
            Ok(StatusCode::NO_CONTENT)
        );
        assert_eq!(
            change_answer("c-1", "archive", Some(true), failed),
            Err(StatusCode::INTERNAL_SERVER_ERROR)
        );
        assert_eq!(
            change_answer::<String>("c-1", "tombstone", Some(true), || None),
            Err(StatusCode::SERVICE_UNAVAILABLE)
        );
        assert_eq!(
            change_answer("c-1", "tombstone", None, ok),
            Err(StatusCode::SERVICE_UNAVAILABLE)
        );
    }

    fn msg(role: TurnRole, text: &str) -> RecoveredMessage {
        RecoveredMessage {
            role,
            text: text.to_string(),
            turn: 0,
            no_think: false,
            thinking: None,
            tool_tokens: Vec::new(),
        }
    }

    fn bubble(role: &'static str, content: &str) -> HistoryMessage {
        HistoryMessage {
            role,
            content: content.to_string(),
            no_think: false,
            thinking: None,
            tool_tokens: Vec::new(),
            spans: Vec::new(),
            files: Vec::new(),
            error: None,
            parts: Vec::new(),
        }
    }

    /// **An assistant bubble carries its parts, each call answered by the
    /// next user bubble's results in order**; a bubble with no tool results
    /// after it has calls with none.
    #[test]
    fn an_assistant_bubble_carries_its_answered_parts() {
        let call = "<tool_call>\n<function=datetime>\n</function>\n</tool_call>";
        let mut results = bubble("user", "<tool_response>\n{\"now\": 1}\n</tool_response>\n");
        results.tool_tokens = vec![5];
        let mut messages = vec![
            bubble("assistant", call),
            results,
            bubble("assistant", call),
        ];
        attach_parts(&mut messages);
        let first = serde_json::to_value(&messages[0].parts).unwrap();
        assert_eq!(first[0]["kind"], "call");
        assert_eq!(first[0]["result"], serde_json::json!({"now": 1}));
        assert_eq!(first[0]["tokens"], 5);
        let last = serde_json::to_value(&messages[2].parts).unwrap();
        assert!(last[0].get("result").is_none(), "{last}");
        assert!(messages[1].parts.is_empty(), "a user bubble has none");
    }

    /// **A failed turn's error goes on its last assistant bubble** — where its
    /// reply stopped — and nowhere else; a turn with none leaves its bubbles
    /// alone.
    #[test]
    fn a_turn_error_lands_on_the_last_assistant_bubble() {
        let mut turn = vec![
            bubble("assistant", "<tool_call>{}</tool_call>"),
            bubble("user", "<tool_response>…</tool_response>"),
            bubble("assistant", "<think>\ncut off mid-thought"),
        ];
        attach_turn_error(&mut turn, Some("short by 117440512 B".to_string()));
        let errors: Vec<Option<&str>> = turn.iter().map(|m| m.error.as_deref()).collect();
        assert_eq!(errors, [None, None, Some("short by 117440512 B")]);

        let mut ok = vec![bubble("assistant", "an answer")];
        attach_turn_error(&mut ok, None);
        assert_eq!(ok[0].error, None);
    }

    fn rows() -> Vec<ConvEntry> {
        (0..12)
            .map(|i| ConvEntry {
                id: format!("c-{i:02}"),
                label: format!("a conversation about the moon, number {i:02}"),
                turn_count: i,
                archived: false,
                updated_ms: 100 + i as u64,
            })
            .collect()
    }

    /// The listing's exact bytes for an Admin: every row, in order.
    fn listed() -> Vec<u8> {
        let rows: Vec<String> = (0..12)
            .map(|i| {
                format!(
                    "{{\"id\":\"c-{i:02}\",\"label\":\"a conversation about the moon, number \
                     {i:02}\",\"turn_count\":{i},\"archived\":false,\"updated_ms\":{}}}",
                    100 + i
                )
            })
            .collect();
        format!("{{\"conversations\":[{}]}}", rows.join(",")).into_bytes()
    }

    async fn body(res: Response) -> Vec<u8> {
        axum::body::to_bytes(res.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec()
    }

    /// **The list goes out gzipped to a client that takes it**, never
    /// cached, inflating to the exact listing — and as those bytes to one that
    /// does not; a viewer is shown only what they may open.
    #[tokio::test]
    async fn the_list_is_compressed_and_never_cached() {
        use std::io::Read;

        use axum::http::{header, HeaderValue};
        use flate2::read::GzDecoder;

        let want = listed();
        assert!(want.len() >= 860, "{}", want.len());
        let mut gzip = HeaderMap::new();
        gzip.insert(header::ACCEPT_ENCODING, HeaderValue::from_static("gzip"));
        let res = list_response(rows(), &Viewer::Admin, &gzip);
        assert_eq!(res.headers()[header::CONTENT_ENCODING], "gzip");
        assert_eq!(res.headers()[header::CACHE_CONTROL], "no-store");
        assert_eq!(res.headers()[header::VARY], "accept-encoding");
        let mut inflated = Vec::new();
        GzDecoder::new(&body(res).await[..])
            .read_to_end(&mut inflated)
            .unwrap();
        assert_eq!(inflated, want);

        let plain = list_response(rows(), &Viewer::Admin, &HeaderMap::new());
        assert!(plain.headers().get(header::CONTENT_ENCODING).is_none());
        assert_eq!(body(plain).await, want);

        let none = list_response(rows(), &Viewer::Nobody, &HeaderMap::new());
        assert_eq!(body(none).await, b"{\"conversations\":[]}");
    }

    /// The reply's sealed rounds go, and the count says how many of them were
    /// assistant turns — one projection record each.
    #[test]
    fn a_live_reply_is_cut_back_to_what_preceded_it() {
        let mut history = vec![
            msg(TurnRole::User, "earlier question"),
            msg(TurnRole::Assistant, "earlier answer"),
            msg(TurnRole::User, "the live question"),
            msg(TurnRole::Assistant, "round one: a tool call"),
            msg(TurnRole::User, "round one's results"),
            msg(TurnRole::Assistant, "round two: a tool call"),
        ];
        assert_eq!(cut_reply(&mut history, 2), 2);
        let left: Vec<&str> = history.iter().map(|m| m.text.as_str()).collect();
        assert_eq!(left, ["earlier question", "earlier answer"]);
    }

    /// A reply that has sealed nothing yet cuts nothing, and a stale count past
    /// the end is harmless.
    #[test]
    fn a_reply_that_sealed_nothing_cuts_nothing() {
        let mut history = vec![msg(TurnRole::User, "q"), msg(TurnRole::Assistant, "a")];
        assert_eq!(cut_reply(&mut history, 2), 0);
        assert_eq!(cut_reply(&mut history, 9), 0);
        assert_eq!(history.len(), 2);
    }
}
