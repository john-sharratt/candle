use std::pin::Pin;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Json, Response,
    },
};
use futures::{Stream, StreamExt};

use candle_conversation::projection::DecodePriority;
use candle_conversation::{
    FinishReason, OptionalState, SelectionState, NO_THINK_SELECTOR, TOOL_ROUND_SELECTOR,
};
use host::access::role;

use super::chat_frames::{call_id, finish_reason, Framer, Framing};
use super::chat_shape::shape_of;
use super::CONVERSATION_HEADER;
use crate::access;
use crate::idle_delete;
use crate::images;
use crate::mcp::caller::Caller;
use crate::mcp::ownership;
use crate::openai_tools::{self, wire_function};
use crate::passthrough::{Call, PASSTHROUGH_MODEL};
use crate::reasoning_split;
use crate::session::{StreamItem, ZendSession, LEFT_STATUS};
use crate::types::{
    AssistantMessage, ChatCompletion, ChatCompletionRequest, CompletionChoice, RequestTools,
    ResponseToolCall, Role, ToolMode, Usage,
};

/// The `optional_group` selector that gates the whole tool block in the dialogue
/// section-tree (its `id:` in `projection.yaml`). Set to `present`/`absent` from
/// the tools dial so a no-tools turn omits the block entirely.
const TOOLS_ENABLED_SELECTOR: &str = "tools_enabled";

/// The persona selector and its frame for a turn with no tools
/// (`projection.yaml`).
const PERSONA_SELECTOR: &str = "persona";
const PERSONA_NO_TOOLS: &str = "assistant_no_tools";

/// The reasoning-stance selector and its options (`projection.yaml`): `off`
/// for a turn that does not think, `tools` and `no_tools` for one that does.
const REASONING_STANCE_SELECTOR: &str = "reasoning_stance";
const STANCE_OFF: &str = "off";
const STANCE_TOOLS: &str = "tools";
const STANCE_NO_TOOLS: &str = "no_tools";

/// Map the composer's tools dial onto the prompt: the tool block
/// (`tools_enabled`) present for every mode that offers tools, absent for
/// `None` — and for `None`, the persona and the reasoning stance that never
/// mention a tool. Applied after [`dial_selection`], whose thinking-off stance
/// it keeps.
///
/// Public so a harness driving the session directly projects the same tool
/// prompt the HTTP API does.
pub fn apply_tools_dial(selection: &mut SelectionState, tools_mode: ToolMode) {
    if !matches!(tools_mode, ToolMode::None) {
        selection.set_optional(TOOLS_ENABLED_SELECTOR, OptionalState::Present);
        return;
    }
    selection.set_optional(TOOLS_ENABLED_SELECTOR, OptionalState::Absent);
    selection.select(PERSONA_SELECTOR, PERSONA_NO_TOOLS);
    if selection.get(REASONING_STANCE_SELECTOR) != Some(STANCE_OFF) {
        selection.select(REASONING_STANCE_SELECTOR, STANCE_NO_TOOLS);
    }
}

/// The selection for a tool round — a turn whose user message is the results
/// of the calls the turn before it made: the reply's own selection, marked as
/// a tool round ([`TOOL_ROUND_SELECTOR`]) so the layers that declare
/// `in_tool_rounds: false` sit it out.
///
/// The repo_map layer's turns are why it does: each is a request — "Summarize
/// the root folder of this project in one or two complete sentences" — and a
/// round's last user turn is a tool response, so the model looks back for the
/// question it is answering. A chat that had fetched a crate's docs to list
/// its modules described the workspace instead, two runs of two.
pub fn tool_round_selection(selection: &SelectionState) -> SelectionState {
    let mut round = selection.clone();
    round.set_optional(TOOL_ROUND_SELECTOR, OptionalState::Present);
    round
}

/// `POST /v1/chat/completions`
pub async fn completions(
    State(session): State<Arc<ZendSession>>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let model = req.model.clone().unwrap_or_else(|| "zen-code".into());
    let id = format!("chatcmpl-{}", unix_ms());
    let created = unix_secs();

    let n_messages = req.messages.len();
    let last_preview: String = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == Role::User)
        .map(|m| m.content.chars().take(80).collect())
        .unwrap_or_default();

    tracing::debug!(
        model,
        stream = req.stream,
        messages = n_messages,
        "chat request  \"{}{}\"",
        last_preview,
        if last_preview.len() == 80 { "…" } else { "" },
    );

    // An image url that names nothing this daemon reads is the request's
    // fault, refused before a turn starts.
    let last_images = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == Role::User)
        .map_or(&[][..], |m| &m.images[..]);
    let sources = match images::parse_all(last_images) {
        Ok(sources) => sources,
        Err(why) => return invalid_image(&why),
    };
    // A file sent is the sender's; an image named by id must be theirs.
    if !sources.is_empty() {
        let Some(caller) = Caller::of(&headers, session.roles()) else {
            return invalid_image("an image is sent by a person signed in");
        };
        let Some(substrate) = session.shared_substrate() else {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        };
        let claimed =
            tokio::task::spawn_blocking(move || images::claim(&substrate, &sources, &caller)).await;
        match claimed {
            Ok(Ok(())) => {}
            Ok(Err(why)) => return invalid_image(&why),
            Err(e) => return invalid_image(&format!("settling the images panicked: {e}")),
        }
    }

    let max_tokens = req.max_tokens.map(|n| n as usize);
    let band = match band_of(req.priority.as_deref()) {
        Ok(band) => band,
        Err(why) => return invalid_request("priority", &why),
    };
    if let Some(Err(why)) = req.delete_after_idle_min.map(idle_delete::allowed) {
        return invalid_request("delete_after_idle_min", &why);
    }
    let delete_after_idle_min = req.delete_after_idle_min;
    let conv_id = req.conv_id;
    let experience = req.experience;
    let anchors = req.anchors;
    let force_hires = req.force_high_resolution;
    let assistant_prefill = req.assistant_prefill;
    let lossless_kv = req.lossless_kv;
    // What the request fixes about the turn: its answer's schema and its
    // knowledge base. A schema's answer does not think.
    let shape = match shape_of(
        req.response_format,
        req.knowledge_base,
        req.think,
        assistant_prefill.is_some(),
    ) {
        Ok(shape) => shape,
        Err(why) => return invalid_request("response_format", &why),
    };
    let think = match shape.answer {
        Some(_) => Some(false),
        None => req.think,
    };
    // Composer "tools" dial — which slice of the catalog this conversation
    // projects, and whether its file tools change the disk. Resolved against
    // the caller's role (`crate::access`): absent is the role's default, and a
    // mode above the role runs as Restricted.
    let role = role(&headers, session.roles());
    let tools_mode = access::effective_mode(role, req.tools.as_ref().and_then(RequestTools::mode));
    // A client that runs its own tools sends their definitions instead.
    let client_tools = match req.tools {
        Some(RequestTools::Functions(tools)) => tools,
        _ => Vec::new(),
    };
    // Which identity this conversation speaks as. Absent → the conversation's
    // stored identity, else the `mind.yaml` default (resolved in the session).
    let identity = req.identity;
    // The composer dials drive the dialogue layer's section-tree selectors — the
    // projection emits the matching thinking-effort / response-length directive
    // sections (and the `/no_think` node) on this and every subsequent turn until
    // the dials change.
    let effort = req.effort.unwrap_or(DEFAULT_EFFORT);
    let mut selection = dial_selection(Some(effort), req.verbosity, think);
    // Gate the WHOLE tool block (overview, `<tools>`, catalog + glue, `</tools>`)
    // on the tools dial via the `tools_enabled` optional_group: `None` omits the
    // entire block (markers included), the other modes show it. Which *members*
    // appear under Restricted vs Comprehensive is still the mode_builders' job.
    apply_tools_dial(&mut selection, tools_mode);
    // The retrieval dials: how much of the memory the turn is shown, whether
    // it opens on its seeds, and when it re-selects.
    req.dials.apply(&mut selection);
    let messages = req.messages;
    // `passthrough` runs the client's own context as-is — see
    // `crate::passthrough`; every other model name runs the daemon's projection.
    // A passthrough client reads the reply's reasoning from `reasoning_content`
    // (the daemon's own UI renders the `<think>` block from the text itself)
    // and, when it sent tools — it runs them natively — the model's calls from
    // `tool_calls`. A client that describes its tools in its own prompt sends
    // none, and gets the reply as text to parse itself.
    let passthrough = model == PASSTHROUGH_MODEL;
    // The passthrough runs the client's transcript as text; an image in it
    // would be dropped, and a reply that never saw it read as one that had.
    if passthrough && messages.iter().any(|m| !m.images.is_empty()) {
        return invalid_image("the passthrough model reads text only; send images to zen-code");
    }
    // The passthrough runs the client's own context: there is no knowledge
    // base to pin, and its reply is the client's to parse.
    if passthrough && (shape.answer.is_some() || shape.knowledge_base.is_some()) {
        return invalid_request(
            "response_format",
            "the passthrough model runs the client's own context; send response_format and knowledge_base to zen-code",
        );
    }
    let framing = Framing {
        split_reasoning: passthrough,
        tools: (passthrough && !client_tools.is_empty())
            .then(|| openai_tools::specs(&client_tools)),
        // The GUI names its conversation in a header, and reads the reply as
        // its parts (`crate::parts`).
        parts: !passthrough && headers.contains_key(CONVERSATION_HEADER),
    };
    let token_stream = if passthrough {
        session
            .submit_passthrough(
                messages,
                client_tools,
                Call {
                    max_tokens,
                    band,
                    thinks: think != Some(false),
                    keeps: req.keep != Some(false),
                },
            )
            .await
    } else {
        // **Every conversation names itself, and there is no shared fallback.**
        //
        // A missing id used to mean "the `default` conversation", which is not a
        // conversation but a bucket: unrelated dialogue from unrelated clients
        // accumulated on one timeline, so its recurrent state and its K/V
        // described a history no single caller had had. Absence is a caller bug,
        // and the only honest answer to it is to refuse the turn rather than
        // silently file it somewhere.
        //
        // Checked here rather than on the request type because `passthrough`
        // above genuinely has no conversation — it runs the client's own context
        // and never reaches the substrate — so the id is required by the path
        // that uses it, not by the wire format.
        let Some(conv_id) = conv_id.filter(|id| !id.trim().is_empty()) else {
            return missing_conv_id();
        };
        // A worker `/mcp` started takes turns from its owner alone; to anyone
        // else it is not there (`crate::mcp::ownership`).
        if !ownership::may_open(&conv_id, &headers, session.roles()) {
            return ownership::not_found();
        }
        if session.is_archived(&conv_id) {
            return archived();
        }
        if session.is_deleted(&conv_id) {
            return deleted();
        }
        if let Some(minutes) = delete_after_idle_min {
            if let Some(Err(e)) = session.delete_after_idle(&conv_id, minutes) {
                tracing::warn!(conv_id = %conv_id, "when to delete it was not recorded: {e}");
            }
        }
        if let Some(ask) = &experience {
            if let Err(why) = session.record_experience(&conv_id, ask) {
                return invalid_request("experience", &why);
            }
        }
        if let Some(anchors) = anchors {
            if let Err(e) = session.read_anchors(&conv_id, anchors) {
                return invalid_request("anchors", &format!("{e:#}"));
            }
        }
        // The turn's operations tools read the cluster as whoever sent it
        // (`docs/zen_tool_reach.md` §4.1).
        session.mcp().ops().note_dialogue_person(
            &conv_id,
            Caller::of(&headers, session.roles()).map(|c| c.person),
        );
        session
            .submit_shaped(
                messages,
                max_tokens,
                conv_id,
                force_hires,
                assistant_prefill,
                lossless_kv,
                tools_mode,
                identity,
                selection,
                shape,
            )
            .await
    };
    if req.stream {
        let include_usage = req.stream_options.is_some_and(|o| o.include_usage);
        stream_sse(token_stream, model, id, created, framing, include_usage)
    } else {
        collect_completion(token_stream, model, id, created, framing).await
    }
}

/// `400` for a turn that named no conversation.
///
/// A status, not an in-band `⚠` message in the reply text: a streamed turn's
/// failures are reported that way because the turn did start and its `200` is
/// already sent, whereas this one is rejected before anything is submitted. The web
/// client already reads any non-200 as "no turn started" and surfaces it through
/// `onError`.
fn missing_conv_id() -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({
            "error": {
                "message": "conv_id is required: every conversation is addressed by its own \
                            id, and there is no shared default conversation to fall back on. \
                            Send a stable id per conversation.",
                "type": "invalid_request_error",
                "param": "conv_id",
                "code": "missing_conv_id",
            }
        })),
    )
        .into_response()
}

/// `410` for a turn on an archived conversation.
///
/// Archiving is one-way: the conversation's K/V and recurrent state are shed
/// and its text is kept to read, so a turn on it has nothing to continue from. Not a `409`, which the gateway
/// reads as another member holding the key and answers as worth asking again.
fn archived() -> Response {
    gone(
        "conversation_archived",
        "this conversation is archived: it can be read and takes no more turns. Start another \
         under a new conv_id.",
    )
}

/// `410` for a turn on a deleted conversation, whose id is never used again: a
/// turn on it would be dropped unanswered.
fn deleted() -> Response {
    gone(
        "conversation_deleted",
        "this conversation is deleted. Start another under a new conv_id.",
    )
}

fn gone(code: &str, message: &str) -> Response {
    (
        StatusCode::GONE,
        Json(serde_json::json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": "conv_id",
                "code": code,
            }
        })),
    )
        .into_response()
}

/// The band a passthrough turn's `priority` names: `urgent` when absent, a
/// person waiting; anything but a band's name is refused.
fn band_of(priority: Option<&str>) -> Result<DecodePriority, String> {
    match priority {
        None => Ok(DecodePriority::Urgent),
        Some(name) => DecodePriority::parse(name)
            .ok_or_else(|| format!("`priority` is low, normal, high or urgent, not `{name}`")),
    }
}

/// `400` for a request whose `param` asks for what this turn cannot be.
fn invalid_request(param: &str, why: &str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({
            "error": {
                "message": why,
                "type": "invalid_request_error",
                "param": param,
                "code": "invalid_request",
            }
        })),
    )
        .into_response()
}

/// `400` for an image part whose url names nothing this daemon reads.
fn invalid_image(why: &str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({
            "error": {
                "message": why,
                "type": "invalid_request_error",
                "param": "messages",
                "code": "invalid_image",
            }
        })),
    )
        .into_response()
}

/// `500` for a collected turn the engine failed part way.
///
/// A body-reading client has the status and nothing else to go on, so a turn
/// that failed is not a `200`: one that was had a client — a load test, a
/// gateway counting answers, an agent framework — read a turn that produced
/// nothing as one that succeeded. What the turn wrote before it stopped rides
/// along as `partial_content`. A streamed turn has already sent its `200` by
/// the time anything fails, and says so in-band instead.
fn turn_failed(message: &str, partial: &str) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(serde_json::json!({
            "error": {
                "message": message,
                "type": "server_error",
                "code": "turn_failed",
            },
            "partial_content": partial,
        })),
    )
        .into_response()
}

/// A turn's reply as the session streams it.
type TokenStream = Pin<Box<dyn Stream<Item = anyhow::Result<StreamItem>> + Send + 'static>>;

/// The `thinking_effort` option each effort level selects, in level order.
pub const EFFORT_OPTIONS: [&str; 5] = ["off", "quick", "balanced", "deep", "exhaustive"];

/// The effort level a chat request that names none thinks at: `deep`. A request
/// with `think` off does not think, whatever its level.
const DEFAULT_EFFORT: u8 = 3;

/// The `response_length` option each verbosity level selects, in level order.
pub const RESPONSE_LENGTH_OPTIONS: [&str; 5] =
    ["terse", "concise", "standard", "detailed", "comprehensive"];

/// Map the composer dials to the dialogue section-tree selection.  Only the
/// dials the request actually carries are set; any omitted selector falls back
/// to the schema's authored default (so a new conversation defaults naturally).
///
/// - `effort` 0..4  → `thinking_effort` = off / quick / balanced / deep / exhaustive
/// - `verbosity` 0..4 → `response_length` = terse / concise / standard / detailed / comprehensive
/// - `no_think` = present (suppress) when `effort == 0` or `think == false`, else absent
///
/// Public so a harness driving the session directly selects exactly what the
/// HTTP API would for the same dials, rather than restating the mapping.
///
/// [`EFFORT_OPTIONS`] and [`RESPONSE_LENGTH_OPTIONS`] are the dial's option ids
/// in level order, so a stored id can be read back as the level that chose it.
pub fn dial_selection(
    effort: Option<u8>,
    verbosity: Option<u8>,
    think: Option<bool>,
) -> SelectionState {
    let mut sel = SelectionState::new();
    // A thinking-off turn — effort 0, or the `think` toggle explicitly off —
    // must carry BOTH halves of the same decision. The steering has to match the
    // `no_think` node: force `thinking_effort = off` so it resolves to
    // `ThinkMode::Off`, whose tree closes the block immediately. Otherwise a
    // non-zero effort dial drives a steered `<think>` block while the prompt
    // simultaneously tells the model to suppress it, and the two disagree about
    // whether the turn reasons at all.
    let off = think == Some(false) || effort == Some(0);
    if off {
        // Only meaningful when the turn actually carries a dial; a bare
        // `think: false` with no effort still wants the block suppressed.
        if effort.is_some() || think.is_some() {
            sel.select("thinking_effort", "off");
        }
    } else if let Some(e) = effort {
        sel.select(
            "thinking_effort",
            *EFFORT_OPTIONS.get(e as usize).unwrap_or(&"exhaustive"),
        );
    }
    if let Some(v) = verbosity {
        sel.select(
            "response_length",
            *RESPONSE_LENGTH_OPTIONS
                .get(v as usize)
                .unwrap_or(&"comprehensive"),
        );
    }
    if effort.is_some() || think.is_some() {
        // `no_think` present (the /no_think prefix) ⇔ thinking off. The
        // `reasoning_stance` (its `<think>`-block guidance) is the inverse —
        // shown only when the model will actually think — so a /no_think turn
        // never sees instructions on how to use a block it won't open. Both ids
        // match the section-tree nodes in `projection.yaml`.
        sel.set_optional(
            NO_THINK_SELECTOR,
            if off {
                OptionalState::Present
            } else {
                OptionalState::Absent
            },
        );
        sel.select(
            REASONING_STANCE_SELECTOR,
            if off { STANCE_OFF } else { STANCE_TOOLS },
        );
    }
    sel
}

// ── Streaming path ────────────────────────────────────────────────────────────

/// A dialogue reply already in flight, framed for a client that reconnected to
/// it — the same frames the request that started it receives, from its first
/// item. Only the daemon's own dialogue is recorded live, so the framing is its
/// framing: reasoning inline, no client tools.
pub(crate) fn follow_sse(token_stream: TokenStream) -> Response {
    let framing = Framing {
        split_reasoning: false,
        tools: None,
        parts: true,
    };
    let id = format!("chatcmpl-{}", unix_ms());
    stream_sse(
        token_stream,
        "zen-code".to_string(),
        id,
        unix_secs(),
        framing,
        false,
    )
}

fn stream_sse(
    token_stream: TokenStream,
    model: String,
    id: String,
    created: u64,
    framing: Framing,
    include_usage: bool,
) -> Response {
    // Turns each token into its frames — see `chat_frames`.
    let framer = Arc::new(Framer::new(id, model, created, framing));
    let tokens = Arc::clone(&framer);
    let content_events = token_stream
        .map(move |result| match result {
            // In band, as the engine's own failures are: an `Err` handed to the
            // SSE body aborts the response, so the client saw its connection
            // drop with no reason and no `[DONE]`.
            Err(e) => vec![Ok(turn_error_event(&format!("{e:#}")))],

            Ok(StreamItem::Status(msg)) => {
                let data = serde_json::json!({ "text": msg }).to_string();
                vec![Ok(Event::default().event("status").data(data))]
            }

            Ok(StreamItem::Projection(event)) => vec![serde_json::to_string(&event)
                .map_err(|e| anyhow::anyhow!(e))
                .map(|data| Event::default().event("projection").data(data))],

            // A running program's line is for a worker's watchers, not the
            // tool cards, which know `running` and `done`.
            Ok(StreamItem::Tool(status)) if status.phase == "progress" => Vec::new(),
            // The GUI's calls run and answer by their ids.
            Ok(StreamItem::Tool(status)) if tokens.in_parts() => {
                tokens.tool(status.phase, &status.results, &status.tokens)
            }
            Ok(StreamItem::Tool(status)) => vec![serde_json::to_string(&status)
                .map_err(|e| anyhow::anyhow!(e))
                .map(|data| Event::default().event("tool").data(data))],

            Ok(StreamItem::Prefill { done, total }) => {
                let data = serde_json::json!({ "done": done, "total": total }).to_string();
                vec![Ok(Event::default().event("prefill").data(data))]
            }

            Ok(StreamItem::Think { tokens: n, .. }) if tokens.in_parts() => tokens.think(n),
            Ok(StreamItem::Think { tokens, done }) => {
                let data = serde_json::json!({ "tokens": tokens, "done": done }).to_string();
                vec![Ok(Event::default().event("think").data(data))]
            }

            Ok(StreamItem::Token(text)) => tokens.token(text),

            Ok(StreamItem::TurnEnd { usage, finish, .. }) => {
                tokens.turn_end(usage, finish);
                tokens.end_turn()
            }

            Ok(StreamItem::Error(message)) => vec![Ok(turn_error_event(&message))],

            // The closing turn's own text says what it could not do.
            Ok(StreamItem::Closing(_)) => Vec::new(),
            // Only a worker's turn hands itself on, and a worker reads its
            // turn in process.
            Ok(StreamItem::Handed { .. }) => Vec::new(),
            // The member left under the turn: the page is told, and follows
            // the conversation, whose reply resumes on another member.
            Ok(StreamItem::Left) => {
                let data = serde_json::json!({ "text": LEFT_STATUS }).to_string();
                vec![Ok(Event::default().event("status").data(data))]
            }
        })
        .flat_map(futures::stream::iter);

    // After the last token: whatever the framer still holds, the stop frame —
    // whose `finish_reason` is known only now — and the `[DONE]` sentinel.
    let tail = futures::stream::once(async move {
        let mut events = framer.flush();
        events.push(framer.stop());
        // OpenAI's usage chunk comes after the stop frame, and only when the
        // client asked — a client that did not may not expect a chunk with no
        // choices.
        if include_usage {
            events.extend(framer.usage_chunk());
        }
        tracing::debug!("stream complete");
        events.push(Ok(Event::default().data("[DONE]")));
        futures::stream::iter(events)
    })
    .flatten();

    Sse::new(content_events.chain(tail))
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// The `turn_error` event a failed turn reports, with its message.
fn turn_error_event(message: &str) -> Event {
    let data = serde_json::json!({ "message": message }).to_string();
    Event::default().event("turn_error").data(data)
}

// ── Non-streaming path ────────────────────────────────────────────────────────

async fn collect_completion(
    mut token_stream: TokenStream,
    model: String,
    id: String,
    created: u64,
    framing: Framing,
) -> Response {
    let mut full = String::new();
    let mut tokens = 0usize;
    let mut usage: Option<Usage> = None;
    let mut finish = FinishReason::Stop;
    let mut failed: Option<String> = None;
    while let Some(result) = token_stream.next().await {
        match result {
            Ok(StreamItem::Token(chunk)) => {
                tokens += 1;
                full.push_str(&chunk);
            }
            Ok(StreamItem::Status(_)) => {} // status events are display-only
            Ok(StreamItem::Projection(_)) => {} // timeline-only; not in the collected body
            Ok(StreamItem::Tool(_)) => {}   // tool lifecycle; display-only, not in the body
            Ok(StreamItem::Prefill { .. }) => {} // prefill progress; display-only
            Ok(StreamItem::Think { .. }) => {} // reasoning progress; display-only
            Ok(StreamItem::Closing(_)) => {} // the closing turn's text says it
            Ok(StreamItem::Handed { .. }) => {} // only a worker's turn, read in process
            // A collected reply cannot follow the resumed one: it is told where
            // the answer went.
            Ok(StreamItem::Left) => {
                failed.get_or_insert(LEFT_STATUS.to_string());
            }
            Ok(StreamItem::Error(message)) => {
                failed.get_or_insert(message);
            }
            Ok(StreamItem::TurnEnd {
                usage: turn,
                finish: ended,
                last,
            }) => {
                usage = Some(usage.map_or(turn, |before| before.then(turn)));
                finish = ended;
                // The answer is whole: the client has it while the turn seals,
                // commits and drafts its journal (1.2–1.5 s on BlackWorld).
                if last {
                    break;
                }
            }
            Err(e) => {
                failed.get_or_insert(format!("{e:#}"));
            }
        }
    }
    tracing::debug!(tokens, "non-stream complete");
    if let Some(message) = failed {
        return turn_failed(&message, &full);
    }
    let (reasoning_content, answer) = if framing.split_reasoning {
        let piece = reasoning_split::split(&full);
        (
            (!piece.reasoning.is_empty()).then_some(piece.reasoning),
            piece.content,
        )
    } else {
        (None, full)
    };
    let (prose, calls) = match &framing.tools {
        Some(specs) => openai_tools::split_calls(&answer, specs),
        None => (answer, Vec::new()),
    };
    let tool_calls: Option<Vec<ResponseToolCall>> = (!calls.is_empty()).then(|| {
        calls
            .iter()
            .enumerate()
            .map(|(i, call)| ResponseToolCall {
                id: call_id(&id, i as u32),
                kind: "function",
                function: wire_function(call),
            })
            .collect()
    });
    let finish_reason = finish_reason(tool_calls.is_some(), finish);
    let content = match tool_calls {
        Some(_) => prose.trim().to_string(),
        None => prose,
    };
    Json(ChatCompletion {
        id,
        object: "chat.completion",
        created,
        model,
        choices: vec![CompletionChoice {
            index: 0,
            message: AssistantMessage {
                role: "assistant",
                content,
                reasoning_content,
                tool_calls,
            },
            finish_reason,
        }],
        usage: usage.unwrap_or_default(),
    })
    .into_response()
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

#[cfg(test)]
mod collect_tests {
    use super::*;

    use axum::body::to_bytes;

    fn framing() -> Framing {
        Framing {
            split_reasoning: false,
            tools: None,
            parts: false,
        }
    }

    async fn collect(items: Vec<StreamItem>) -> (StatusCode, serde_json::Value) {
        let stream: TokenStream = Box::pin(futures::stream::iter(items.into_iter().map(Ok)));
        let res = collect_completion(stream, "zen-code".into(), "id-1".into(), 7, framing()).await;
        let status = res.status();
        let body = to_bytes(res.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&body).unwrap())
    }

    /// **A turn on a deleted conversation is a `410`** that says so, for the
    /// caller to go on under another id.
    #[tokio::test]
    async fn a_deleted_conversation_is_gone() {
        let res = deleted();
        assert_eq!(res.status(), StatusCode::GONE);
        let body = to_bytes(res.into_body(), usize::MAX).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["code"], "conversation_deleted");
        assert_eq!(body["error"]["param"], "conv_id");
    }

    /// **A turn on an archived conversation is a `410`** that names the reason,
    /// not a failure part way through a turn.
    #[tokio::test]
    async fn an_archived_conversation_is_gone() {
        let res = archived();
        assert_eq!(res.status(), StatusCode::GONE);
        let body = to_bytes(res.into_body(), usize::MAX).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["code"], "conversation_archived");
        assert_eq!(body["error"]["param"], "conv_id");
    }

    /// **A collected turn the engine failed is a `500`**, its message the
    /// error's and what it wrote first kept as `partial_content` — never a
    /// `200` whose reply is the error text.
    #[tokio::test]
    async fn a_failed_turn_is_a_server_error() {
        let (status, body) = collect(vec![
            StreamItem::Token("Half an ".into()),
            StreamItem::Token("answer".into()),
            StreamItem::Error("the pool did not answer".into()),
            StreamItem::Error("a later failure".into()),
        ])
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            body,
            serde_json::json!({
                "error": {
                    "message": "the pool did not answer",
                    "type": "server_error",
                    "code": "turn_failed",
                },
                "partial_content": "Half an answer",
            })
        );
    }

    /// A stream that ended in an error is a failed turn too, not a `200`
    /// carrying whatever came before it.
    #[tokio::test]
    async fn a_stream_error_is_a_server_error() {
        let items: Vec<anyhow::Result<StreamItem>> = vec![
            Ok(StreamItem::Token("Half".into())),
            Err(anyhow::anyhow!("the turn's channel closed")),
        ];
        let stream: TokenStream = Box::pin(futures::stream::iter(items));
        let res = collect_completion(stream, "zen-code".into(), "id-1".into(), 7, framing()).await;
        assert_eq!(res.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = to_bytes(res.into_body(), usize::MAX).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["message"], "the turn's channel closed");
        assert_eq!(body["partial_content"], "Half");
    }

    /// **A streamed turn that errors says so in band and still ends with
    /// `[DONE]`.** Handed to the SSE body as an `Err`, the error aborted the
    /// response: the client saw a dropped connection, with no reason.
    #[tokio::test]
    async fn a_stream_error_is_a_turn_error_event() {
        let items: Vec<anyhow::Result<StreamItem>> =
            vec![Err(anyhow::anyhow!("the turn's channel closed"))];
        let stream: TokenStream = Box::pin(futures::stream::iter(items));
        let res = stream_sse(
            stream,
            "zen-code".into(),
            "id-1".into(),
            7,
            framing(),
            false,
        );
        assert_eq!(res.status(), StatusCode::OK);
        let body = to_bytes(res.into_body(), usize::MAX).await.unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(
            body.starts_with(
                "event: turn_error\ndata: {\"message\":\"the turn's channel closed\"}\n\n"
            ),
            "{body}"
        );
        assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    }

    /// **A collected reply is answered at its last turn's end**, not when the
    /// stream closes: what follows it is the turn's seal, commit and journal
    /// draft. The stream here never closes after it, so a collector that waited
    /// for the close would never answer. A tool round's end does not finish it.
    #[tokio::test]
    async fn the_reply_is_answered_at_its_last_turns_end() {
        let usage = |prompt, completion| Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
        };
        let items = vec![
            StreamItem::Token("<tool_call>x</tool_call>".into()),
            StreamItem::TurnEnd {
                usage: usage(100, 5),
                finish: FinishReason::Stop,
                last: false,
            },
            StreamItem::Token("{\"pick\": 3}".into()),
            StreamItem::TurnEnd {
                usage: usage(120, 7),
                finish: FinishReason::Stop,
                last: true,
            },
        ];
        let stream: TokenStream = Box::pin(
            futures::stream::iter(items.into_iter().map(Ok)).chain(futures::stream::pending()),
        );
        let res = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            collect_completion(stream, "zen-code".into(), "id-1".into(), 7, framing()),
        )
        .await
        .expect("the reply is answered without the stream closing");
        assert_eq!(res.status(), StatusCode::OK);
        let body = to_bytes(res.into_body(), usize::MAX).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            body["choices"][0]["message"]["content"],
            "<tool_call>x</tool_call>{\"pick\": 3}"
        );
        assert_eq!(
            body["usage"],
            serde_json::json!({"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132})
        );
    }

    /// A turn with no failure is the completion it always was.
    #[tokio::test]
    async fn a_finished_turn_is_its_completion() {
        let (status, body) = collect(vec![StreamItem::Token("All of it.".into())]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["message"]["content"], "All of it.");
        assert_eq!(body["object"], "chat.completion");
    }
}

#[cfg(test)]
mod dial_tests {
    use super::*;

    /// **A passthrough turn is urgent unless its caller names a lower band**;
    /// a name that is no band is refused.
    #[test]
    fn a_passthrough_turns_band_is_urgent_unless_named() {
        assert_eq!(band_of(None), Ok(DecodePriority::Urgent));
        assert_eq!(band_of(Some("low")), Ok(DecodePriority::Low));
        assert_eq!(band_of(Some("normal")), Ok(DecodePriority::Normal));
        assert_eq!(
            band_of(Some("critical")),
            Err("`priority` is low, normal, high or urgent, not `critical`".to_string())
        );
    }

    #[test]
    fn effort_zero_suppresses_thinking() {
        let sel = dial_selection(Some(0), Some(2), None);
        assert_eq!(sel.get("thinking_effort"), Some("off"));
        assert_eq!(sel.get("response_length"), Some("standard"));
        assert_eq!(
            sel.optional(NO_THINK_SELECTOR),
            Some(OptionalState::Present)
        );
        // Thinking off → the reasoning stance is off, so its <think>-block
        // guidance is not shown.
        assert_eq!(sel.get(REASONING_STANCE_SELECTOR), Some(STANCE_OFF));
    }

    #[test]
    fn think_toggle_off_forces_effort_off_despite_nonzero_dial() {
        // The bug: effort dial set (quick) but the `think` toggle off. Both the
        // steering (thinking_effort) and the /no_think glue (no_think) must agree on
        // "off" — otherwise the model gets a steered <think> block AND a /no_think
        // suppression signal and closes the block twice.
        let sel = dial_selection(Some(1), Some(2), Some(false));
        assert_eq!(
            sel.get("thinking_effort"),
            Some("off"),
            "think:false must override a non-zero effort dial to off",
        );
        assert_eq!(
            sel.optional(NO_THINK_SELECTOR),
            Some(OptionalState::Present)
        );
        assert_eq!(sel.get(REASONING_STANCE_SELECTOR), Some(STANCE_OFF));
        // The response-length dial is unaffected.
        assert_eq!(sel.get("response_length"), Some("standard"));
    }

    /// The tools dial shows the tool block for every mode that offers tools,
    /// and `None` hides it.
    #[test]
    fn tools_dial_shows_the_block_for_every_mode_that_offers_tools() {
        for (mode, want) in [
            (ToolMode::Comprehensive, OptionalState::Present),
            (ToolMode::Restricted, OptionalState::Present),
            (ToolMode::None, OptionalState::Absent),
        ] {
            let mut sel = SelectionState::new();
            apply_tools_dial(&mut sel, mode);
            assert_eq!(sel.optional(TOOLS_ENABLED_SELECTOR), Some(want), "{mode:?}");
        }
    }

    /// **A turn with no tools is shown no tool anywhere in its frame**: the
    /// no-tools persona and, when it thinks, the no-tools reasoning stance; a
    /// thinking-off turn keeps its stance off. A turn with tools keeps the
    /// schema's persona and the tools stance.
    #[test]
    fn a_turn_without_tools_gets_the_frames_that_name_none() {
        let mut thinking = dial_selection(Some(2), Some(2), Some(true));
        apply_tools_dial(&mut thinking, ToolMode::None);
        assert_eq!(thinking.get(PERSONA_SELECTOR), Some(PERSONA_NO_TOOLS));
        assert_eq!(
            thinking.get(REASONING_STANCE_SELECTOR),
            Some(STANCE_NO_TOOLS)
        );
        let mut undialled = SelectionState::new();
        apply_tools_dial(&mut undialled, ToolMode::None);
        assert_eq!(
            undialled.get(REASONING_STANCE_SELECTOR),
            Some(STANCE_NO_TOOLS)
        );
        let mut off = dial_selection(Some(0), Some(2), None);
        apply_tools_dial(&mut off, ToolMode::None);
        assert_eq!(off.get(PERSONA_SELECTOR), Some(PERSONA_NO_TOOLS));
        assert_eq!(off.get(REASONING_STANCE_SELECTOR), Some(STANCE_OFF));
        let mut tools = dial_selection(Some(2), Some(2), Some(true));
        apply_tools_dial(&mut tools, ToolMode::Restricted);
        assert_eq!(tools.get(PERSONA_SELECTOR), None);
        assert_eq!(tools.get(REASONING_STANCE_SELECTOR), Some(STANCE_TOOLS));
    }

    /// A tool round keeps everything the reply selected — the dials and the
    /// tool block — marks itself a tool round, and leaves the reply's own
    /// selection as it was for the next user turn.
    #[test]
    fn a_tool_round_is_marked_and_keeps_the_rest() {
        let mut reply = dial_selection(Some(2), Some(3), None);
        apply_tools_dial(&mut reply, ToolMode::Comprehensive);
        let round = tool_round_selection(&reply);
        assert_eq!(
            round.optional(TOOLS_ENABLED_SELECTOR),
            Some(OptionalState::Present)
        );
        assert_eq!(
            round.optional(TOOL_ROUND_SELECTOR),
            Some(OptionalState::Present),
            "a tool round is marked, so ingest layers sit it out"
        );
        assert_eq!(reply.optional(TOOL_ROUND_SELECTOR), None);
        assert_eq!(round.get("thinking_effort"), Some("balanced"));
        assert_eq!(round.get("response_length"), Some("detailed"));
    }

    #[test]
    fn mid_dials_map_to_balanced_standard_thinking_on() {
        let sel = dial_selection(Some(2), Some(2), Some(true));
        assert_eq!(sel.get("thinking_effort"), Some("balanced"));
        assert_eq!(sel.get("response_length"), Some("standard"));
        assert_eq!(sel.optional(NO_THINK_SELECTOR), Some(OptionalState::Absent));
        // Thinking on → the tools reasoning stance.
        assert_eq!(sel.get(REASONING_STANCE_SELECTOR), Some(STANCE_TOOLS));
    }

    #[test]
    fn extremes_map_to_exhaustive_comprehensive() {
        let sel = dial_selection(Some(4), Some(4), Some(true));
        assert_eq!(sel.get("thinking_effort"), Some("exhaustive"));
        assert_eq!(sel.get("response_length"), Some("comprehensive"));
    }

    /// **A request that names no effort thinks at deep**, and one whose thinking
    /// is off does not think.
    #[test]
    fn the_default_effort_is_deep_and_yields_to_think_off() {
        let sel = dial_selection(Some(DEFAULT_EFFORT), None, None);
        assert_eq!(sel.get("thinking_effort"), Some("deep"));
        assert_eq!(sel.optional(NO_THINK_SELECTOR), Some(OptionalState::Absent));
        let off = dial_selection(Some(DEFAULT_EFFORT), None, Some(false));
        assert_eq!(off.get("thinking_effort"), Some("off"));
        assert_eq!(
            off.optional(NO_THINK_SELECTOR),
            Some(OptionalState::Present)
        );
    }

    #[test]
    fn absent_dials_leave_schema_defaults() {
        let sel = dial_selection(None, None, None);
        assert_eq!(sel.get("thinking_effort"), None);
        assert_eq!(sel.get("response_length"), None);
        assert_eq!(sel.optional(NO_THINK_SELECTOR), None);
        // Unset → both fall to their schema defaults (no_think absent, the
        // tools reasoning stance — i.e. thinking on).
        assert_eq!(sel.get(REASONING_STANCE_SELECTOR), None);
    }
}
