use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::experience::ExperienceAsk;
use crate::retrieval_dials::RetrievalDials;
use crate::session::scaffold_trial::Anchors;

// ── Roles ─────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    /// A tool result sent back by a client that runs its own tools. The
    /// passthrough folds it into the next user half; the daemon's own
    /// conversations read only the latest user message.
    Tool,
}

// ── Request ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "WireMessage")]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    /// The `url` of each image part of `content`, in order: a `data:` URL, or
    /// the id `POST /v1/images` answered with.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    /// The calls an assistant message made — a client that runs its own tools.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<MessageToolCall>,
    /// The call a `tool` message answers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    /// A message that carries text alone.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

/// A message as the wire carries it: `content` a string, `null` or parts.
#[derive(Deserialize)]
struct WireMessage {
    role: Role,
    #[serde(default)]
    content: Option<Content>,
    /// A message this daemon wrote back out, its images already apart.
    #[serde(default)]
    images: Vec<String>,
    #[serde(default)]
    tool_calls: Vec<MessageToolCall>,
    #[serde(default)]
    tool_call_id: Option<String>,
}

/// An OpenAI message `content`: a string, or an array of typed parts.
#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

/// One part of an array `content`: a `text` part, or an `image_url` part.
#[derive(Deserialize)]
struct Part {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_url: Option<ImageUrl>,
}

#[derive(Deserialize)]
struct ImageUrl {
    url: String,
}

/// The text parts join in order; each image part's `url` is kept apart from
/// them, for the turn to read the image.
impl From<WireMessage> for ChatMessage {
    fn from(w: WireMessage) -> Self {
        let mut images = w.images;
        let content = match w.content {
            None => String::new(),
            Some(Content::Text(text)) => text,
            Some(Content::Parts(parts)) => {
                let mut texts = Vec::new();
                for p in parts {
                    if let Some(t) = p.text {
                        texts.push(t);
                    }
                    if let Some(i) = p.image_url {
                        images.push(i.url);
                    }
                }
                texts.join("\n\n")
            }
        };
        Self {
            role: w.role,
            content,
            images,
            tool_calls: w.tool_calls,
            tool_call_id: w.tool_call_id,
        }
    }
}

/// One entry of an assistant message's `tool_calls`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageToolCall {
    #[serde(default)]
    pub id: String,
    pub function: FunctionCall,
}

/// A call's function and arguments. OpenAI sends `arguments` as the object
/// serialized to a string; a client that sends the object itself is read too.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

/// OpenAI-compatible `POST /v1/chat/completions` request body.
#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    /// `true` → SSE stream (default); `false` → single JSON response.
    #[serde(default)]
    pub stream: bool,
    #[allow(dead_code)]
    pub max_tokens: Option<u32>,
    #[allow(dead_code)]
    pub temperature: Option<f32>,
    #[allow(dead_code)]
    pub top_p: Option<f32>,
    /// Stable identifier for the conversation tab — **required** for every
    /// model but `passthrough`, which carries the client's own context and
    /// never reaches the substrate. A request that omits it (or sends it blank)
    /// is refused with `400 missing_conv_id`; there is no default conversation
    /// for unaddressed turns to accumulate on.
    #[serde(default)]
    pub conv_id: Option<String>,
    /// Capture aid (zend-only): name of a section collection (e.g. `"tools"`)
    /// to force to full resolution for this conversation — projection and
    /// reprojection stop filtering it, so all its sections stay materialised.
    /// Used to build tool-invocation training data; absent in normal use.
    #[serde(default)]
    pub force_high_resolution: Option<String>,
    /// Capture aid (zend-only): text to prefill as the start of the assistant's
    /// response (e.g. `"<tool_call>"`), forcing the decode to continue from it.
    /// Used to capture clean tool-call exemplars regardless of whether the model
    /// would otherwise refuse, narrate, or fabricate a result; absent in normal use.
    #[serde(default)]
    pub assistant_prefill: Option<String>,
    /// Capture aid (zend-only): when true, this conversation's turns are sealed
    /// **without** KV quantization — K/V persist in native R16/F16 (lossless), so
    /// the provenance work has full-resolution keys. Absent/false in normal use.
    #[serde(default)]
    pub lossless_kv: bool,
    /// Composer "thinking effort" dial (0..=4). `0` (and `think: false`) route to
    /// the `/no_think` dialect prefix; `1..=4` select the reasoning-depth
    /// directive section. Absent → server default. Consumed by the projection
    /// request in the chat path.
    #[allow(dead_code)]
    pub effort: Option<u8>,
    /// Composer "answer length" dial (0..=4). Selects the answer-length
    /// directive section. Absent → server default.
    #[allow(dead_code)]
    pub verbosity: Option<u8>,
    /// Explicit thinking on/off. `false` routes to `/no_think`. Absent → on
    /// unless `effort == 0`.
    #[allow(dead_code)]
    pub think: Option<bool>,
    /// Either the composer "tools" dial or an OpenAI `tools` array — see
    /// [`RequestTools`].
    #[serde(default)]
    pub tools: Option<RequestTools>,
    /// Which identity this conversation speaks as — a sub-folder of
    /// `identities/` (e.g. `"keeper"`). Selects the anchor + facets the system
    /// prompt scopes to. Absent → the conversation's stored identity, else the
    /// `mind.yaml` default. Persisted on the conversation the first time it is
    /// set, so later turns need not repeat it.
    #[serde(default)]
    pub identity: Option<String>,
    /// OpenAI stream options. `include_usage` asks for a last chunk carrying
    /// the reply's token counts — Cline sends it, and its context meter reads
    /// nothing else.
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// The turn's retrieval dials — `provenance`, or `projection`, `seed` and
    /// `reprojection` — balanced provenance where none is named
    /// ([`RetrievalDials`]).
    #[serde(flatten)]
    pub dials: RetrievalDials,
    /// OpenAI `response_format`. `json_schema` holds the answer to one JSON
    /// object of the schema's fields — a stencil from its first token to the
    /// turn's end, thinking off — and `text`, like absence, leaves it free.
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    /// The band a `passthrough` turn decodes in — `low`, `normal`, `high` or
    /// `urgent` (`DecodePriority`). Absent is `urgent`, a person waiting; a
    /// caller may name a lower band for work nobody waits on, as the gateway's
    /// deception does for an attacker's agent (`docs/gateway_deception.md`
    /// §10). No band is above `urgent`, so naming
    /// one never raises a turn.
    #[serde(default)]
    pub priority: Option<String>,
    /// The knowledge base this turn places: these files, by workspace path,
    /// whole, and nothing else — pinned, so no scan of the corpus chooses it
    /// (`docs/placed_section_layout.md` §3.2). Listed from the range's front
    /// to its top: where the index has not read them, the last sits beside
    /// the question. Absent, provenance chooses.
    #[serde(default)]
    pub knowledge_base: Option<Vec<String>>,
    /// Delete this conversation once it has had no turn for this many minutes
    /// (`crate::idle_delete`): for a program whose conversations nobody comes
    /// back to. Recorded on the conversation, so later turns need not repeat
    /// it. Absent, it is kept until somebody deletes it.
    #[serde(default)]
    pub delete_after_idle_min: Option<u32>,
    /// `false` ends a passthrough call's conversation with its reply, nothing
    /// of it written (`crate::passthrough`): for a program whose every call is
    /// a question of its own. Absent, it is kept, and a later call that sends
    /// its history goes on with it.
    #[serde(default)]
    pub keep: Option<bool>,
    /// The calibration set this conversation is of, or the one set it draws on
    /// (`docs/conversation_experience.md` §3.2). Named with its first turn and
    /// kept: a conversation that has begun takes neither.
    #[serde(default)]
    pub experience: Option<ExperienceAsk>,
    /// What is read live of the knowledge base's sections in this conversation, in
    /// place of what every other reads (`docs/knots_and_twigs.md` §9): a measurement's
    /// own, named with its first turn.
    #[serde(default)]
    pub anchors: Option<Anchors>,
}

/// The request's `response_format`.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    /// Free text.
    Text,
    /// One JSON object of `json_schema.schema`'s fields.
    JsonSchema { json_schema: JsonSchemaFormat },
}

/// `response_format.json_schema`.
#[derive(Debug, Clone, Deserialize)]
pub struct JsonSchemaFormat {
    pub name: String,
    pub schema: Value,
}

/// The request's `stream_options`.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
pub struct StreamOptions {
    /// Send a last chunk with the reply's `usage` before `[DONE]`.
    #[serde(default)]
    pub include_usage: bool,
}

/// Which slice of the tool catalog a conversation projects. Maps to the GUI
/// "tools" dial. Drives projection (which tool sections materialise) and which
/// tool summary is injected. In every mode the file tools work on the
/// conversation's own overlay, never on the workspace on disk.
///
/// Declared in dial order: the GUI's level for a mode is its position in
/// [`ToolMode::ALL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolMode {
    /// No tools: every tool section and the tool summary are omitted.
    None,
    /// Safe tools only: the file tools, reads and writes alike, and the git
    /// readers; nothing high-risk and nothing that needs a grant — no network,
    /// no code, no program on this host. The restricted summary is injected.
    Restricted,
    /// Every tool: the network, stored credentials, the JS sandbox, the git
    /// writers and programs on this host. The comprehensive summary is
    /// injected.
    Comprehensive,
}

impl ToolMode {
    /// Every mode, in dial order.
    pub const ALL: [ToolMode; 3] = [
        ToolMode::None,
        ToolMode::Restricted,
        ToolMode::Comprehensive,
    ];

    /// The wire and stored spelling — what the request's `tools` field and the
    /// conversation's recorded dial carry.
    pub fn id(self) -> &'static str {
        match self {
            ToolMode::None => "none",
            ToolMode::Restricted => "restricted",
            ToolMode::Comprehensive => "comprehensive",
        }
    }

    /// The GUI dial level for this mode.
    pub fn level(self) -> u8 {
        Self::ALL.iter().position(|m| *m == self).unwrap_or(0) as u8
    }

    /// The mode at a GUI dial level. An out-of-range level is the least
    /// capable mode, never the most.
    pub fn from_level(level: u8) -> ToolMode {
        Self::ALL
            .get(level as usize)
            .copied()
            .unwrap_or(ToolMode::None)
    }
}

/// The request's `tools` field, in either shape it arrives in.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum RequestTools {
    /// The composer "tools" dial. Selects which tool sections the projection
    /// materialises for this conversation: `None` omits every tool section,
    /// `Restricted` omits the high-risk tools (and uses the restricted tool
    /// summary), and `Comprehensive` keeps the full catalog. Absent → the
    /// caller's role default, and a mode above the role runs as `Restricted`
    /// (see `crate::access`).
    Mode(ToolMode),
    /// OpenAI function definitions, each `{"type": "function", "function": {…}}`
    /// — a client that runs its own tools. The passthrough offers them to the
    /// model; the daemon's own conversations set no dial from them.
    Functions(Vec<Value>),
}

impl RequestTools {
    /// The dial, when this is one.
    pub fn mode(&self) -> Option<ToolMode> {
        match self {
            Self::Mode(mode) => Some(*mode),
            Self::Functions(_) => None,
        }
    }
}

#[cfg(test)]
mod request_tests {
    use super::*;

    #[test]
    fn parses_without_composer_dials() {
        let req: ChatCompletionRequest =
            serde_json::from_str(r#"{"messages":[],"conv_id":"abc"}"#).unwrap();
        assert_eq!(req.effort, None);
        assert_eq!(req.verbosity, None);
        assert_eq!(req.think, None);
        assert_eq!(req.conv_id.as_deref(), Some("abc"));
    }

    /// An absent `conv_id` parses as absent rather than as any stand-in id.
    ///
    /// The wire format still accepts the omission — `passthrough` has no
    /// conversation to name — and the refusal happens in the handler, on the
    /// branch that actually reaches the substrate.
    #[test]
    fn an_omitted_conv_id_stays_absent() {
        let req: ChatCompletionRequest = serde_json::from_str(r#"{"messages":[]}"#).unwrap();
        assert_eq!(req.conv_id, None);
    }

    #[test]
    fn content_is_a_string_an_array_of_parts_or_null() {
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"passthrough","stream":true,"messages":[
                {"role":"system","content":"sys"},
                {"role":"user","content":[
                    {"type":"text","text":"task"},
                    {"type":"image_url","image_url":{"url":"data:x"}},
                    {"type":"text","text":"env"}]},
                {"role":"assistant","content":null,"tool_calls":[]},
                {"role":"tool","tool_call_id":"t1","content":"result"}],
              "stream_options":{"include_usage":true}}"#,
        )
        .unwrap();
        let texts: Vec<&str> = req.messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(texts, ["sys", "task\n\nenv", "", "result"]);
        // The image part is kept apart from the text, by its url.
        assert_eq!(req.messages[1].images, ["data:x"]);
        assert!(req.messages[0].images.is_empty());
        assert_eq!(req.messages[3].role, Role::Tool);
        assert!(req.stream_options.is_some_and(|o| o.include_usage));
    }

    /// A message written back out keeps its images apart, and reads back as
    /// it was written.
    #[test]
    fn a_message_round_trips_with_its_images() {
        let mut m = ChatMessage::new(Role::User, "what is this?");
        m.images.push("0123456789abcdef".to_string());
        let wire = serde_json::to_string(&m).unwrap();
        assert_eq!(
            wire,
            r#"{"role":"user","content":"what is this?","images":["0123456789abcdef"]}"#
        );
        let back: ChatMessage = serde_json::from_str(&wire).unwrap();
        assert_eq!(back.content, "what is this?");
        assert_eq!(back.images, ["0123456789abcdef"]);
    }

    #[test]
    fn tools_is_the_dial_or_a_clients_function_catalog() {
        let dial: ChatCompletionRequest =
            serde_json::from_str(r#"{"messages":[],"tools":"restricted"}"#).unwrap();
        assert_eq!(
            dial.tools.as_ref().and_then(RequestTools::mode),
            Some(ToolMode::Restricted)
        );
        let catalog: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages":[],"tools":[{"type":"function","function":{
                "name":"read_file","description":"Read a file",
                "parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],
              "tool_choice":"auto","parallel_tool_calls":false}"#,
        )
        .unwrap();
        match &catalog.tools {
            Some(RequestTools::Functions(tools)) => {
                assert_eq!(tools[0]["function"]["name"], "read_file");
            }
            other => panic!("an array of definitions is the client's catalog: {other:?}"),
        }
    }

    #[test]
    fn parses_with_composer_dials() {
        let req: ChatCompletionRequest =
            serde_json::from_str(r#"{"messages":[],"effort":0,"verbosity":4,"think":false}"#)
                .unwrap();
        assert_eq!(req.effort, Some(0));
        assert_eq!(req.verbosity, Some(4));
        assert_eq!(req.think, Some(false));
    }
}

// ── Token usage ───────────────────────────────────────────────────────────────

/// A reply's token counts, in OpenAI's `usage` shape.
///
/// `prompt_tokens` is what the model actually attended to — the projected
/// context and this turn's prompt — not the length of the transcript the
/// client sent: the daemon projects a conversation rather than replaying it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

impl Usage {
    /// One turn's usage, from the tokens it had attended to by its end
    /// (`TurnStats::context_tokens`, which includes its own generation) and
    /// the tokens it generated.
    pub fn for_turn(context_tokens: usize, generated: usize) -> Self {
        let prompt = context_tokens.saturating_sub(generated) as u64;
        let completion = generated as u64;
        Self {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
        }
    }

    /// This reply's usage with a later turn of the same reply folded in — the
    /// daemon answers over several turns when it runs its own tools. The
    /// context is the latest turn's; the generated tokens add up.
    pub fn then(self, next: Usage) -> Self {
        let completion = self.completion_tokens + next.completion_tokens;
        Self {
            prompt_tokens: next.prompt_tokens,
            completion_tokens: completion,
            total_tokens: next.prompt_tokens + completion,
        }
    }
}

// ── Streaming response (SSE) ──────────────────────────────────────────────────

/// One SSE data frame in the OpenAI streaming format, borrowing the reply's
/// id and model rather than copying them into every token's frame.
#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk<'a> {
    pub id: &'a str,
    pub object: &'static str,
    /// Unix timestamp (seconds) at which the completion was created.
    pub created: u64,
    pub model: &'a str,
    pub choices: Vec<ChunkChoice>,
    /// The reply's token counts: only on the last chunk, whose `choices` is
    /// empty, and only when the request asked for them (`stream_options`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: Delta,
    pub finish_reason: Option<&'static str>,
}

/// Incremental content in one SSE frame.
/// Fields with `None` are omitted so the delta is minimal.
#[derive(Debug, Default, Serialize)]
pub struct Delta {
    /// Present only in the first frame (signals role to the client).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    /// Token text. `None` in the final stop frame.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Reasoning text, which an OpenAI-compatible client renders apart from
    /// the answer. Set on passthrough replies only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Tool calls, for a client that runs its own tools. Passthrough only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<DeltaToolCall>>,
}

/// One tool call in a streamed delta. OpenAI lets a call's arguments arrive
/// over several frames under one `index`; each goes out whole, in one frame.
#[derive(Debug, Serialize)]
pub struct DeltaToolCall {
    pub index: u32,
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: ResponseFunction,
}

/// A tool call's function, in OpenAI's wire form.
#[derive(Debug, Serialize)]
pub struct ResponseFunction {
    pub name: String,
    /// The arguments object, serialized.
    pub arguments: String,
}

// ── Non-streaming response ────────────────────────────────────────────────────

/// Complete (non-streaming) chat completion.
#[derive(Debug, Serialize)]
pub struct ChatCompletion {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    pub index: u32,
    pub message: AssistantMessage,
    pub finish_reason: &'static str,
}

#[derive(Debug, Serialize)]
pub struct AssistantMessage {
    pub role: &'static str,
    pub content: String,
    /// See [`Delta::reasoning_content`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// See [`Delta::tool_calls`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ResponseToolCall>>,
}

/// One tool call in a complete response.
#[derive(Debug, Serialize)]
pub struct ResponseToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: ResponseFunction,
}

#[cfg(test)]
mod usage_tests {
    use super::*;

    fn chunk(usage: Option<Usage>) -> ChatCompletionChunk<'static> {
        ChatCompletionChunk {
            id: "c",
            object: "chat.completion.chunk",
            created: 7,
            model: "passthrough",
            choices: Vec::new(),
            usage,
        }
    }

    /// The context a turn ends with holds its own generation; the prompt is
    /// what the model read before it.
    #[test]
    fn a_turns_prompt_is_the_context_it_read_before_generating() {
        assert_eq!(
            Usage::for_turn(6157, 157),
            Usage {
                prompt_tokens: 6000,
                completion_tokens: 157,
                total_tokens: 6157,
            }
        );
    }

    /// A reply answered over two turns reports the later turn's context and
    /// both turns' generation.
    #[test]
    fn a_later_turn_carries_the_context_and_adds_its_generation() {
        let reply = Usage::for_turn(1000, 100).then(Usage::for_turn(1300, 200));
        assert_eq!(
            reply,
            Usage {
                prompt_tokens: 1100,
                completion_tokens: 300,
                total_tokens: 1400,
            }
        );
    }

    /// The last streamed chunk, byte for byte as a client reads it.
    #[test]
    fn the_usage_chunk_has_no_choices_and_the_counts() {
        assert_eq!(
            serde_json::to_string(&chunk(Some(Usage::for_turn(10, 4)))).unwrap(),
            r#"{"id":"c","object":"chat.completion.chunk","created":7,"model":"passthrough","choices":[],"usage":{"prompt_tokens":6,"completion_tokens":4,"total_tokens":10}}"#
        );
    }

    /// Every other chunk leaves the field out rather than sending `null`.
    #[test]
    fn a_content_chunk_carries_no_usage_field() {
        assert_eq!(
            serde_json::to_string(&chunk(None)).unwrap(),
            r#"{"id":"c","object":"chat.completion.chunk","created":7,"model":"passthrough","choices":[]}"#
        );
    }
}
