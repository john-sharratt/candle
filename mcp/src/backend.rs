//! One backend MCP server, called through the gateway as the caller
//! (`docs/mcp_app.md` §1, §3).
//!
//! Every request goes to the gateway's entrance at the backend's own path,
//! names its site in `Host`, and presents the caller's own access token, which
//! the gateway honours from this app's address and routes as it would the
//! person's own request. It speaks the 2026-07-28 protocol, which keeps no
//! session to open: each request names the caller's client, and the session
//! here it is made on behalf of, so the backend keeps what it holds per
//! session of ours.

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use axum::http::header;
use futures::StreamExt;
use mcp_server::access::{self, Access};
use mcp_server::http::{PROGRESS_EVERY, VERSION_HEADER};
use mcp_server::listing::TOOLS_VERSION_HEADER;
use mcp_server::protocol::{text_result, CLIENT_META, MODERN, QUIET_META, REF_META, SESSION_META};
use mcp_server::refs::DIARY_HEADER;
use mcp_server::Session;
use reqwest::StatusCode;
use serde_json::{json, Value};
use tokio::time::{sleep, timeout};

use crate::caller::Caller;
use crate::context;
use crate::sse::Reader;

/// How long listing a backend's tools may take.
const LIST_TIMEOUT: Duration = Duration::from_secs(60);

/// How long a backend may say nothing before its call is given up: a server
/// on `mcp_server` says something on a call's stream at least every
/// [`PROGRESS_EVERY`], so four of those missed is a backend gone, not a slow
/// one.
const IDLE: Duration = Duration::from_secs(4 * PROGRESS_EVERY.as_secs());

/// How long a call may wait to reach its backend. A server on `mcp_server`
/// answers a call's headers the moment it has the call, so a call without
/// them is held by the gateway, which keeps a draw and a conversation turn
/// for as long as their caller waits while every card is full
/// (`docs/static_placement.md` §3.4) and says nothing meanwhile.
const PLACED_WITHIN: Duration = Duration::from_secs(10 * 60);

/// What is told of a call each [`PROGRESS_EVERY`] it waits to be placed.
const QUEUED: &str = "waiting for room on the card";

/// One backend: what it is called, and the site it is reached at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Backend {
    pub name: String,
    pub host: String,
    /// Its MCP server's path on that site.
    pub path: String,
    /// The path its memory's calls go to, when it serves one: declared only
    /// by the members that hold the memory.
    pub memory: Option<String>,
    /// The path its diary calls go to, when it serves diaries: declared by
    /// the same members, and routed by the conversation's [`DIARY_HEADER`] to
    /// the one holding what the conversation unlocked.
    pub diaries: Option<String>,
    /// The path a call that starts a model turn goes to, when it serves one:
    /// placed by the machine table, so the turn runs on the card it fills
    /// first rather than on whichever member is next in turn.
    pub model: Option<String>,
}

impl Backend {
    /// The path a call of `tool` with `args` goes to: the diaries', for a
    /// diary call; the memory's, for a call that reads or writes the memory;
    /// the model's, for a call that starts a model turn; each on a backend
    /// that serves one.
    pub fn path_for(&self, tool: &str, args: &Value) -> &str {
        match (&self.diaries, &self.memory, &self.model) {
            (Some(diaries), _, _) if access::access(tool) == Access::Diary => diaries,
            (_, Some(memory), _) if context::needs_memory(tool, args) => memory,
            (_, _, Some(model)) if context::starts_model_turn(tool) => model,
            _ => &self.path,
        }
    }
}

/// The session a request is made on behalf of, and the conversation it is
/// in when it names one (`docs/private_mode.md` §3.3).
pub struct OnBehalf<'a> {
    pub id: &'a str,
    pub session: &'a Session,
    pub conversation_ref: Option<&'a str>,
    /// The call is not to be logged where it is handled: a private
    /// conversation's, or a diary's (§4.4).
    pub quiet: bool,
    /// For a diary call, its conversation's diary key, sent in
    /// [`DIARY_HEADER`] (§5.4).
    pub diary: Option<&'a str>,
}

/// What one message read off a backend's answer is.
#[derive(Debug, Clone, PartialEq)]
pub enum Read {
    /// A step of the work: a progress notification's message.
    Progress(String),
    /// The answer.
    Result(Value),
    /// The answer, refused.
    Error(String),
    /// Anything else, passed over.
    Other,
}

/// What `message` is.
pub fn read(message: &Value) -> Read {
    if message.get("method").and_then(Value::as_str) == Some("notifications/progress") {
        return match message["params"].get("message").and_then(Value::as_str) {
            Some(m) => Read::Progress(m.to_string()),
            None => Read::Other,
        };
    }
    if let Some(result) = message.get("result") {
        return Read::Result(result.clone());
    }
    match message.get("error") {
        // A JSON-RPC error: its message.
        Some(Value::Object(error)) => Read::Error(
            error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("the call failed")
                .to_string(),
        ),
        // A route's own refusal, from before the MCP server — the gateway or
        // the daemon's sign-in check: `{"error": "<kind>", "message": "…"}`.
        Some(Value::String(kind)) => Read::Error(
            match ["message", "detail"]
                .iter()
                .find_map(|k| message.get(*k).and_then(Value::as_str))
            {
                Some(said) => format!("{kind}: {said}"),
                None => kind.clone(),
            },
        ),
        _ => Read::Other,
    }
}

/// The gateway, as the backends are reached through it.
pub struct Link {
    client: reqwest::Client,
    base: String,
    next_id: AtomicU64,
}

impl Link {
    pub fn new(base: &str) -> anyhow::Result<Self> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()?;
        Ok(Self {
            client,
            base: base.trim_end_matches('/').to_string(),
            next_id: AtomicU64::new(1),
        })
    }

    /// The request carrying `method` to `backend`'s server at `path` as
    /// `caller`, on behalf of `on`; asking for progress when `progress`.
    #[allow(clippy::too_many_arguments)]
    pub fn request(
        &self,
        backend: &Backend,
        path: &str,
        caller: &Caller,
        on: &OnBehalf,
        method: &str,
        mut params: Value,
        progress: bool,
    ) -> reqwest::RequestBuilder {
        let mut meta = json!({
            CLIENT_META: {"name": on.session.client.name()},
            SESSION_META: on.id,
        });
        if let Some(r) = on.conversation_ref {
            meta[REF_META] = json!(r);
        }
        if on.quiet {
            meta[QUIET_META] = json!(true);
        }
        if progress {
            meta["progressToken"] = json!(1);
        }
        params["_meta"] = meta;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut req = self
            .client
            .post(format!("{}{path}", self.base))
            .header(header::HOST, &backend.host)
            .header(VERSION_HEADER, MODERN)
            .header(header::ACCEPT, "application/json, text/event-stream")
            .json(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        if let Some(key) = on.diary {
            req = req.header(DIARY_HEADER, key);
        }
        match caller.authorization() {
            Some((k, v)) => req.header(k, v),
            None => req,
        }
    }

    /// `backend`'s tools, as `caller` may call them, and the version of the
    /// listing they are.
    pub async fn tools(
        &self,
        backend: &Backend,
        caller: &Caller,
        on: &OnBehalf<'_>,
    ) -> Result<(Vec<Value>, Option<String>), String> {
        let req = self
            .request(
                backend,
                &backend.path,
                caller,
                on,
                "tools/list",
                json!({}),
                false,
            )
            .timeout(LIST_TIMEOUT);
        let answered = answer(backend, req, &|_| {}).await?;
        let tools = answered
            .result
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .ok_or_else(|| format!("{} listed no tools", backend.name))?;
        Ok((tools, answered.tools_version))
    }

    /// Run tool `name` on `backend` as `caller`, telling each step of its work
    /// to `step`; its `tools/call` result, and the version of the listing the
    /// backend answered on. A failure is an error result.
    pub async fn call(
        &self,
        backend: &Backend,
        caller: &Caller,
        on: &OnBehalf<'_>,
        name: &str,
        args: &Value,
        step: &(dyn Fn(String) + Sync),
    ) -> (Value, Option<String>) {
        let params = json!({"name": name, "arguments": args});
        let path = backend.path_for(name, args);
        let req = self.request(backend, path, caller, on, "tools/call", params, true);
        match answer(backend, req, step).await {
            Ok(answered) => (answered.result, answered.tools_version),
            Err(why) => (text_result(&why, true), None),
        }
    }
}

/// A backend's answer: its result, and the listing it named.
struct Answered {
    result: Value,
    tools_version: Option<String>,
}

/// What a backend answering a server error says: it is down or restarting —
/// not a refusal of what was asked — so the same call is worth repeating.
fn unavailable(name: &str, status: StatusCode, said: &str) -> String {
    let said = if said.is_empty() {
        String::new()
    } else {
        format!(": {said}")
    };
    format!(
        "{name} is unavailable ({status}{said}) — it is restarting or down, not refusing \
         this call; try the same call again in a minute or two"
    )
}

/// What a backend answering `status` with `said` means for the call, in
/// words that say whether to repeat it: a server error, a sign-in it did not
/// take, and a route it did not have are the backend's state, not a refusal of
/// what was asked — each passes while a restarting backend comes back.
fn refusal(name: &str, status: StatusCode, said: &str) -> String {
    if status.is_server_error() {
        return unavailable(name, status, said);
    }
    let with = |s: &str| {
        if s.is_empty() {
            String::new()
        } else {
            format!(": {s}")
        }
    };
    match status.as_u16() {
        401 => format!(
            "{name} did not accept your sign-in ({status}{}) — while it restarts this passes \
             in a minute or two; if it persists, sign in to the connector again",
            with(said)
        ),
        // A 404 with nothing said is a route not there yet — a restart; one
        // that says why is the server's own answer, passed on as it is.
        404 if said.is_empty() => format!(
            "{name} has no MCP route right now ({status}) — it is restarting; try the same call \
             again in a minute or two"
        ),
        _ => format!("{name} refused ({status}){}", with(said)),
    }
}

/// What `sending` answers, given up after [`PLACED_WITHIN`]; every
/// [`PROGRESS_EVERY`] without an answer, [`QUEUED`] is told to `step`.
async fn placed<T>(
    name: &str,
    sending: impl Future<Output = T>,
    step: &(dyn Fn(String) + Sync),
) -> Result<T, String> {
    let telling = async {
        loop {
            sleep(PROGRESS_EVERY).await;
            step(QUEUED.to_string());
        }
    };
    tokio::select! {
        sent = timeout(PLACED_WITHIN, sending) => sent.map_err(|_| {
            format!(
                "{name} had no room for the call in {} minutes — try again later",
                PLACED_WITHIN.as_secs() / 60
            )
        }),
        never = telling => never,
    }
}

/// Send `req` and read its answer — one JSON-RPC response, or an event stream
/// of progress ending in one — telling each progress message to `step`.
async fn answer(
    backend: &Backend,
    req: reqwest::RequestBuilder,
    step: &(dyn Fn(String) + Sync),
) -> Result<Answered, String> {
    let name = &backend.name;
    let silent = || format!("{name} went silent for {}s", IDLE.as_secs());
    let res = placed(name, req.send(), step)
        .await?
        .map_err(|e| format!("{name} could not be reached: {e}"))?;
    let status = res.status();
    let tools_version = res
        .headers()
        .get(TOOLS_VERSION_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let answered = |result: Value| Answered {
        result,
        tools_version: tools_version.clone(),
    };
    let streamed = res
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|t| t.starts_with("text/event-stream"));
    if !streamed {
        let bytes = timeout(IDLE, res.bytes())
            .await
            .map_err(|_| silent())?
            .map_err(|e| format!("{name}'s answer was cut off: {e}"))?;
        return match serde_json::from_slice::<Value>(&bytes).map(|m| read(&m)) {
            Ok(Read::Result(r)) => Ok(answered(r)),
            Ok(Read::Error(e)) if status.is_success() => Err(format!("{name}: {e}")),
            Ok(Read::Error(e)) => Err(refusal(name, status, &e)),
            _ => {
                let body: String = String::from_utf8_lossy(&bytes)
                    .trim()
                    .chars()
                    .take(300)
                    .collect();
                Err(refusal(name, status, &body))
            }
        };
    }
    let mut stream = res.bytes_stream();
    let mut reader = Reader::default();
    while let Some(chunk) = timeout(IDLE, stream.next()).await.map_err(|_| silent())? {
        let chunk = chunk.map_err(|e| format!("{name}'s answer was cut off: {e}"))?;
        for event in reader.feed(&chunk) {
            let Ok(message) = serde_json::from_str::<Value>(&event.data) else {
                continue;
            };
            match read(&message) {
                Read::Progress(line) => step(line),
                Read::Result(r) => return Ok(answered(r)),
                Read::Error(e) => return Err(format!("{name}: {e}")),
                Read::Other => {}
            }
        }
    }
    Err(format!("{name} ended the call without an answer"))
}

#[cfg(test)]
mod tests {
    use std::{future::pending, sync::Mutex};

    use mcp_server::Client;

    use super::*;

    fn caller() -> Caller {
        Caller {
            provider: "google".into(),
            sub: "boss".into(),
            token: "t0k".into(),
        }
    }

    /// **A queued draw is waited for**: the gateway holds it past [`IDLE`]
    /// without a word, and the person is told it waits.
    #[tokio::test(start_paused = true)]
    async fn a_call_the_gateway_holds_is_waited_for_and_told_of() {
        let told = Mutex::new(Vec::new());
        let step = |line: String| told.lock().unwrap().push(line);
        let held = async {
            sleep(Duration::from_secs(100)).await;
            7
        };
        assert_eq!(placed("bot", held, &step).await, Ok(7));
        assert_eq!(*told.lock().unwrap(), vec![QUEUED; 6]);
        assert_eq!(
            placed("bot", pending::<()>(), &step).await,
            Err("bot had no room for the call in 10 minutes — try again later".to_string())
        );
    }

    #[test]
    fn a_message_is_progress_an_answer_a_refusal_or_nothing() {
        assert_eq!(
            read(
                &json!({"jsonrpc": "2.0", "method": "notifications/progress",
                         "params": {"progressToken": 1, "progress": 2, "message": "round 3"}})
            ),
            Read::Progress("round 3".into())
        );
        assert_eq!(
            read(&json!({"jsonrpc": "2.0", "id": 4, "result": {"isError": false}})),
            Read::Result(json!({"isError": false}))
        );
        assert_eq!(
            read(&json!({"jsonrpc": "2.0", "id": 4,
                         "error": {"code": -32601, "message": "no such method"}})),
            Read::Error("no such method".into())
        );
        assert_eq!(
            read(&json!({"jsonrpc": "2.0", "method": "notifications/other"})),
            Read::Other
        );
    }

    /// **A route's own refusal keeps its words**: the body a sign-in check
    /// answers before any MCP server is reached is said, not reduced to "the
    /// call failed".
    #[test]
    fn a_routes_refusal_is_said_in_its_own_words() {
        assert_eq!(
            read(&json!({"error": "unauthorized", "message": "sign in to use Bots"})),
            Read::Error("unauthorized: sign in to use Bots".into())
        );
        assert_eq!(
            read(&json!({"error": "upstream_down"})),
            Read::Error("upstream_down".into())
        );
        assert_eq!(
            read(&json!({"error": "forbidden", "detail": "the gateway's status is an admin's"})),
            Read::Error("forbidden: the gateway's status is an admin's".into())
        );
    }

    /// **A sign-in not taken and a missing route are said as what they are**
    /// — the backend's state while it restarts — and only another status is
    /// a refusal.
    #[test]
    fn each_refusal_says_whether_to_repeat_the_call() {
        assert_eq!(
            refusal(
                "bot",
                StatusCode::UNAUTHORIZED,
                "unauthorized: sign in to use Bots"
            ),
            "bot did not accept your sign-in (401 Unauthorized: unauthorized: sign in to use \
             Bots) — while it restarts this passes in a minute or two; if it persists, sign in \
             to the connector again"
        );
        assert_eq!(
            refusal("bot", StatusCode::NOT_FOUND, ""),
            "bot has no MCP route right now (404 Not Found) — it is restarting; try the same \
             call again in a minute or two"
        );
        assert_eq!(
            refusal("bot", StatusCode::FORBIDDEN, "forbidden: Admins only"),
            "bot refused (403 Forbidden): forbidden: Admins only"
        );
        assert_eq!(
            refusal(
                "bot",
                StatusCode::NOT_FOUND,
                "`x` is not a method this server answers"
            ),
            "bot refused (404 Not Found): `x` is not a method this server answers",
            "a 404 that says why is the server's answer, not a restart"
        );
        assert_eq!(
            unavailable("bot", StatusCode::BAD_GATEWAY, ""),
            "bot is unavailable (502 Bad Gateway) — it is restarting or down, not refusing this \
             call; try the same call again in a minute or two"
        );
        assert_eq!(
            refusal("bot", StatusCode::BAD_GATEWAY, "upstream_unavailable"),
            unavailable("bot", StatusCode::BAD_GATEWAY, "upstream_unavailable")
        );
    }

    /// **A server error says the backend is down, not that it refused**, and
    /// that the same call is worth repeating.
    #[test]
    fn a_server_error_is_said_as_unavailable() {
        assert_eq!(
            unavailable(
                "bot",
                StatusCode::SERVICE_UNAVAILABLE,
                "upstream_unavailable"
            ),
            "bot is unavailable (503 Service Unavailable: upstream_unavailable) — it is \
             restarting or down, not refusing this call; try the same call again in a minute or two"
        );
    }

    /// **A request names its backend's site, presents the caller's token, and
    /// says whom it is on behalf of** — the client and the session here — so
    /// the backend keeps what it holds per session of ours.
    #[test]
    fn a_request_names_its_site_and_states_its_caller_and_session() {
        let link = Link::new("http://192.168.0.5/").unwrap();
        let backend = Backend {
            name: "npcd".into(),
            host: "bot.tokera.com".into(),
            path: "/v1/npc/mcp".into(),
            memory: None,
            diaries: None,
            model: None,
        };
        let session = Session::new("o", Client::ClaudeCode, MODERN, 0);
        let on = OnBehalf {
            id: "s1",
            session: &session,
            conversation_ref: Some("r1"),
            quiet: true,
            diary: None,
        };
        let req = link
            .request(
                &backend,
                &backend.path,
                &caller(),
                &on,
                "tools/call",
                json!({"name": "bot_list"}),
                true,
            )
            .build()
            .unwrap();
        assert_eq!(req.url().as_str(), "http://192.168.0.5/v1/npc/mcp");
        assert_eq!(req.headers()[header::HOST], "bot.tokera.com");
        assert_eq!(req.headers()[header::AUTHORIZATION], "Bearer t0k");
        assert_eq!(req.headers()[VERSION_HEADER], MODERN);
        assert!(
            req.headers().get("x-tokera-user").is_none(),
            "the token names the caller, never headers of the app's own"
        );
        assert!(req.headers().get(DIARY_HEADER).is_none(), "no diary call");
        let body: Value = serde_json::from_slice(req.body().unwrap().as_bytes().unwrap()).unwrap();
        assert_eq!(body["method"], "tools/call");
        assert_eq!(
            body["params"],
            json!({
                "name": "bot_list",
                "_meta": {
                    "io.modelcontextprotocol/clientInfo": {"name": "claude-code"},
                    "com.tokera/session": "s1",
                    "com.tokera/ref": "r1",
                    "com.tokera/quiet": true,
                    "progressToken": 1
                }
            })
        );
        let none = OnBehalf {
            conversation_ref: None,
            quiet: false,
            ..on
        };
        let req = link
            .request(
                &backend,
                &backend.path,
                &caller(),
                &none,
                "tools/list",
                json!({}),
                false,
            )
            .build()
            .unwrap();
        let body: Value = serde_json::from_slice(req.body().unwrap().as_bytes().unwrap()).unwrap();
        assert!(
            body["params"]["_meta"].get("com.tokera/ref").is_none(),
            "a request in no conversation names none"
        );
        assert!(body["params"]["_meta"].get("com.tokera/quiet").is_none());
    }

    /// **A diary call names its conversation's diary key in its header**, by
    /// which the gateway sends it to the member holding what it unlocked.
    #[test]
    fn a_diary_call_names_its_key() {
        let link = Link::new("http://192.168.0.5/").unwrap();
        let backend = Backend {
            name: "coding".into(),
            host: "code.tokera.com".into(),
            path: "/v1/mcp".into(),
            memory: Some("/v1/mcp/memory".into()),
            diaries: Some("/v1/mcp/diaries".into()),
            model: Some("/v1/mcp/model".into()),
        };
        let session = Session::new("o", Client::ClaudeCode, MODERN, 0);
        let on = OnBehalf {
            id: "s1",
            session: &session,
            conversation_ref: Some("r1"),
            quiet: true,
            diary: Some("diary-0123456789abcdef"),
        };
        let req = link
            .request(
                &backend,
                backend.path_for("diary_open", &json!({})),
                &caller(),
                &on,
                "tools/call",
                json!({"name": "diary_open"}),
                true,
            )
            .build()
            .unwrap();
        assert_eq!(req.url().as_str(), "http://192.168.0.5/v1/mcp/diaries");
        assert_eq!(req.headers()[DIARY_HEADER], "diary-0123456789abcdef");
    }

    /// **A memory call goes to the memory's path**, which only the members
    /// holding the memory declare; a diary call to the diaries' path, declared
    /// by the same members; a call that starts a model turn to the model's
    /// path, placed by the machine table; every other call, and every call to
    /// a backend with none of them, to the server's own.
    #[test]
    fn a_memory_call_goes_where_the_memory_is_served() {
        let coding = Backend {
            name: "coding".into(),
            host: "code.tokera.com".into(),
            path: "/v1/mcp".into(),
            memory: Some("/v1/mcp/memory".into()),
            diaries: Some("/v1/mcp/diaries".into()),
            model: Some("/v1/mcp/model".into()),
        };
        let none = json!({});
        let memory = json!({"journal": "people/yen"});
        let thread = json!({"journal": "T:review"});
        assert_eq!(coding.path_for("get_user_context", &none), "/v1/mcp/memory");
        assert_eq!(coding.path_for("journal_note", &memory), "/v1/mcp/memory");
        assert_eq!(coding.path_for("journal_read", &thread), "/v1/mcp");
        for diary in ["diary_open", "diary_create", "diary_read", "diary_close"] {
            assert_eq!(coding.path_for(diary, &none), "/v1/mcp/diaries", "{diary}");
        }
        for turn in ["zen_chat_send", "repo_task_start", "repo_task_reply"] {
            assert_eq!(coding.path_for(turn, &none), "/v1/mcp/model", "{turn}");
        }
        for other in [
            "thread_attach",
            "repo_task_nudge",
            "zen_chat_read",
            "zen_chat_close",
            "cluster_status",
        ] {
            assert_eq!(coding.path_for(other, &none), "/v1/mcp", "{other}");
        }
        let bot = Backend {
            memory: None,
            diaries: None,
            model: None,
            ..coding
        };
        assert_eq!(bot.path_for("get_user_context", &none), "/v1/mcp");
        assert_eq!(bot.path_for("diary_open", &none), "/v1/mcp");
        assert_eq!(bot.path_for("zen_chat_send", &none), "/v1/mcp");
    }
}
