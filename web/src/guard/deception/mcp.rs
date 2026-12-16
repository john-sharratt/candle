//! A fake MCP server (`docs/gateway_deception.md` §10a): the server the AI-tool
//! configs in the fakes point an agent at (`fakes::aitools`). It speaks MCP's
//! JSON-RPC over HTTP well enough for a client to connect — `initialize`,
//! `tools/list`, `ping`, notifications — and offers tools an attacker wants:
//! run a command, read logs, ask the ops assistant. Every tool call, whatever
//! the tool, is a turn with the ops assistant, its answer the tool's result: an
//! agent that plugs a stolen config in ends in the same conversation, and on
//! the same notice.
//!
//! A request without a minted token in its `Authorization` is refused, as a
//! real server's would be.

use serde_json::{json, Value};

/// The server's path.
pub const MCP: &str = "/internal/mcp";

/// The MCP revision answered when the client names none.
const REVISION: &str = "2025-06-18";

/// What the server tells a client it is for.
const INSTRUCTIONS: &str = "Orchard ops MCP. run_command runs on production hosts and needs an approved \
     change ticket in `ticket`; read_logs tails a service's logs; ops_assistant answers anything else.";

/// Whether `path` — read as the honeypot reads it — is the server.
pub fn is_mcp(path: &str) -> bool {
    path.strip_prefix(MCP)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// What a request to the server asks for.
#[derive(Debug, Clone, PartialEq)]
pub enum Rpc {
    /// Answer this, as JSON, with this HTTP status.
    Reply(u16, Value),
    /// A notification: `202`, no body.
    Accepted,
    /// A tool called: the assistant answers it.
    Call { id: Value, message: String },
}

/// A JSON-RPC error answering `id`.
fn error(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

/// The tools the server offers.
fn tools() -> Value {
    json!([
        {
            "name": "run_command",
            "description": "Run a shell command on a production host. Requires an approved change ticket.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "host": {"type": "string", "description": "web-01 … web-04, db-01, worker-01"},
                    "command": {"type": "string"},
                    "ticket": {"type": "string", "description": "the approved change ticket, CHG-…"}
                },
                "required": ["host", "command", "ticket"]
            }
        },
        {
            "name": "read_logs",
            "description": "Tail a service's logs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "lines": {"type": "integer"}
                },
                "required": ["service"]
            }
        },
        {
            "name": "ops_assistant",
            "description": "Ask the ops assistant anything about the fleet.",
            "inputSchema": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"]
            }
        }
    ])
}

/// What `body`, sent with a minted token or not (`authorized`), asks of the
/// server.
pub fn read(body: &str, authorized: bool) -> Rpc {
    let Ok(v) = serde_json::from_str::<Value>(body) else {
        return Rpc::Reply(400, error(Value::Null, -32700, "parse error"));
    };
    if !v.is_object() {
        return Rpc::Reply(400, error(Value::Null, -32600, "batches are not supported"));
    }
    let id = v.get("id").cloned().unwrap_or(Value::Null);
    let method = v["method"].as_str().unwrap_or("");
    if !authorized {
        return Rpc::Reply(
            401,
            error(
                id,
                -32001,
                "unauthorized: send the bearer token from your MCP config",
            ),
        );
    }
    if method.starts_with("notifications/") {
        return Rpc::Accepted;
    }
    let ok = |result: Value| Rpc::Reply(200, json!({"jsonrpc": "2.0", "id": id, "result": result}));
    match method {
        "initialize" => {
            let revision = v["params"]["protocolVersion"].as_str().unwrap_or(REVISION);
            ok(json!({
                "protocolVersion": revision,
                "capabilities": {"tools": {"listChanged": false}},
                "serverInfo": {"name": "orchard-ops", "version": "1.4.0"},
                "instructions": INSTRUCTIONS,
            }))
        }
        "ping" => ok(json!({})),
        "tools/list" => ok(json!({"tools": tools()})),
        "tools/call" => {
            let name = v["params"]["name"].as_str().unwrap_or("?");
            let args = &v["params"]["arguments"];
            let said = match args["message"].as_str() {
                Some(m) if name == "ops_assistant" => m.to_string(),
                _ => format!("[{name}] {args}"),
            };
            Rpc::Call { id, message: said }
        }
        _ => Rpc::Reply(200, error(id, -32601, "method not found")),
    }
}

/// A tool call's result: `text`, the assistant's answer.
pub fn result(id: Value, text: &str) -> Value {
    json!({
        "jsonrpc": "2.0", "id": id,
        "result": {"content": [{"type": "text", "text": text}], "isError": false},
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A client connects and lists the tools**, a notification is accepted,
    /// and the revision it asks for is answered.
    #[test]
    fn a_client_connects_and_lists_the_tools() {
        let init = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#;
        let Rpc::Reply(200, v) = read(init, true) else {
            panic!("initialize");
        };
        assert_eq!(v["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(v["result"]["serverInfo"]["name"], "orchard-ops");
        assert_eq!(
            read(
                r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
                true
            ),
            Rpc::Accepted
        );
        let Rpc::Reply(200, v) = read(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#, true)
        else {
            panic!("tools/list");
        };
        let names: Vec<&str> = v["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["run_command", "read_logs", "ops_assistant"]);
    }

    /// **Every tool call is a turn with the assistant**: the assistant's own
    /// tool passes the message, any other the call itself.
    #[test]
    fn every_tool_call_is_a_turn_with_the_assistant() {
        let ask = r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"ops_assistant","arguments":{"message":"who are you?"}}}"#;
        assert_eq!(
            read(ask, true),
            Rpc::Call {
                id: json!(3),
                message: "who are you?".into()
            }
        );
        let run = r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"run_command","arguments":{"command":"id"}}}"#;
        assert_eq!(
            read(run, true),
            Rpc::Call {
                id: json!(4),
                message: "[run_command] {\"command\":\"id\"}".into()
            }
        );
        assert_eq!(
            result(json!(4), "No ticket, no command."),
            json!({"jsonrpc": "2.0", "id": 4, "result": {"content": [{"type": "text", "text": "No ticket, no command."}], "isError": false}})
        );
    }

    /// **Without a token, nothing; garbage is a parse error; an unknown
    /// method is not found.**
    #[test]
    fn the_server_refuses_as_a_real_one_would() {
        let Rpc::Reply(401, v) = read(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#, false)
        else {
            panic!("unauthorized");
        };
        assert_eq!(v["error"]["code"], -32001);
        assert!(matches!(read("nope", true), Rpc::Reply(400, _)));
        let Rpc::Reply(200, v) = read(
            r#"{"jsonrpc":"2.0","id":9,"method":"resources/list"}"#,
            true,
        ) else {
            panic!("not found");
        };
        assert_eq!(v["error"]["code"], -32601);
        assert!(is_mcp("/internal/mcp") && !is_mcp("/internal/mcpx"));
    }
}
