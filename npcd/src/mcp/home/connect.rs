//! `home_terminal_connect {world, terminal}`: connect this conversation to one
//! of the house's terminals, in place of the one it held, and read what it is
//! and its verbs. The connection is held on the session.

use std::sync::Arc;

use mcp_server::Call;
use serde_json::{json, Value};

use super::{connected, engine, hold, world_schema, Tool};
use crate::api::Authored;
use crate::mcp::args::string;
use crate::mcp::Answer;

pub struct Connect;

impl Tool for Connect {
    const NAME: &'static str = "home_terminal_connect";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "Connect this conversation to one of the house's terminals, as Zen \
                connects: it holds one connection, so connecting lets the last one go. The answer \
                says what the terminal is and lists its verbs — each with its arguments and the \
                values the house offers for them — to take with home_terminal_act.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "world": world_schema(),
                    "terminal": {
                        "type": "string",
                        "description": "The terminal, by its name as home_terminal_list gives it: \
                            `the lights`, `the house network`, a device's name."
                    }
                },
                "required": ["world", "terminal"],
                "additionalProperties": false
            }
        })
    }

    async fn call(s: &Arc<Authored>, call: &Call<Authored>, args: &Value) -> Answer {
        let rt = match engine(s, call) {
            Ok(rt) => rt,
            Err(e) => return Answer::error(e),
        };
        let (world, terminal) = match (string(args, "world"), string(args, "terminal")) {
            (Ok(w), Ok(t)) => (w, t),
            (Err(e), _) | (_, Err(e)) => return Answer::error(e),
        };
        let was = connected(call, world);
        let (name, told) = match rt.home_terminal_connect(world, terminal, was).await {
            Ok(connected) => connected,
            Err(e) => return Answer::error(e),
        };
        match hold(call, world, Some(&name)) {
            Ok(()) => Answer::ok(told),
            Err(e) => Answer::error(e),
        }
    }
}
