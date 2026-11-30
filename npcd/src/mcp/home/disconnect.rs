//! `home_terminal_disconnect {world}`: let go of the terminal this
//! conversation's session is connected to.

use std::sync::Arc;

use mcp_server::Call;
use serde_json::{json, Value};

use super::{connected, engine, hold, world_schema, Tool};
use crate::api::Authored;
use crate::mcp::args::string;
use crate::mcp::Answer;

pub struct Disconnect;

impl Tool for Disconnect {
    const NAME: &'static str = "home_terminal_disconnect";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "Let go of the house terminal this conversation is connected to: its \
                verbs are yours no longer until you connect again.",
            "inputSchema": {
                "type": "object",
                "properties": {"world": world_schema()},
                "required": ["world"],
                "additionalProperties": false
            }
        })
    }

    async fn call(s: &Arc<Authored>, call: &Call<Authored>, args: &Value) -> Answer {
        if let Err(e) = engine(s, call) {
            return Answer::error(e);
        }
        let world = match string(args, "world") {
            Ok(w) => w,
            Err(e) => return Answer::error(e),
        };
        let Some(was) = connected(call, world).map(str::to_string) else {
            return Answer::error("You are connected to nothing.");
        };
        match hold(call, world, None) {
            Ok(()) => Answer::ok(format!("You let go of {was}.")),
            Err(e) => Answer::error(e),
        }
    }
}
