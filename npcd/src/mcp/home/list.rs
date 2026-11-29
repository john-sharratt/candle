//! `home_terminal_list {world}`: every terminal of the world's house — the
//! lights, each device the world can work, the house network, the cluster, the
//! machines — each with what it is and whether it answers, and what the
//! session is connected to.

use std::sync::Arc;

use mcp_server::Call;
use serde_json::{json, Value};

use super::{connected, engine, world_schema, Tool};
use crate::api::Authored;
use crate::mcp::args::string;
use crate::mcp::Answer;

pub struct List;

impl Tool for List {
    const NAME: &'static str = "home_terminal_list";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "annotations": {"readOnlyHint": true},
            "description": "List the house's terminals, as Zen reaches them: the lights (every WiZ \
                bulb, as one), each speaker, receiver, Cast device and television the world can work, \
                the house network, the cluster and each machine — with what it is and whether it \
                answers — and which one this conversation is connected to. Connect to one with \
                home_terminal_connect, by the name given here.",
            "inputSchema": {
                "type": "object",
                "properties": {"world": world_schema()},
                "required": ["world"],
                "additionalProperties": false
            }
        })
    }

    async fn call(s: &Arc<Authored>, call: &Call<Authored>, args: &Value) -> Answer {
        let rt = match engine(s, call) {
            Ok(rt) => rt,
            Err(e) => return Answer::error(e),
        };
        match string(args, "world") {
            Ok(world) => Answer::of(rt.home_terminal_list(world, connected(call, world)).await),
            Err(e) => Answer::error(e),
        }
    }
}
