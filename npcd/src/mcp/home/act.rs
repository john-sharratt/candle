//! `home_terminal_act {world, act, args?}`: one verb on the terminal this
//! conversation's session is connected to — or, connected or not,
//! `survey_network`.

use std::sync::Arc;

use mcp_server::Call;
use serde_json::{json, Map, Value};

use super::{connected, engine, world_schema, Tool};
use crate::api::Authored;
use crate::mcp::args::string;
use crate::mcp::Answer;

pub struct Act;

impl Tool for Act {
    const NAME: &'static str = "home_terminal_act";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "Take one verb on the terminal this conversation is connected to, as Zen would: turn \
                the lights on or a light to a colour, play or pause a speaker, read a television, \
                rename a device on the house network. home_terminal_connect lists the verbs and \
                their arguments; a verb the connection does not bring is refused with the ones it \
                does. `survey_network` (with `at` set to `the house network`) is taken connected or \
                not, and refreshes what the house's terminals are.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "world": world_schema(),
                    "act": {"type": "string", "description": "The verb, as home_terminal_connect names it: `wiz_on`, `sonos_pause`."},
                    "args": {
                        "type": "object",
                        "description": "The verb's arguments, by name: `{\"device\": \"all the lights\"}`. \
                            Empty for a verb that takes none."
                    }
                },
                "required": ["world", "act"],
                "additionalProperties": false
            }
        })
    }

    async fn call(s: &Arc<Authored>, call: &Call<Authored>, args: &Value) -> Answer {
        let rt = match engine(s, call) {
            Ok(rt) => rt,
            Err(e) => return Answer::error(e),
        };
        let (world, act) = match (string(args, "world"), string(args, "act")) {
            (Ok(w), Ok(a)) => (w, a),
            (Err(e), _) | (_, Err(e)) => return Answer::error(e),
        };
        let verb_args = match verb_args(args) {
            Ok(a) => a,
            Err(e) => return Answer::error(e),
        };
        Answer::of(
            rt.home_terminal_act(world, connected(call, world), act, verb_args)
                .await,
        )
    }
}

/// The verb's own arguments: `args`, an object, or none.
fn verb_args(args: &Value) -> Result<Map<String, Value>, String> {
    match args.get("args") {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(m)) => Ok(m.clone()),
        Some(_) => Err("`args` is an object of the verb's arguments, by name".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A verb's arguments are an object, or none at all.**
    #[test]
    fn a_verbs_arguments_are_an_object() {
        assert_eq!(verb_args(&json!({"act": "wiz_status"})), Ok(Map::new()));
        assert_eq!(verb_args(&json!({"args": null})), Ok(Map::new()));
        let given = verb_args(&json!({"args": {"device": "all the lights"}})).unwrap();
        assert_eq!(given["device"], "all the lights");
        assert_eq!(
            verb_args(&json!({"args": "all the lights"})),
            Err("`args` is an object of the verb's arguments, by name".to_string())
        );
    }
}
