//! The house's terminals, for a person (`docs/zen_everywhere.md` §5.2): the
//! `home_terminal_*` tools list the terminals Zen reaches, connect to one,
//! take its verbs and let it go — exactly as Zen does, through the same code.
//!
//! **What the conversation is connected to is its MCP session's**, held on
//! it under [`key`] ([`connected`], [`hold`]): the client's state, never the
//! world's, gone when the session ends. The world keeps what is real — the
//! devices and what is known of them — the same for everyone.
//!
//! Each tool names its `world`, so the cluster sends it to the member that
//! runs that world: the one in the house, whose agents reach the devices, and
//! the one that holds the session's connection.
//!
//! **For the estate's admins.** A terminal works real things in the house and
//! reads its machines; a person on the role table who is not an admin is told
//! so ([`engine`]).
//!
//! | Module | Tool |
//! |---|---|
//! | [`list`] | `home_terminal_list` — every terminal, and what the session is connected to |
//! | [`connect`] | `home_terminal_connect` — connect, and read its verbs |
//! | [`act`] | `home_terminal_act` — one verb on the connection |
//! | [`disconnect`] | `home_terminal_disconnect` — let it go |

pub mod act;
pub mod connect;
pub mod disconnect;
pub mod list;

use std::future::Future;
use std::sync::Arc;

use mcp_server::Call;
use serde_json::{json, Value};
use web::auth::Role;

use super::Answer;
use crate::api::{now_ms, Authored};
use crate::engine::runtime::Runtime;
use crate::identity::identify;

/// What a caller who is not an admin is told.
pub const ADMINS_ONLY: &str = "the house's terminals are for the estate's admins";

/// What a member running no engine answers.
pub const NO_ENGINE: &str = "this member runs no engine, so it reaches no terminal";

/// One house tool: answered from the call, whose session holds the
/// connection.
pub trait Tool {
    const NAME: &'static str;
    fn definition() -> Value;
    fn call(
        s: &Arc<Authored>,
        call: &Call<Authored>,
        args: &Value,
    ) -> impl Future<Output = Answer> + Send;
}

/// The house tools, by name.
pub const NAMES: [&str; 4] = [
    list::List::NAME,
    connect::Connect::NAME,
    act::Act::NAME,
    disconnect::Disconnect::NAME,
];

/// Run house tool `name` for `call`.
pub async fn call(s: &Arc<Authored>, call: &Call<Authored>, name: &str, args: &Value) -> Answer {
    match name {
        list::List::NAME => list::List::call(s, call, args).await,
        connect::Connect::NAME => connect::Connect::call(s, call, args).await,
        act::Act::NAME => act::Act::call(s, call, args).await,
        disconnect::Disconnect::NAME => disconnect::Disconnect::call(s, call, args).await,
        other => Answer::error(format!("there is no tool `{other}`")),
    }
}

/// The `world` argument's schema.
pub fn world_schema() -> Value {
    json!({
        "type": "string",
        "description": "The world whose house it is, by its id: `moon` for Zen's."
    })
}

/// The engine, for a caller who may work the house's terminals — or why
/// they may not.
pub fn engine(s: &Arc<Authored>, call: &Call<Authored>) -> Result<Arc<Runtime>, String> {
    let id = identify(&call.headers)
        .map_err(|_| "sign in to reach the house's terminals".to_string())?;
    if !s.roles.of(Some(&id)).at_least(Role::Admin) {
        return Err(ADMINS_ONLY.into());
    }
    s.runtime.clone().ok_or_else(|| NO_ENGINE.to_string())
}

/// What a session's connection in `world` is held under.
pub fn key(world: &str) -> String {
    format!("home_terminal:{world}")
}

/// The terminal `call`'s session is connected to in `world`.
pub fn connected<'a>(call: &'a Call<Authored>, world: &str) -> Option<&'a str> {
    call.session.held(&key(world)).filter(|t| !t.is_empty())
}

/// Hold `terminal` as `call`'s session's connection in `world` — or, given
/// `None`, let it go.
pub fn hold(call: &Call<Authored>, world: &str, terminal: Option<&str>) -> Result<(), String> {
    call.store
        .hold(
            &call.session_id,
            &call.session,
            &key(world),
            terminal.unwrap_or_default(),
            now_ms(),
        )
        .map_err(|e| format!("the connection could not be kept on this session: {e}"))
}

#[cfg(test)]
mod tests {
    use mcp_server::{Client, HeldStore, Session, Store};

    use super::*;

    /// **A session's connection is held per world, on the session**, and let
    /// go by holding nothing.
    #[test]
    fn a_connection_is_held_per_world_on_the_session() {
        assert_eq!(key("moon"), "home_terminal:moon");
        let store = HeldStore::default();
        let id = "who:o:claude-code:agg-1";
        let s = Session::new("o", Client::ClaudeCode, "2026-07-28", 0);
        store.hold(id, &s, &key("moon"), "the lights", 1).unwrap();
        let held = store
            .ensure(id, "o", Client::ClaudeCode, "2026-07-28", 2)
            .unwrap();
        assert_eq!(held.held(&key("moon")), Some("the lights"));
        assert_eq!(held.held(&key("earth")), None);
        store.hold(id, &held, &key("moon"), "", 3).unwrap();
        let gone = store
            .ensure(id, "o", Client::ClaudeCode, "2026-07-28", 4)
            .unwrap();
        assert_eq!(gone.held(&key("moon")), None);
    }
}
