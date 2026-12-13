//! An address in the character's own world, handed to an act that reaches
//! beyond it. `http://local/...` is the world's namespace (`docs/the_effector.md`
//! §5): it is served in-process by the effector router and reached only by
//! `invoke`. No network resolves it, so a fetch or a request to it fails with a
//! name-resolution error that tells the mind nothing. It is refused here
//! instead, before anything is sent, with the act that does reach it.

use reqwest::Url;
use serde_json::{Map, Value};

/// The host the world's own addresses are served under.
const WORLD_HOST: &str = "local";

/// The arguments of the beyond acts that carry an address: a fetch's `url`, a
/// session's `base_url`, a request's `path` when it is a whole address.
const ADDRESSED: [&str; 3] = ["url", "base_url", "path"];

/// Whether `text` is an address in the character's own world.
fn is_worldly(text: &str) -> bool {
    Url::parse(text.trim()).is_ok_and(|u| u.host_str() == Some(WORLD_HOST))
}

/// `Err` naming `invoke` when `args` address the character's own world.
pub fn refuse_worldly(tool: &str, args: &Map<String, Value>) -> Result<(), String> {
    let address = ADDRESSED
        .iter()
        .filter_map(|key| args.get(*key).and_then(Value::as_str))
        .find(|text| is_worldly(text));
    match address {
        Some(address) => Err(format!(
            "`{address}` is a place in this world, not on the network: `{tool}` cannot reach \
             it. `invoke` it, with the fields its station asks for."
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn refused(tool: &str, v: Value) -> Result<(), String> {
        refuse_worldly(tool, v.as_object().unwrap())
    }

    /// **A world address is refused, naming `invoke`**, whichever argument
    /// carries it — the address Jitter sent to `web_fetch` among them.
    #[test]
    fn a_world_address_is_refused_with_the_act_that_reaches_it() {
        assert_eq!(
            refused(
                "web_fetch",
                json!({"url": "http://local/command/order-table~0/report_done"})
            ),
            Err(
                "`http://local/command/order-table~0/report_done` is a place in this world, \
                 not on the network: `web_fetch` cannot reach it. `invoke` it, with the fields \
                 its station asks for."
                    .into()
            )
        );
        assert_eq!(
            refused(
                "http_session_open",
                json!({"base_url": "http://local/command"})
            ),
            Err(
                "`http://local/command` is a place in this world, not on the network: \
                 `http_session_open` cannot reach it. `invoke` it, with the fields its station \
                 asks for."
                    .into()
            )
        );
        assert!(refused(
            "http_request",
            json!({"session_id": "s1", "path": " https://local/here ", "method": "GET"})
        )
        .is_err());
    }

    /// **Everything else passes**: the network, a relative path, a host that
    /// only begins with `local`, an act with no address at all.
    #[test]
    fn an_address_on_the_network_passes() {
        for args in [
            json!({"url": "https://example.com/local"}),
            json!({"url": "http://localhost:8081/"}),
            json!({"url": "http://local.example.com/"}),
            json!({"session_id": "s1", "path": "/report_done", "method": "GET"}),
            json!({"location": "local"}),
            json!({}),
        ] {
            assert_eq!(refused("web_fetch", args.clone()), Ok(()), "{args}");
        }
    }
}
