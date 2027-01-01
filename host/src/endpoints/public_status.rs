//! What `/v1/status` says to whom.
//!
//! The whole body names the process's insides: the sockets and leases of its
//! cluster, the file it is reading, what its scheduler holds. It is a user's,
//! and a program's that asks this process itself — keep, a load run, an
//! operator at a shell. A caller the gateway relays and names nobody is a
//! visitor whose page has not offered them the sign-in yet, and gets what that
//! page draws: whether each tenant is ready, how far its load is, and the
//! build. The fields are chosen here by name, so what a tenant adds to its
//! line stays out.

use axum::http::{Extensions, HeaderMap};
use serde_json::{json, Map, Value};
use web::auth::gateways::from_gateway;
use web::auth::{Role, Roles};
use web::cluster::ClusterPeer;

use crate::access::role;

/// What a load says to anyone: its steps and how far they are — never the item
/// in hand, which is a file's or a character's name.
const LOAD: &[&str] = &[
    "current",
    "label",
    "progress",
    "completed",
    "completed_labels",
    "progressed",
    "total",
    "unit",
    "elapsed_ms",
    "waiting_for",
];

/// `body`, as the caller of a request with `headers` and `extensions` may read
/// it under `roles`.
pub fn for_caller(
    body: Value,
    headers: &HeaderMap,
    extensions: &Extensions,
    roles: &Roles,
) -> Value {
    let relayed = extensions.get::<ClusterPeer>().is_some() || from_gateway(headers);
    if !relayed || role(headers, roles).at_least(Role::User) {
        return body;
    }
    visitors(&body)
}

/// The body a visitor reads.
fn visitors(body: &Value) -> Value {
    let tenants: Map<String, Value> = body["tenants"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(name, line)| {
            let mut kept = json!({
                "state": line["state"],
                "loading": load(&line["loading"]),
            });
            if let Some(wait) = line.get("quorum_wait") {
                kept["quorum_wait"] = load(wait);
            }
            (name.clone(), kept)
        })
        .collect();
    json!({
        "state": body["state"],
        "started_at_ms": body["started_at_ms"],
        "build": body["build"],
        "engine_connected": body["engine_connected"],
        "loading": load(&body["loading"]),
        "tenants": tenants,
    })
}

/// A load's [`LOAD`] fields, or `null` for none.
fn load(view: &Value) -> Value {
    let Some(view) = view.as_object() else {
        return Value::Null;
    };
    LOAD.iter()
        .filter_map(|f| Some((f.to_string(), view.get(*f)?.clone())))
        .collect::<Map<_, _>>()
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    use axum::http::HeaderValue;
    use web::auth::gateways::{GATEWAY_HOP, GATEWAY_HOP_VALUE};

    fn roles() -> Roles {
        serde_yaml::from_str("people:\n  - sub: friend\n    role: user\n").unwrap()
    }

    fn body() -> Value {
        let load = json!({
            "current": "reading", "label": "Reading", "progress": 0.5,
            "completed": ["model"], "completed_labels": ["Loading model"],
            "progressed": 1, "total": 2, "unit": "files", "detail": "notes/a.md",
            "elapsed_ms": 9, "prefill_tokens": 3, "prefill_tps": 1.5, "waiting_for": [],
        });
        json!({
            "state": "loading", "started_at_ms": 7, "build": "b", "engine_connected": true,
            "detail": "Reading — notes/a.md", "model": {"name": "m"}, "loading": load,
            "tenants": {
                "zend": {"state": "loading", "loading": load, "maintenance": {"segments": 4},
                         "ingest_backlog": {"last_item": "notes/a.md"}},
                "npcd": {"state": "ready", "loading": null, "quorum_wait": load},
            },
            "cluster": {"apps": {}}, "blocking_pool": {"waiting_ms": null},
        })
    }

    fn headers(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
        pairs
            .iter()
            .map(|(k, v)| (k.parse().unwrap(), HeaderValue::from_static(v)))
            .collect()
    }

    fn on_socket() -> Extensions {
        let mut e = Extensions::new();
        e.insert(ClusterPeer { cluster: 0 });
        e
    }

    /// **A visitor reads that it is up, how far it is, and nothing it holds**
    /// — exactly, whether the gateway relays them over a member's socket or to
    /// the configured address, and a guest as somebody nobody named.
    #[test]
    fn a_visitor_reads_what_the_loading_page_draws() {
        let load = json!({
            "current": "reading", "label": "Reading", "progress": 0.5,
            "completed": ["model"], "completed_labels": ["Loading model"],
            "progressed": 1, "total": 2, "unit": "files", "elapsed_ms": 9, "waiting_for": [],
        });
        let want = json!({
            "state": "loading", "started_at_ms": 7, "build": "b", "engine_connected": true,
            "loading": load,
            "tenants": {
                "zend": {"state": "loading", "loading": load},
                "npcd": {"state": "ready", "loading": null, "quorum_wait": load},
            },
        });
        let marked = (GATEWAY_HOP, GATEWAY_HOP_VALUE);
        let guest = [
            ("x-tokera-user", "someone"),
            ("x-tokera-provider", "google"),
        ];
        for (h, e) in [
            (headers(&[]), on_socket()),
            (headers(&[marked]), Extensions::new()),
            (headers(&guest), on_socket()),
        ] {
            assert_eq!(for_caller(body(), &h, &e, &roles()), want);
        }
    }

    /// A user reads the whole of it through the gateway, and so does a program
    /// that asks the process itself, as keep does.
    #[test]
    fn a_user_and_a_program_on_the_port_read_it_whole() {
        let friend = [("x-tokera-user", "friend"), ("x-tokera-provider", "google")];
        assert_eq!(
            for_caller(body(), &headers(&friend), &on_socket(), &roles()),
            body()
        );
        let keep = headers(&[("host", "192.168.1.2:8081")]);
        assert_eq!(
            for_caller(body(), &keep, &Extensions::new(), &roles()),
            body()
        );
    }
}
