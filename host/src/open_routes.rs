//! Every route that answers a caller nobody has named, and why it may
//! (`docs/web_gateway_design.md` §5).
//!
//! [`crate::guard::Api`] makes every route name a role. This is the other half:
//! [`Role::Unauthenticated`] stands only for the routes listed here, method by
//! method, and a table holding any other refuses the start ([`check`]). One
//! router answers on every name the process is reached by, so a route opened
//! for one app's page is open on them all; opening one is an entry in this list
//! and its reason, whichever daemon registers it.

use web::auth::Role;

use crate::guard::Guarded;

/// A route open to everyone, or one that settles who its caller is itself.
pub struct Open {
    pub path: &'static str,
    /// The methods open on it; empty for a mount, which answers every method.
    pub methods: &'static [&'static str],
    /// What makes it safe to answer a caller the gateway did not name.
    pub why: &'static str,
}

const READ: &[&str] = &["GET", "HEAD"];
const MCP: &[&str] = &["POST", "GET", "HEAD", "DELETE"];
const POST: &[&str] = &["POST"];

const NAMES_ITS_CALLER: &str =
    "an MCP server refuses a request that names nobody with the challenge that starts a sign-in";
const MEMBERS_ONLY: &str = "its handler answers a member of the cluster alone";

/// The open routes, the whole of them.
pub const OPEN: &[Open] = &[
    Open {
        path: "/v1/status",
        methods: READ,
        why: "a page polls it before anyone signs in, and keep on its own machine; a visitor \
              reads the short form (`endpoints::public_status`)",
    },
    Open {
        path: "/v1/me",
        methods: READ,
        why: "signed out is its answer, which a page reads to offer the sign-in",
    },
    Open {
        path: "/common/*path",
        methods: READ,
        why: "the assets of the page that offers the sign-in",
    },
    Open {
        path: "/brand/*path",
        methods: READ,
        why: "the assets of the page that offers the sign-in",
    },
    Open {
        path: "/v1/mcp",
        methods: MCP,
        why: NAMES_ITS_CALLER,
    },
    Open {
        path: "/v1/mcp/memory",
        methods: MCP,
        why: NAMES_ITS_CALLER,
    },
    Open {
        path: "/v1/mcp/model",
        methods: POST,
        why: NAMES_ITS_CALLER,
    },
    Open {
        path: "/v1/mcp/diaries",
        methods: POST,
        why: NAMES_ITS_CALLER,
    },
    Open {
        path: "/v1/npc/mcp",
        methods: MCP,
        why: NAMES_ITS_CALLER,
    },
    Open {
        path: "/v1/mcp/worker/continue",
        methods: POST,
        why: MEMBERS_ONLY,
    },
    Open {
        path: "/v1/world/:wid/op",
        methods: POST,
        why: MEMBERS_ONLY,
    },
    Open {
        path: "/v1/prompt/authorize",
        methods: POST,
        why: "its handler answers a member of the cluster or an admin alone",
    },
    Open {
        path: "/v1/deploys/pushed",
        methods: POST,
        why: "its handler answers a gateway of the cluster alone",
    },
    Open {
        path: "/v1/image/link/:iid",
        methods: READ,
        why: "the link carries a signature over the picture and an expiry",
    },
    Open {
        path: "/v1/image/upload",
        methods: &["PUT"],
        why: "the link carries a signature over an expiry, read before the body",
    },
    Open {
        path: "/v1/local",
        methods: &[],
        why: "an effector device presents its own token, and no other identity is read",
    },
];

/// Whether [`OPEN`] lists everything `g` opens: its path, and each method.
pub fn listed(g: &Guarded) -> bool {
    OPEN.iter().any(|o| {
        o.path == g.path
            && o.methods.is_empty() == g.nested
            && g.methods.iter().all(|m| o.methods.contains(m))
    })
}

/// Refuse a table that opens a route [`OPEN`] does not list.
pub fn check(declared: &[Guarded]) -> anyhow::Result<()> {
    match declared
        .iter()
        .find(|g| g.min == Role::Unauthenticated && !listed(g))
    {
        None => Ok(()),
        Some(g) => anyhow::bail!(
            "{} {} is registered for a caller nobody has named, and `host::open_routes::OPEN` does \
             not list it: give it a role, or list it there with what makes it safe",
            g.methods.join("/"),
            g.path
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use cluster::dispatch::{Dispatch, Mirror, Reach};

    fn route(path: &'static str, min: Role, methods: &[&'static str], nested: bool) -> Guarded {
        Guarded {
            path,
            min,
            nested,
            methods: methods.to_vec(),
            dispatch: Dispatch::Any,
            mirror: Mirror::None,
            reach: Reach::Any,
        }
    }

    /// **A route is closed unless the list opens it**: an unlisted path is
    /// refused by name, a route with a role passes whatever its path.
    #[test]
    fn an_open_route_the_list_does_not_name_is_refused() {
        let err = check(&[
            route("/v1/me", Role::Unauthenticated, READ, false),
            route("/v1/new", Role::Unauthenticated, READ, false),
        ])
        .unwrap_err()
        .to_string();
        assert!(err.starts_with("GET/HEAD /v1/new is registered"), "{err}");
        assert!(check(&[route("/v1/new", Role::Guest, READ, false)]).is_ok());
    }

    /// Opening a read opens nothing else on its path: neither a write beside
    /// it, nor a mount answering every method beneath it.
    #[test]
    fn an_entry_opens_its_own_methods_alone() {
        let open = |methods: &[&'static str], nested| {
            check(&[route("/v1/me", Role::Unauthenticated, methods, nested)])
        };
        assert!(open(READ, false).is_ok());
        assert!(open(&["PUT"], false).is_err());
        assert!(open(&["GET", "HEAD", "DELETE"], false).is_err());
        assert!(open(&[], true).is_err());
        assert!(check(&[route("/v1/local", Role::Unauthenticated, &[], true)]).is_ok());
    }
}
