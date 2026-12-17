//! The origin lock: a public request must come through Cloudflare.
//!
//! Every public name is proxied by Cloudflare, whose WAF, rate limits and bot
//! rules are the estate's first defence — and all of it is skipped by a client
//! that talks to the origin's address directly, which a DNS-only name
//! publishes. So a request whose peer is neither a Cloudflare edge nor the
//! estate's own is refused, except on the routes that are meant to be reached
//! directly and authenticate themselves:
//!
//! - `/v1/cluster/*` — a member dialling in (it proves the group key);
//! - `/gateway/*` — the status page, the bus, upgrades and the GitHub hook,
//!   each behind its own key or an admin's sign-in;
//! - `/.well-known/acme-challenge/*` — the CA validating the DNS-only name.
//!
//! **A Cloudflare address alone is not this estate's Cloudflare.** Every
//! customer's zones and Workers pull from the same edges, so where the gateway
//! has an origin-pull CA (`tls::origin_pull`) an edge is admitted only over a
//! connection that presented the estate's certificate — the one this
//! estate's zones, and no one else's, present.

use std::net::IpAddr;

use super::client_ip::{is_cloudflare, is_local};

/// The routes a client may reach without Cloudflare.
const DIRECT_PREFIXES: [&str; 3] = ["/v1/cluster/", "/gateway/", "/.well-known/acme-challenge/"];

/// How a request came, as the lock reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Came {
    /// Forwarded up by a member, or opened on a member's own socket.
    Forwarded,
    /// Over a connection that presented the estate's origin-pull certificate.
    Pulled,
    /// Over a connection that presented none.
    Plain,
}

/// Whether a request from `peer` for `path`, come as `came`, may be served;
/// `pull_required` when the gateway holds an origin-pull CA.
pub fn admits(peer: IpAddr, path: &str, came: Came, pull_required: bool) -> bool {
    came == Came::Forwarded
        || is_local(peer)
        || (is_cloudflare(peer) && (came == Came::Pulled || !pull_required))
        || path == "/gateway"
        || DIRECT_PREFIXES.iter().any(|p| path.starts_with(p))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn cloudflare_the_lan_and_members_are_admitted_anywhere() {
        assert!(admits(ip("172.68.1.1"), "/", Came::Plain, false));
        assert!(admits(ip("192.168.1.3"), "/mcp", Came::Plain, true));
        assert!(admits(ip("127.0.0.1"), "/auth/login", Came::Plain, true));
        assert!(admits(ip("203.0.113.9"), "/", Came::Forwarded, true));
    }

    #[test]
    fn a_direct_caller_reaches_only_the_self_authenticating_routes() {
        let direct = ip("203.0.113.9");
        let plain = |path| admits(direct, path, Came::Plain, false);
        assert!(!plain("/"));
        assert!(!plain("/mcp"));
        assert!(!plain("/auth/login"));
        assert!(!plain("/oauth/token"));
        assert!(plain("/v1/cluster/zend"));
        assert!(plain("/gateway"));
        assert!(plain("/gateway/status.json"));
        assert!(plain("/gateway/hooks/github"));
        assert!(plain("/.well-known/acme-challenge/tok"));
        assert!(!plain("/.well-known/oauth-authorization-server"));
    }

    /// **With an origin-pull CA, an edge is admitted only over a pulled
    /// connection** — another account's zone or Worker comes from the same
    /// edges with no certificate; the self-authenticating routes still answer
    /// it.
    #[test]
    fn with_a_pull_ca_an_edge_must_present_the_estates_certificate() {
        let edge = ip("172.68.1.1");
        assert!(admits(edge, "/", Came::Pulled, true));
        assert!(!admits(edge, "/", Came::Plain, true));
        assert!(!admits(edge, "/mcp", Came::Plain, true));
        assert!(admits(edge, "/v1/cluster/zend", Came::Plain, true));
        assert!(admits(
            edge,
            "/.well-known/acme-challenge/tok",
            Came::Plain,
            true
        ));
        assert!(
            !admits(ip("203.0.113.9"), "/", Came::Pulled, true),
            "only an edge"
        );
    }
}
