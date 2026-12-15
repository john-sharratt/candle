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

use std::net::IpAddr;

use super::client_ip::{is_cloudflare, is_local};

/// The routes a client may reach without Cloudflare.
const DIRECT_PREFIXES: [&str; 3] = ["/v1/cluster/", "/gateway/", "/.well-known/acme-challenge/"];

/// Whether a request from `peer` for `path` may be served. `forwarded` is a
/// request a member forwarded up or opened on its own socket.
pub fn admits(peer: IpAddr, path: &str, forwarded: bool) -> bool {
    forwarded
        || is_local(peer)
        || is_cloudflare(peer)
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
        assert!(admits(ip("172.68.1.1"), "/", false));
        assert!(admits(ip("192.168.1.3"), "/mcp", false));
        assert!(admits(ip("127.0.0.1"), "/auth/login", false));
        assert!(admits(ip("203.0.113.9"), "/", true));
    }

    #[test]
    fn a_direct_caller_reaches_only_the_self_authenticating_routes() {
        let direct = ip("203.0.113.9");
        assert!(!admits(direct, "/", false));
        assert!(!admits(direct, "/mcp", false));
        assert!(!admits(direct, "/auth/login", false));
        assert!(!admits(direct, "/oauth/token", false));
        assert!(admits(direct, "/v1/cluster/zend", false));
        assert!(admits(direct, "/gateway", false));
        assert!(admits(direct, "/gateway/status.json", false));
        assert!(admits(direct, "/gateway/hooks/github", false));
        assert!(admits(direct, "/.well-known/acme-challenge/tok", false));
        assert!(!admits(
            direct,
            "/.well-known/oauth-authorization-server",
            false
        ));
    }
}
