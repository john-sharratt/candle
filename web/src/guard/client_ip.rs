//! Who a request came from, as the access log and the rate limits read it.
//!
//! Every public name is proxied by Cloudflare (`docs/deployment.md`), so the
//! peer of an ordinary request is a Cloudflare edge, and the visitor is named in
//! `CF-Connecting-IP`. That header is believed **only from a Cloudflare
//! address**: anyone reaching the origin directly can set it, and believed from
//! them it would let one client spread across any number of buckets, or hide in
//! someone else's.

use std::net::IpAddr;
use std::sync::OnceLock;

use axum::http::HeaderMap;

use super::cidr::Cidr;

/// The header Cloudflare names the visitor in.
pub const CF_CONNECTING_IP: &str = "cf-connecting-ip";

/// Cloudflare's published edge ranges (`https://www.cloudflare.com/ips/`).
const CLOUDFLARE: [&str; 22] = [
    "173.245.48.0/20",
    "103.21.244.0/22",
    "103.22.200.0/22",
    "103.31.4.0/22",
    "141.101.64.0/18",
    "108.162.192.0/18",
    "190.93.240.0/20",
    "188.114.96.0/20",
    "197.234.240.0/22",
    "198.41.128.0/17",
    "162.158.0.0/15",
    "104.16.0.0/13",
    "104.24.0.0/14",
    "172.64.0.0/13",
    "131.0.72.0/22",
    "2400:cb00::/32",
    "2606:4700::/32",
    "2803:f800::/32",
    "2405:b500::/32",
    "2405:8100::/32",
    "2a06:98c0::/29",
    "2c0f:f248::/32",
];

fn cloudflare() -> &'static [Cidr] {
    static BLOCKS: OnceLock<Vec<Cidr>> = OnceLock::new();
    BLOCKS.get_or_init(|| CLOUDFLARE.iter().filter_map(|c| Cidr::parse(c)).collect())
}

/// Whether `ip` is a Cloudflare edge.
pub fn is_cloudflare(ip: IpAddr) -> bool {
    let ip = ip.to_canonical();
    cloudflare().iter().any(|c| c.contains(ip))
}

/// How a request reached the gateway.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Via {
    /// Through a Cloudflare edge, which named the visitor.
    Cloudflare,
    /// Straight to the origin.
    Direct,
}

impl Via {
    pub fn name(self) -> &'static str {
        match self {
            Via::Cloudflare => "cloudflare",
            Via::Direct => "direct",
        }
    }
}

/// The visitor behind `peer`: the address Cloudflare names when `peer` is a
/// Cloudflare edge that named one, and `peer` itself otherwise.
///
/// Both are read in their canonical form: a dual-stack socket reports an IPv4
/// peer as `::ffff:a.b.c.d`, and the gateway on the LAN must not read as a
/// stranger for it.
pub fn client_ip(peer: IpAddr, headers: &HeaderMap) -> (IpAddr, Via) {
    let peer = peer.to_canonical();
    if is_cloudflare(peer) {
        let named = headers
            .get(CF_CONNECTING_IP)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<IpAddr>().ok());
        if let Some(ip) = named {
            return (ip.to_canonical(), Via::Cloudflare);
        }
    }
    (peer, Via::Direct)
}

/// Whether `ip` is this estate's own: loopback, the LAN, link-local — the
/// members, the loopback services and the machines themselves.
pub fn is_local(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(a) => a.is_loopback() || a.is_private() || a.is_link_local(),
        IpAddr::V6(a) => {
            a.is_loopback()
                // fc00::/7, unique local
                || (a.segments()[0] & 0xfe00) == 0xfc00
                // fe80::/10, link-local
                || (a.segments()[0] & 0xffc0) == 0xfe80
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    fn naming(who: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(CF_CONNECTING_IP, HeaderValue::from_str(who).unwrap());
        h
    }

    #[test]
    fn every_published_range_parses() {
        assert_eq!(cloudflare().len(), CLOUDFLARE.len());
    }

    /// From a Cloudflare edge, the visitor it names.
    #[test]
    fn a_cloudflare_edge_names_the_visitor() {
        assert_eq!(
            client_ip(ip("172.68.10.4"), &naming("203.0.113.9")),
            (ip("203.0.113.9"), Via::Cloudflare)
        );
        assert_eq!(
            client_ip(ip("2a06:98c1::5"), &naming("2001:db8::1")),
            (ip("2001:db8::1"), Via::Cloudflare)
        );
    }

    /// **From anyone else the header is ignored**: a client reaching the origin
    /// directly cannot name itself someone else.
    #[test]
    fn a_direct_caller_cannot_name_itself() {
        assert_eq!(
            client_ip(ip("198.51.100.7"), &naming("203.0.113.9")),
            (ip("198.51.100.7"), Via::Direct)
        );
    }

    /// A Cloudflare edge that names no one, or garbage, is the edge.
    #[test]
    fn an_edge_that_names_no_one_is_itself() {
        assert_eq!(
            client_ip(ip("162.158.1.1"), &HeaderMap::new()),
            (ip("162.158.1.1"), Via::Direct)
        );
        assert_eq!(
            client_ip(ip("162.158.1.1"), &naming("not an ip")),
            (ip("162.158.1.1"), Via::Direct)
        );
    }

    #[test]
    fn the_estate_is_loopback_and_the_lan() {
        assert!(is_local(ip("127.0.0.1")));
        assert!(is_local(ip("192.168.1.3")));
        assert!(is_local(ip("10.1.2.3")));
        assert!(is_local(ip("::1")));
        assert!(is_local(ip("fd12::1")));
        assert!(is_local(ip("fe80::1")));
        assert!(!is_local(ip("203.0.113.9")));
        assert!(!is_local(ip("2001:db8::1")));
    }

    /// A dual-stack socket's IPv4-mapped peer is read as the IPv4 it carries:
    /// the LAN stays the LAN, an edge stays an edge.
    #[test]
    fn a_mapped_address_is_its_ipv4() {
        assert!(is_local(ip("::ffff:192.168.0.5")));
        assert!(is_local(ip("::ffff:127.0.0.1")));
        assert!(is_cloudflare(ip("::ffff:172.68.10.4")));
        assert!(!is_local(ip("::ffff:203.0.113.9")));
        assert_eq!(
            client_ip(ip("::ffff:172.68.10.4"), &naming("::ffff:203.0.113.9")),
            (ip("203.0.113.9"), Via::Cloudflare)
        );
        assert_eq!(
            client_ip(ip("::ffff:198.51.100.7"), &HeaderMap::new()),
            (ip("198.51.100.7"), Via::Direct)
        );
    }
}
