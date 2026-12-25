//! Which peers may name the caller.
//!
//! The gateway signs people in and forwards who they are on `x-tokera-*`
//! ([`super::forwarded`]). It strips any identity a client sends and sets its
//! own, but that protects only requests that pass through it. A daemon listens
//! on a LAN address, and any machine that can reach that port directly could
//! otherwise send `x-tokera-email` naming an admin. So a server that reads the
//! headers believes them only from a trusted peer — loopback, the address it
//! binds, and each named gateway — and clears them from anyone else.
//!
//! **An address is not enough**: a browser on a trusted machine has it too. A
//! page elsewhere cannot send these headers across origins, but one whose own
//! name is re-pointed at this server (DNS rebinding) is on the same origin as
//! it, and may set any header a script may. So a trusted peer is believed only
//! when the request is one such a page cannot make ([`Gateways::believes`]):
//! the gateway's own hop, marked by a header no script may set
//! ([`GATEWAY_HOP`]), or one addressed to this server by a name of its own
//! ([`names_server`]) that no browser sent ([`browser_sent`]).

use std::fmt::{self, Display, Formatter};
use std::iter;
use std::net::IpAddr;

use axum::http::{header, HeaderMap};

use crate::config::host_name;

/// The header the gateway marks a request it forwards to a configured upstream
/// with ([`crate::proxy`]). Browsers let no script set a `Sec-` header, so a
/// request carrying it was not made by a page — though a visitor's `Origin` and
/// `Sec-Fetch-Site`, which the gateway passes on, say a browser began it.
pub const GATEWAY_HOP: &str = "sec-tokera-gateway";
pub const GATEWAY_HOP_VALUE: &str = "1";

/// Whether `headers` are the gateway's own hop ([`GATEWAY_HOP`]).
pub fn from_gateway(headers: &HeaderMap) -> bool {
    headers
        .get(GATEWAY_HOP)
        .is_some_and(|v| v.as_bytes() == GATEWAY_HOP_VALUE.as_bytes())
}

/// Whether a browser sent `headers` for a page: it says where the page is from.
pub fn browser_sent(headers: &HeaderMap) -> bool {
    headers.contains_key(header::ORIGIN) || headers.contains_key("sec-fetch-site")
}

/// Whether the `Host` of `headers` is this server's own and not a name somebody
/// else could point at it: an address, `localhost` or a name under it, or one
/// `served` says it serves. No `Host` names nobody.
pub fn names_server(headers: &HeaderMap, served: impl Fn(&str) -> bool) -> bool {
    let Some(host) = headers.get(header::HOST).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let name = host_name(host);
    name.parse::<IpAddr>().is_ok()
        || name == "localhost"
        || name.ends_with(".localhost")
        || served(&name)
}

/// The peers whose `x-tokera-*` headers may be believed: loopback, the address
/// the server binds, and each named gateway. The gateway on the same box connects
/// from the bound address itself, so that is trusted by default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Gateways(Vec<IpAddr>);

impl Gateways {
    pub fn new(bind: IpAddr, gateways: &[IpAddr]) -> Self {
        let mut peers: Vec<IpAddr> = Vec::new();
        for ip in iter::once(bind).chain(gateways.iter().copied()) {
            let ip = canonical(ip);
            if !ip.is_unspecified() && !peers.contains(&ip) {
                peers.push(ip);
            }
        }
        Self(peers)
    }

    /// Whether what `headers`, from `peer`, say of the caller is believed: the
    /// peer is trusted, and the request is the gateway's hop, or is addressed
    /// to this server by its own name — `served` says which names it serves —
    /// and no browser sent it.
    pub fn believes(
        &self,
        peer: IpAddr,
        headers: &HeaderMap,
        served: impl Fn(&str) -> bool,
    ) -> bool {
        self.trusts(peer)
            && (from_gateway(headers) || (names_server(headers, served) && !browser_sent(headers)))
    }

    /// Whether `peer` is one of the trusted addresses.
    pub fn trusts(&self, peer: IpAddr) -> bool {
        let peer = canonical(peer);
        peer.is_loopback() || self.0.contains(&peer)
    }

    /// The trusted addresses, loopback aside.
    pub fn peers(&self) -> &[IpAddr] {
        &self.0
    }
}

impl Display for Gateways {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("loopback")?;
        for ip in &self.0 {
            write!(f, ", {ip}")?;
        }
        Ok(())
    }
}

/// An IPv4 peer seen on a dual-stack socket arrives as `::ffff:a.b.c.d`.
pub fn canonical(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(ip, IpAddr::V4),
        v4 => v4,
    }
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderValue;

    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    /// **A page in a browser on a trusted machine is not believed**, whatever
    /// it sends: not under a name re-pointed at this server, and not under one
    /// of its own. The gateway's hop is, with the visitor's browser headers on
    /// it, and so is a program on the machine addressing it by its own name.
    #[test]
    fn a_trusted_peer_is_believed_only_where_no_page_can_ask() {
        let gw = Gateways::new(ip("192.168.0.5"), &[]);
        let served = |name: &str| name == "code.tokera.com";
        let believed = |peer: &str, pairs: &[(&'static str, &'static str)]| {
            let mut h = HeaderMap::new();
            for (k, v) in pairs {
                h.insert(*k, HeaderValue::from_static(v));
            }
            gw.believes(ip(peer), &h, served)
        };
        let origin = ("origin", "https://code.tokera.com");
        let site = ("sec-fetch-site", "same-origin");
        let hop = (GATEWAY_HOP, GATEWAY_HOP_VALUE);
        for host in [
            "127.0.0.1:8081",
            "192.168.0.5:8081",
            "[::1]:8081",
            "localhost:8081",
            "zend.localhost",
            "code.tokera.com",
        ] {
            assert!(believed("127.0.0.1", &[("host", host)]), "{host}");
            assert!(!believed("127.0.0.1", &[("host", host), site]), "{host}");
            assert!(!believed("127.0.0.1", &[("host", host), origin]), "{host}");
            assert!(believed(
                "192.168.0.5",
                &[("host", host), site, origin, hop]
            ));
            assert!(!believed("192.168.0.77", &[("host", host), hop]), "{host}");
        }
        for rebound in ["attacker.example:8081", "localhost.attacker.example", ""] {
            assert!(!believed("127.0.0.1", &[("host", rebound)]), "{rebound}");
        }
        assert!(!believed("127.0.0.1", &[]), "no Host at all");
    }

    /// Loopback, the bound address in either spelling, and each named gateway
    /// are believed; nothing else is.
    #[test]
    fn only_loopback_the_bind_and_named_gateways_are_trusted() {
        let gw = Gateways::new(ip("192.168.0.5"), &[ip("10.0.0.9")]);
        for trusted in [
            "127.0.0.1",
            "::1",
            "192.168.0.5",
            "::ffff:192.168.0.5",
            "10.0.0.9",
        ] {
            assert!(gw.trusts(ip(trusted)), "{trusted}");
        }
        for forger in ["192.168.0.77", "10.0.0.8"] {
            assert!(!gw.trusts(ip(forger)), "{forger}");
        }
        assert_eq!(gw.to_string(), "loopback, 192.168.0.5, 10.0.0.9");
    }

    /// Binding every interface trusts no address for it — only loopback and
    /// the named gateways.
    #[test]
    fn an_unspecified_bind_is_not_a_trusted_peer() {
        let gw = Gateways::new(ip("0.0.0.0"), &[]);
        assert!(!gw.trusts(ip("0.0.0.0")));
        assert!(!gw.trusts(ip("192.168.0.5")));
        assert!(gw.trusts(ip("127.0.0.1")));
        assert!(Gateways::default().trusts(ip("127.0.0.1")));
        assert!(gw.peers().is_empty());
    }
}
