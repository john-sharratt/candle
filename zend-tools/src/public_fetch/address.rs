//! Which addresses a fetch may reach: the public internet, and nothing on
//! this host or the local network.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use super::error::FetchError;
use crate::grants::Grants;
use crate::net;

/// Whether `url_str` names this host or a private address literally, or is no
/// URL at all. A name is judged when it is resolved ([`public_addresses`]).
pub fn is_private_url(url_str: &str) -> bool {
    let Ok(parsed) = url::Url::parse(url_str) else {
        return true;
    };
    let host = parsed.host_str().unwrap_or("");
    if host == "localhost" || host == "127.0.0.1" || host == "::1" {
        return true;
    }
    if let Ok(ip) = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .parse::<IpAddr>()
    {
        return is_private_ip(ip);
    }
    false
}

/// Whether `ip` addresses this host, the local network, or anything else that
/// is not the public internet — the addresses a fetch may not reach.
pub fn is_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_private_v4(v4),
        IpAddr::V6(v6) => is_private_v6(v6),
    }
}

fn is_private_v4(v4: Ipv4Addr) -> bool {
    let [a, b, c, _] = v4.octets();
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_broadcast()
        || v4.is_documentation()
        || v4.is_unspecified()
        || v4.is_multicast()
        // 0.0.0.0/8 — "this network"; reaches the host itself.
        || a == 0
        // 100.64.0.0/10 — carrier-grade NAT, a private range.
        || (a == 100 && (64..128).contains(&b))
        // 192.0.0.0/24 — protocol assignments, a NAT64 gateway's among them.
        || (a == 192 && b == 0 && c == 0)
        // 192.88.99.0/24 — the 6to4 relays.
        || (a == 192 && b == 88 && c == 99)
        // 198.18.0.0/15 — benchmarking.
        || (a == 198 && (b == 18 || b == 19))
        // 240.0.0.0/4 — reserved.
        || a >= 240
}

fn is_private_v6(v6: Ipv6Addr) -> bool {
    // An IPv4 address carried in IPv6 is judged as the IPv4 address it is:
    // `::ffff:127.0.0.1` is loopback, whatever family it arrives in, and so is
    // what a NAT64 or a 6to4 path would turn into it.
    if let Some(v4) = carried_v4(v6) {
        return is_private_v4(v4);
    }
    let s = v6.segments();
    v6.is_loopback()
        || v6.is_unspecified()
        // ff00::/8 — multicast.
        || v6.is_multicast()
        // fc00::/7 — unique local.
        || (s[0] & 0xfe00) == 0xfc00
        // fe80::/10 — link local, and fec0::/10 — site local, which it was
        // before unique local addresses.
        || (s[0] & 0xff80) == 0xfe80
        // 64:ff9b:1::/48 — NAT64 inside one network.
        || (s[0] == 0x0064 && s[1] == 0xff9b)
        // 2001::/32 — Teredo, which tunnels to an address it obscures.
        || (s[0] == 0x2001 && s[1] == 0)
        // 2001:db8::/32 — documentation.
        || (s[0] == 0x2001 && s[1] == 0x0db8)
}

/// The IPv4 address `v6` carries, and a translator or tunnel would send to:
/// mapped (`::ffff:a.b.c.d`), compatible (`::a.b.c.d`), NAT64's well-known
/// prefix (`64:ff9b::a.b.c.d`), or 6to4 (`2002:aabb:ccdd::`).
fn carried_v4(v6: Ipv6Addr) -> Option<Ipv4Addr> {
    let s = v6.segments();
    let of = |hi: u16, lo: u16| Ipv4Addr::from((u32::from(hi) << 16) | u32::from(lo));
    match s {
        [0, 0, 0, 0, 0, 0xffff, hi, lo] => Some(of(hi, lo)),
        // `::` and `::1` are IPv6's own.
        [0, 0, 0, 0, 0, 0, 0, 0 | 1] => None,
        [0, 0, 0, 0, 0, 0, hi, lo] => Some(of(hi, lo)),
        [0x0064, 0xff9b, 0, 0, 0, 0, hi, lo] => Some(of(hi, lo)),
        [0x2002, hi, lo, ..] => Some(of(hi, lo)),
        _ => None,
    }
}

/// The public address to fetch `host:port` from: resolved here, refused when
/// any address it resolves to is private.
///
/// Every address is checked, not the first, because the connection may use any
/// of them; and the caller pins the fetch to the address returned, so the host
/// cannot answer this check with a public address and the connection with a
/// private one.
pub(super) fn public_address(
    grants: Grants,
    host: &str,
    port: u16,
) -> Result<SocketAddr, FetchError> {
    let ips = public_addresses(grants, host)?;
    Ok(SocketAddr::new(ips[0], port))
}

/// Every address `host` resolves to — never empty — refused when any is
/// private.
pub(super) fn public_addresses(grants: Grants, host: &str) -> Result<Vec<IpAddr>, FetchError> {
    let ips = match host.parse::<IpAddr>() {
        Ok(ip) => vec![ip],
        Err(_) => net::lookup_host(grants, host)
            .map_err(|e| FetchError::FetchFailed(format!("{host}: {e}")))?,
    };
    // The address is not said: which one an internal name has is not the
    // caller's to learn by asking.
    if let Some(ip) = ips.iter().find(|ip| is_private_ip(**ip)) {
        tracing::info!(host, %ip, "a fetch of a private or local address was refused");
        return Err(FetchError::UrlBlocked(format!(
            "{host} resolves to a private or local address"
        )));
    }
    if ips.is_empty() {
        return Err(FetchError::FetchFailed(format!(
            "{host} resolved to no address"
        )));
    }
    Ok(ips)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grants::Capability;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    /// Every spelling of "this host or the local network" is private,
    /// including an IPv4 address carried in IPv6.
    #[test]
    fn every_local_range_is_private() {
        for s in [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.0.5",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "0.1.2.3",
            "255.255.255.255",
            "::1",
            "::",
            "::ffff:127.0.0.1",
            "::ffff:192.168.0.5",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "192.0.0.170",
            "192.88.99.1",
            "198.18.0.1",
            "198.19.255.255",
            "224.0.0.1",
            "239.255.255.250",
            "240.0.0.1",
            "ff02::1",
            "fec0::1",
            "2001:db8::1",
            "2001:0:4136:e378::1",
            "64:ff9b:1::a00:1",
        ] {
            assert!(is_private_ip(ip(s)), "{s} was treated as public");
        }
        for s in [
            "8.8.8.8",
            "1.1.1.1",
            "2606:4700::1111",
            "100.128.0.1",
            "192.0.1.1",
            "192.88.98.1",
            "198.17.0.1",
            "198.20.0.1",
            "223.255.255.254",
            "2001:4860:4860::8888",
        ] {
            assert!(!is_private_ip(ip(s)), "{s} was treated as private");
        }
    }

    /// **An address that carries an IPv4 one is judged as it**, by each way
    /// one is carried: NAT64, 6to4, compatible and mapped.
    #[test]
    fn a_carried_address_is_judged_as_the_one_it_carries() {
        for (private, public) in [
            ("64:ff9b::7f00:1", "64:ff9b::808:808"),
            ("2002:c0a8:5::1", "2002:808:808::1"),
            ("::10.0.0.1", "::8.8.8.8"),
            ("::ffff:10.0.0.1", "::ffff:8.8.8.8"),
        ] {
            assert!(is_private_ip(ip(private)), "{private}");
            assert!(!is_private_ip(ip(public)), "{public}");
        }
    }

    /// **A name that resolves to a private address is refused**, not only a
    /// literal one — `localhost` is the name every resolver answers locally.
    #[test]
    fn a_name_resolving_to_a_private_address_is_refused() {
        let net = Grants::NONE.with(Capability::Network);
        assert!(matches!(
            public_addresses(net, "localhost"),
            Err(FetchError::UrlBlocked(_))
        ));
        // Refused by name, and never told the address it has.
        assert_eq!(
            public_addresses(net, "localhost").unwrap_err().to_string(),
            "URL blocked: localhost resolves to a private or local address"
        );
        assert!(matches!(
            public_addresses(net, "192.168.0.5"),
            Err(FetchError::UrlBlocked(_))
        ));
        assert_eq!(public_addresses(net, "8.8.8.8").unwrap(), [ip("8.8.8.8")]);
    }
}
