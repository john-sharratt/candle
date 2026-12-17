//! When two attacking clients are one operator (`docs/gateway_deception.md`
//! §8a). Every client compared here has already been caught attacking, so a
//! resemblance that would be weak between strangers — a shared network block —
//! is strong between two attackers within a day.

use std::collections::HashSet;
use std::net::IpAddr;

/// What a client looks like, as a link reads it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Signature {
    /// Its IPv4 /24 or IPv6 /48.
    pub block: String,
    /// Its autonomous system; 0 unknown.
    pub asn: u32,
    /// Its request's fingerprint — the client's own, unlike a TLS print
    /// through Cloudflare, which is Cloudflare's.
    pub ja4h: String,
    pub agent: String,
}

/// Paths two clients must each have asked for before their lists are compared.
pub const MIN_PATHS: usize = 5;
/// The share of their paths in common that makes two lists one.
pub const SAME_LIST: f64 = 0.6;

/// `ip`'s block: its /24, or for IPv6 its /48.
pub fn block_of(ip: IpAddr) -> String {
    match ip {
        IpAddr::V4(v4) => {
            let [a, b, c, _] = v4.octets();
            format!("{a}.{b}.{c}.0/24")
        }
        IpAddr::V6(v6) => {
            let s = v6.segments();
            format!("{:x}:{:x}:{:x}::/48", s[0], s[1], s[2])
        }
    }
}

/// Why two attackers of `a` and `b` are one operator, by what they are.
pub fn resembles(a: &Signature, b: &Signature) -> Option<&'static str> {
    if a.asn == 0 || a.asn != b.asn {
        return None;
    }
    if !a.block.is_empty() && a.block == b.block {
        return Some("same block");
    }
    if !a.ja4h.is_empty() && a.ja4h == b.ja4h && !a.agent.is_empty() && a.agent == b.agent {
        return Some("same network, request fingerprint and agent");
    }
    None
}

/// The share of `a`'s and `b`'s paths they have in common.
pub fn overlap(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    let union = a.union(b).count();
    if union == 0 {
        return 0.0;
    }
    a.intersection(b).count() as f64 / union as f64
}

/// Whether two attackers on one network walked one list: each asked
/// [`MIN_PATHS`] or more, and [`SAME_LIST`] of their paths are shared.
pub fn same_list(
    a: &Signature,
    a_paths: &HashSet<String>,
    b: &Signature,
    b_paths: &HashSet<String>,
) -> Option<f64> {
    // The cheap checks first: the overlap hashes every path of both lists.
    if a.asn == 0 || a.asn != b.asn || a_paths.len() < MIN_PATHS || b_paths.len() < MIN_PATHS {
        return None;
    }
    let share = overlap(a_paths, b_paths);
    (share >= SAME_LIST).then_some(share)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(block: &str, asn: u32, ja4h: &str, agent: &str) -> Signature {
        Signature {
            block: block.into(),
            asn,
            ja4h: ja4h.into(),
            agent: agent.into(),
        }
    }

    /// A block is a /24, or an IPv6 /48.
    #[test]
    fn a_block_is_a_24_or_a_48() {
        assert_eq!(block_of("85.11.167.246".parse().unwrap()), "85.11.167.0/24");
        assert_eq!(
            block_of("2001:db8:1:2:3::9".parse().unwrap()),
            "2001:db8:1::/48"
        );
    }

    /// **Two attackers in one block of one network are one**, whatever their
    /// fingerprints — 85.11.167.33 and .246 on 2026-12-16; across blocks it
    /// takes the same fingerprint and agent; another network never.
    #[test]
    fn attackers_resemble_by_block_or_by_print_and_agent() {
        const H1: &str = "ge11nn120000_e88112a9dcc7";
        const H2: &str = "ge20nn100000_ae6366a5c6f3";
        const LINUX: &str = "Mozilla/5.0 (X11; Linux x86_64)";
        const WIN: &str = "Mozilla/5.0 (Windows NT 10.0)";
        let a = sig("85.11.167.0/24", 197170, H1, LINUX);
        let b = sig("85.11.167.0/24", 197170, H2, WIN);
        assert_eq!(resembles(&a, &b), Some("same block"));
        let c = sig("85.11.168.0/24", 197170, H1, LINUX);
        assert_eq!(
            resembles(&a, &c),
            Some("same network, request fingerprint and agent")
        );
        let d = sig("85.11.168.0/24", 197170, H1, "curl/8.4");
        assert_eq!(resembles(&a, &d), None);
        let e = sig("85.11.167.0/24", 31898, H1, LINUX);
        assert_eq!(resembles(&a, &e), None, "another network");
        assert_eq!(resembles(&sig("x", 0, "", ""), &sig("x", 0, "", "")), None);
    }

    /// **One list walked from two addresses of one network is one operator**;
    /// a short or different list is not.
    #[test]
    fn one_list_from_one_network_is_one_operator() {
        let set = |ps: &[&str]| ps.iter().map(|p| p.to_string()).collect::<HashSet<_>>();
        let a = sig("1.2.3.0/24", 7, "", "");
        let b = sig("1.2.9.0/24", 7, "", "");
        let list = set(&[
            "/.env",
            "/.git",
            "/wp-login.php",
            "/info.php",
            "/bak",
            "/adm",
        ]);
        let most = set(&["/.env", "/.git", "/wp-login.php", "/info.php", "/bak", "/x"]);
        assert_eq!(same_list(&a, &list, &b, &most), Some(5.0 / 7.0));
        let other = set(&["/a", "/b", "/c", "/d", "/e"]);
        assert_eq!(same_list(&a, &list, &b, &other), None);
        assert_eq!(same_list(&a, &list, &b, &set(&["/.env"])), None);
        let elsewhere = sig("1.2.9.0/24", 8, "", "");
        assert_eq!(same_list(&a, &list, &elsewhere, &most), None);
    }
}
