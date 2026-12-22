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

/// Autonomous systems one operator announces its cloud from, each group led by
/// the number its clients are compared under. Google's: on 2026-12-20 one
/// sweeper walked from Google Cloud addresses on AS15169, AS19527, AS43515 and
/// AS396982 within twenty minutes, one request fingerprint and a rotating
/// agent, and each network opened actors of its own.
pub const OPERATORS: &[&[u32]] = &[&[15169, 19527, 43515, 396982]];

/// The network a client on autonomous system `asn` is compared on: its
/// operator's lead number, or `asn` itself; 0 unknown.
pub fn network(asn: u32) -> u32 {
    OPERATORS
        .iter()
        .find(|group| group.contains(&asn))
        .map_or(asn, |group| group[0])
}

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

/// A request fingerprint's shape: its first part — method, version, cookie,
/// referer, header count and language — without the hash of the headers'
/// names in their order, which a scanner that shuffles its headers changes
/// on every request.
pub fn shape(ja4h: &str) -> &str {
    ja4h.split('_').next().unwrap_or_default()
}

/// Why two attackers of `a` and `b` are one operator, by what they are: one
/// block; or one request shape and agent; or, for a tool that sends no agent,
/// one whole request fingerprint — the shape alone is too common a tie there,
/// the headers' names in their order beside it are the tool's own.
pub fn resembles(a: &Signature, b: &Signature) -> Option<&'static str> {
    if a.asn == 0 || network(a.asn) != network(b.asn) {
        return None;
    }
    if !a.block.is_empty() && a.block == b.block {
        return Some("same block");
    }
    let (sa, sb) = (shape(&a.ja4h), shape(&b.ja4h));
    if !sa.is_empty() && sa == sb && !a.agent.is_empty() && a.agent == b.agent {
        return Some("same network, request shape and agent");
    }
    if !a.ja4h.is_empty() && a.ja4h == b.ja4h && a.agent.is_empty() && b.agent.is_empty() {
        return Some("same network, request fingerprint and no agent");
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
    if a.asn == 0
        || network(a.asn) != network(b.asn)
        || a_paths.len() < MIN_PATHS
        || b_paths.len() < MIN_PATHS
    {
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
            Some("same network, request shape and agent")
        );
        let d = sig("85.11.168.0/24", 197170, H1, "curl/8.4");
        assert_eq!(resembles(&a, &d), None);
        let e = sig("85.11.167.0/24", 31898, H1, LINUX);
        assert_eq!(resembles(&a, &e), None, "another network");
        assert_eq!(resembles(&sig("x", 0, "", ""), &sig("x", 0, "", "")), None);
    }

    /// **A scanner that shuffles its headers is one operator by its request's
    /// shape and agent**: on 2026-12-19 the Kestrel/2.0 sweeper's 34.96.48.65
    /// opened on one header order and 34.96.50.143, 4 s later on the same
    /// network and agent, on another, and was taken for a new actor with a
    /// budget of its own. Another shape — another header count — or another
    /// agent is still another operator.
    #[test]
    fn a_scanner_shuffling_its_headers_is_one_operator() {
        const KESTREL: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 \
            (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36 Kestrel/2.0";
        const OLD: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 \
            (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36 Kestrel/1.0";
        let first = sig(
            "34.96.48.0/24",
            396982,
            "ge20nn12enus_44b943ad4820_000000000000_000000000000",
            KESTREL,
        );
        let next = sig(
            "34.96.50.0/24",
            396982,
            "ge20nn12enus_fc8f355ccf4d_000000000000_000000000000",
            KESTREL,
        );
        assert_eq!(shape(&first.ja4h), "ge20nn12enus");
        assert_eq!(shape(""), "");
        assert_eq!(
            resembles(&next, &first),
            Some("same network, request shape and agent")
        );
        let fewer = sig(
            "34.96.50.0/24",
            396982,
            "ge20nn110000_44b943ad4820_000000000000_000000000000",
            KESTREL,
        );
        assert_eq!(resembles(&fewer, &first), None, "another shape");
        let older = sig(
            "34.96.50.0/24",
            396982,
            "ge20nn12enus_fc8f355ccf4d_000000000000_000000000000",
            OLD,
        );
        assert_eq!(resembles(&older, &first), None, "another agent");
    }

    /// **A tool that sends no agent is one operator by its whole request
    /// fingerprint**: on 2026-12-21 a webshell prober on Azure opened six
    /// addresses in six blocks from 09:44Z to 20:01Z, each with no user agent
    /// and the one JA4H `ge20nn090000_28ad6989c381`, each asking
    /// `/wp-content/plugins/hellopress/wp_filemanager.php` first, and each
    /// opened an actor of its own and took a budget, 349 tokens. Without an
    /// agent the shape alone is too common a tie; the headers' names in their
    /// order beside it are the tool's own. Another order, an agent on one side
    /// only, or another network is still another operator.
    #[test]
    fn a_tool_sending_no_agent_is_one_operator_by_its_whole_print() {
        const PRINT: &str = "ge20nn090000_28ad6989c381_000000000000_000000000000";
        let first = sig("20.14.183.0/24", 8075, PRINT, "");
        let next = sig("132.196.93.0/24", 8075, PRINT, "");
        assert_eq!(
            resembles(&next, &first),
            Some("same network, request fingerprint and no agent")
        );
        let reordered = sig(
            "132.196.93.0/24",
            8075,
            "ge20nn090000_4f8acc5fb516_000000000000_000000000000",
            "",
        );
        assert_eq!(resembles(&reordered, &first), None, "another order");
        let curl = sig("132.196.93.0/24", 8075, PRINT, "curl/8.5.0");
        assert_eq!(resembles(&curl, &first), None, "an agent on one side");
        assert_eq!(resembles(&first, &curl), None, "an agent on the other");
        let hydra = sig("85.204.70.0/24", 25369, PRINT, "");
        assert_eq!(resembles(&hydra, &first), None, "another network");
        let unprinted = sig("132.196.93.0/24", 8075, "", "");
        assert_eq!(
            resembles(&unprinted, &sig("20.14.183.0/24", 8075, "", "")),
            None
        );
    }

    /// **One operator's autonomous systems are one network**: on 2026-12-20 a
    /// sweeper on Google Cloud opened 34.4.31.135 on AS43515 at 19:43:21Z and
    /// 35.214.30.83 on AS15169 at 19:44:43Z, one fingerprint and agent, and the
    /// second became a new actor that took 64 tokens; 35.219.145.197 on AS43515
    /// carried the print and agent the Kestrel actor's 34.34.247.212 opened
    /// with on AS396982 that morning. Each is now one network with the others;
    /// another operator's numbers, and an unknown one, still are not.
    #[test]
    fn one_operators_networks_are_one() {
        const CHROME: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
            (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36";
        const FIREFOX: &str =
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:148.0) Gecko/20100101 Firefox/148.0";
        const H18: &str = "ge20nr18enus_f3086f80a700_000000000000_000000000000";
        const H15: &str = "ge20nr15enus_554abc72d4a6_000000000000_000000000000";
        assert_eq!(network(15169), 15169);
        assert_eq!(network(19527), 15169);
        assert_eq!(network(43515), 15169);
        assert_eq!(network(396982), 15169);
        assert_eq!(network(8075), 8075);
        assert_eq!(network(0), 0);
        let youtube = sig("34.4.31.0/24", 43515, H18, CHROME);
        let google = sig("35.214.30.0/24", 15169, H18, CHROME);
        assert_eq!(
            resembles(&google, &youtube),
            Some("same network, request shape and agent")
        );
        let kestrel = sig("34.34.247.0/24", 396982, H15, FIREFOX);
        let later = sig("35.219.145.0/24", 43515, H15, FIREFOX);
        assert_eq!(
            resembles(&later, &kestrel),
            Some("same network, request shape and agent")
        );
        let azure = sig("35.214.30.0/24", 8075, H18, CHROME);
        assert_eq!(resembles(&azure, &google), None, "another operator");
        let set = |ps: &[&str]| ps.iter().map(|p| p.to_string()).collect::<HashSet<_>>();
        let list = set(&[
            "/.env",
            "/lib/auth.js",
            "/config.json",
            "/id_rsa",
            "/.env.save",
        ]);
        assert_eq!(same_list(&google, &list, &youtube, &list), Some(1.0));
        assert_eq!(same_list(&azure, &list, &google, &list), None);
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
