//! The household's own public addresses, so the door never bans the people it
//! serves (`docs/gateway_deception.md` §2).
//!
//! A browser at home reaches the gateway through Cloudflare like any visitor,
//! named by the household's public address — not by the LAN address the door
//! already trusts. A page elsewhere that embeds `https://tokera.com/.env`, or
//! any request a household browser is tricked into making, would otherwise ban
//! that address and lock the household out. So the gateway asks Cloudflare's
//! own resolver which address it reaches the internet from, over IPv4 and over
//! IPv6, every [`EVERY`], and a client under either — the IPv4 address, or the
//! IPv6 /64 — is never banned, scored or deceived. The question goes only to
//! Cloudflare, never to a visitor.

use std::net::IpAddr;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use reqwest::Client;

use super::bans::Key;

/// How often the household's addresses are asked for again.
pub const EVERY: Duration = Duration::from_secs(300);
/// How long one ask is waited for.
const WAIT: Duration = Duration::from_secs(10);
/// Cloudflare's resolver over each family; its trace names the caller's address.
const TRACES: [&str; 2] = [
    "https://1.1.1.1/cdn-cgi/trace",
    "https://[2606:4700:4700::1111]/cdn-cgi/trace",
];

/// The household's addresses as last learned, one per family at most.
#[derive(Default)]
pub struct Home {
    keys: RwLock<Vec<Key>>,
}

impl Home {
    /// Whether `client` is the household: its IPv4 address, or in its /64.
    pub fn is(&self, client: IpAddr) -> bool {
        let key = Key::of(client);
        self.keys
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&key)
    }

    /// Take `addrs` as the household's addresses, replacing what was known;
    /// whether that changed them.
    pub fn learn(&self, addrs: &[IpAddr]) -> bool {
        let keys: Vec<Key> = addrs.iter().map(|a| Key::of(*a)).collect();
        let mut held = self.keys.write().unwrap_or_else(|e| e.into_inner());
        let changed = *held != keys;
        *held = keys;
        changed
    }
}

/// The address a Cloudflare trace names: its `ip=` line.
pub fn traced(body: &str) -> Option<IpAddr> {
    body.lines()
        .find_map(|l| l.strip_prefix("ip="))
        .and_then(|ip| ip.trim().parse().ok())
}

/// Ask each trace which address it was reached from; the ones that answered.
async fn ask(http: &Client) -> Vec<IpAddr> {
    let mut found = Vec::new();
    for url in TRACES {
        let body = match http.get(url).send().await {
            Ok(r) => r.text().await.ok(),
            Err(_) => None,
        };
        if let Some(ip) = body.as_deref().and_then(traced) {
            found.push(ip);
        }
    }
    found
}

/// Learn the household's addresses into `home` now and every [`EVERY`] after.
/// An ask that finds nothing keeps what was known: a network blip must not
/// forget the household.
pub async fn keep_learned(home: Arc<Home>) {
    let http = match Client::builder().timeout(WAIT).build() {
        Ok(h) => h,
        Err(e) => {
            tracing::warn!("guard: no client to learn the household's address with: {e}");
            return;
        }
    };
    let mut every = tokio::time::interval(EVERY);
    loop {
        every.tick().await;
        let found = ask(&http).await;
        if found.is_empty() {
            tracing::warn!("guard: the household's public address could not be learned");
            continue;
        }
        if home.learn(&found) {
            tracing::info!(addresses = ?found, "guard: the household's public address");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    /// A trace's `ip=` line is the address, over either family; a body
    /// without one is none.
    #[test]
    fn a_trace_names_the_address_it_was_reached_from() {
        let v4 = "fl=12f34\nh=1.1.1.1\nip=203.0.113.7\nts=1765950000.1\nvisit_scheme=https\n";
        assert_eq!(traced(v4), Some(ip("203.0.113.7")));
        let v6 = "h=[2606:4700:4700::1111]\nip=2001:db8:5:6::9\nloc=AU\n";
        assert_eq!(traced(v6), Some(ip("2001:db8:5:6::9")));
        assert_eq!(traced("h=1.1.1.1\nloc=AU\n"), None);
        assert_eq!(traced("ip=not-an-address\n"), None);
    }

    /// **The household is its IPv4 address and its whole IPv6 /64**, and
    /// nothing before it is learned.
    #[test]
    fn the_household_is_its_address_and_its_64() {
        let home = Home::default();
        assert!(!home.is(ip("203.0.113.7")));
        assert!(home.learn(&[ip("203.0.113.7"), ip("2001:db8:5:6::9")]));
        assert!(!home.learn(&[ip("203.0.113.7"), ip("2001:db8:5:6::9")]));
        assert!(home.is(ip("203.0.113.7")));
        assert!(home.is(ip("::ffff:203.0.113.7")));
        assert!(home.is(ip("2001:db8:5:6::1234")));
        assert!(!home.is(ip("203.0.113.8")));
        assert!(!home.is(ip("2001:db8:5:7::9")));
        assert!(home.learn(&[ip("198.51.100.1")]));
        assert!(
            !home.is(ip("203.0.113.7")),
            "a new address replaces the old"
        );
        assert!(home.is(ip("198.51.100.1")));
    }
}
