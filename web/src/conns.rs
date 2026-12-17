//! How many connections an entrance holds open, and for whom.
//!
//! A connection costs a task and a socket for as long as it stays open, so one
//! client opening hundreds and sending slowly — or nothing — could hold the
//! gateway's sockets on its own. Each entrance admits a connection only while:
//!
//! - it holds fewer than [`TOTAL`] in all, and
//! - the peer holds fewer than [`PER_PEER`] — an IPv4 address or an IPv6 /64,
//!   as bans are kept.
//!
//! **A Cloudflare edge has no per-peer cap**: it carries many visitors over
//! its connections, so its count says nothing about any one of them (the
//! guard limits each visitor it names). **The estate's own peers — loopback,
//! the LAN — are never refused**: a member's sockets and the gateway's own
//! calls must not be turned away by a stranger's flood, so they are not
//! counted either.
//!
//! A connection refused is closed at once, before any byte is read.

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::guard::bans::Key;
use crate::guard::client_ip::{is_cloudflare, is_local};

/// The most connections one entrance holds open from outside the estate.
pub const TOTAL: usize = 8_192;
/// The most one peer outside Cloudflare and the estate holds open at once.
pub const PER_PEER: u32 = 32;

#[derive(Default)]
struct Held {
    total: usize,
    per: HashMap<Key, u32>,
}

/// The connections an entrance holds open.
#[derive(Default)]
pub struct Conns {
    held: Mutex<Held>,
}

/// One connection admitted; it is counted until this is dropped.
pub struct Admitted {
    conns: Option<(Arc<Conns>, Option<Key>)>,
}

impl Drop for Admitted {
    fn drop(&mut self) {
        if let Some((conns, key)) = self.conns.take() {
            let mut held = conns.lock();
            held.total -= 1;
            if let Some(key) = key {
                if let Some(n) = held.per.get_mut(&key) {
                    *n -= 1;
                    if *n == 0 {
                        held.per.remove(&key);
                    }
                }
            }
        }
    }
}

impl Conns {
    fn lock(&self) -> MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Admit a connection from `peer`, or `None` when the entrance or the peer
    /// is at its cap.
    pub fn admit(self: &Arc<Self>, peer: IpAddr) -> Option<Admitted> {
        if is_local(peer) {
            return Some(Admitted { conns: None });
        }
        let key = (!is_cloudflare(peer)).then(|| Key::of(peer));
        let mut held = self.lock();
        if held.total >= TOTAL {
            return None;
        }
        if let Some(key) = key {
            let n = held.per.entry(key).or_insert(0);
            if *n >= PER_PEER {
                return None;
            }
            *n += 1;
        }
        held.total += 1;
        Some(Admitted {
            conns: Some((self.clone(), key)),
        })
    }

    /// How many connections are held open, in all.
    pub fn open(&self) -> usize {
        self.lock().total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    /// **One peer holds at most [`PER_PEER`]**; another is still admitted,
    /// and a connection closed makes room again.
    #[test]
    fn a_peer_holds_at_most_its_cap() {
        let conns = Arc::new(Conns::default());
        let held: Vec<Admitted> = (0..PER_PEER)
            .map(|_| conns.admit(ip("198.51.100.7")).unwrap())
            .collect();
        assert!(conns.admit(ip("198.51.100.7")).is_none());
        let other = conns.admit(ip("198.51.100.8"));
        assert!(other.is_some());
        assert_eq!(conns.open(), PER_PEER as usize + 1);
        drop(held.into_iter().next());
        assert!(conns.admit(ip("198.51.100.7")).is_some());
    }

    /// **An IPv6 peer is its /64**: a fresh address in it is the same peer.
    #[test]
    fn an_ipv6_peer_is_its_64() {
        let conns = Arc::new(Conns::default());
        let _held: Vec<Admitted> = (0..PER_PEER)
            .map(|i| {
                conns
                    .admit(ip(&format!("2001:db8:1:2::{:x}", i + 1)))
                    .unwrap()
            })
            .collect();
        assert!(conns.admit(ip("2001:db8:1:2::ffff")).is_none());
        assert!(conns.admit(ip("2001:db8:1:3::1")).is_some());
    }

    /// **A Cloudflare edge has no per-peer cap, and the LAN is never counted.**
    #[test]
    fn an_edge_and_the_estate_are_not_capped_per_peer() {
        let conns = Arc::new(Conns::default());
        let _edge: Vec<Admitted> = (0..PER_PEER * 4)
            .map(|_| conns.admit(ip("172.68.10.4")).unwrap())
            .collect();
        assert_eq!(conns.open(), PER_PEER as usize * 4);
        let _lan: Vec<Admitted> = (0..PER_PEER * 4)
            .map(|_| conns.admit(ip("192.168.1.3")).unwrap())
            .collect();
        assert_eq!(
            conns.open(),
            PER_PEER as usize * 4,
            "the LAN is not counted"
        );
    }

    /// **Past [`TOTAL`] nobody new from outside is admitted, but the estate
    /// still is.**
    #[test]
    fn past_the_total_only_the_estate_is_admitted() {
        let conns = Arc::new(Conns::default());
        let _full: Vec<Admitted> = (0..TOTAL)
            .map(|_| conns.admit(ip("172.68.10.4")).unwrap())
            .collect();
        assert!(conns.admit(ip("172.68.10.5")).is_none());
        assert!(conns.admit(ip("203.0.113.9")).is_none());
        assert!(conns.admit(ip("127.0.0.1")).is_some());
        assert!(conns.admit(ip("192.168.1.3")).is_some());
    }
}
