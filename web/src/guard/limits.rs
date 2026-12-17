//! Per-client rate limits: a bucket per client and class, kept while it holds
//! anything worth remembering.
//!
//! Two classes. **Sign-in** — `/auth/*` but `/auth/me`, and `/oauth/*` — is
//! where a credential is presented or a code exchanged, so it is held to a few
//! attempts a minute: enough for a person signing in twice, too few for anyone
//! guessing. **Everything else** allows a page's worth of assets at once and a
//! busy client's steady traffic, an MCP client's tool calls included.
//!
//! **A client is counted as bans count it** ([`Key`]): an IPv4 address, or an
//! IPv6 /64. One subscriber holds a whole /64 and can take a fresh address for
//! every request, so a bucket per IPv6 address would limit nothing.

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Mutex;
use std::time::Instant;

use super::bans::Key;
use super::bucket::{Bucket, Rate};

/// Sign-in and token exchange: 20 at once, then one every six seconds.
pub const SIGN_IN: Rate = Rate {
    capacity: 20.0,
    per_sec: 1.0 / 6.0,
};

/// Everything else: 240 at once, then eight a second.
pub const GENERAL: Rate = Rate {
    capacity: 240.0,
    per_sec: 8.0,
};

/// Buckets kept before the full ones are let go.
const PRUNE_AT: usize = 20_000;
/// Buckets kept at most: past it, after the full ones are let go, every one
/// is, so the table cannot grow with the number of addresses a flood uses.
const MOST: usize = 4 * PRUNE_AT;

/// Which bucket a request is counted in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    SignIn,
    General,
}

impl Class {
    /// The class of a request for `path`.
    pub fn of(path: &str) -> Class {
        let sign_in =
            (path.starts_with("/auth/") && path != "/auth/me") || path.starts_with("/oauth/");
        if sign_in {
            Class::SignIn
        } else {
            Class::General
        }
    }

    pub fn rate(self) -> Rate {
        match self {
            Class::SignIn => SIGN_IN,
            Class::General => GENERAL,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Class::SignIn => "sign-in",
            Class::General => "general",
        }
    }
}

/// Every client's buckets.
#[derive(Default)]
pub struct Limits {
    buckets: Mutex<HashMap<(Key, Class), Bucket>>,
}

impl Limits {
    /// Take one request of `class` for `client` at `now`: `Ok`, or `Err` with
    /// the seconds until the client may ask again.
    pub fn take(&self, client: IpAddr, class: Class, now: Instant) -> Result<(), f64> {
        let rate = class.rate();
        let mut buckets = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        if buckets.len() >= PRUNE_AT {
            // A full bucket is what a client who has not asked lately would
            // be given anyway.
            buckets.retain(|(_, c), b| !b.is_full(c.rate(), now));
            if buckets.len() >= MOST {
                buckets.clear();
            }
        }
        buckets
            .entry((Key::of(client), class))
            .or_insert_with(|| Bucket::full(rate, now))
            .take(rate, now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn sign_in_is_auth_and_oauth_but_who_am_i() {
        assert_eq!(Class::of("/auth/login"), Class::SignIn);
        assert_eq!(Class::of("/auth/callback"), Class::SignIn);
        assert_eq!(Class::of("/oauth/token"), Class::SignIn);
        assert_eq!(Class::of("/oauth/authorize"), Class::SignIn);
        assert_eq!(Class::of("/auth/me"), Class::General);
        assert_eq!(Class::of("/mcp"), Class::General);
        assert_eq!(Class::of("/"), Class::General);
        assert_eq!(Class::of("/authors"), Class::General);
    }

    /// The 21st sign-in attempt at once is refused for six seconds; another
    /// client, and the same client's page loads, are not.
    #[test]
    fn a_client_out_of_sign_ins_is_refused_alone() {
        let limits = Limits::default();
        let t0 = Instant::now();
        let guesser = ip("203.0.113.9");
        for _ in 0..20 {
            assert!(limits.take(guesser, Class::SignIn, t0).is_ok());
        }
        let wait = limits.take(guesser, Class::SignIn, t0).unwrap_err();
        assert!((wait - 6.0).abs() < 1e-9, "{wait}");
        assert!(limits.take(ip("198.51.100.7"), Class::SignIn, t0).is_ok());
        assert!(limits.take(guesser, Class::General, t0).is_ok());
        assert!(limits
            .take(guesser, Class::SignIn, t0 + Duration::from_secs(6))
            .is_ok());
    }

    /// **An IPv6 client is its /64**: a fresh address in it for every guess
    /// shares one bucket; the next /64 has its own.
    #[test]
    fn an_ipv6_client_is_its_64() {
        let limits = Limits::default();
        let t0 = Instant::now();
        for i in 0..20 {
            let a = ip(&format!("2001:db8:7:8::{:x}", i + 1));
            assert!(limits.take(a, Class::SignIn, t0).is_ok());
        }
        assert!(limits
            .take(ip("2001:db8:7:8::ffff"), Class::SignIn, t0)
            .is_err());
        assert!(limits
            .take(ip("2001:db8:7:9::1"), Class::SignIn, t0)
            .is_ok());
    }
}
