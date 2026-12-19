//! Credentials minted for one client (`docs/gateway_deception.md` §6):
//! `tkr_` and 32 hex characters, an HMAC of the client and a counter under a
//! key made when the gateway starts. Each one issued is remembered, so a
//! request that carries one later is an alert naming who it was given to.
//! Each client is issued at most [`PER_CLIENT`] in a day: past that its
//! budget is spent, and the deception refuses it plainly.

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use hmac::{Hmac, Mac};
use sha2::Sha256;

use crate::guard::bans::Key;

type HmacSha256 = Hmac<Sha256>;

/// The most tokens one client (an IPv4 address or an IPv6 /64) is issued
/// before its budget is spent.
pub const PER_CLIENT: u32 = 64;
/// How long a client's count is kept without a token issued to it.
const FORGET_AFTER: Duration = Duration::from_secs(24 * 3_600);
/// The most clients counted at once; past it the longest-quiet are dropped.
const COUNTED: usize = 100_000;

/// What every token starts with.
pub const PREFIX: &str = "tkr_";
/// Hex characters after the prefix.
const HEX: usize = 32;
/// The most tokens remembered; past it the oldest are forgotten (their issue
/// is still in the security log).
const REMEMBERED: usize = 200_000;

/// Who a token was issued to, and where.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Issued {
    pub client: IpAddr,
    pub path: String,
}

#[derive(Default)]
struct Book {
    issued: HashMap<String, Issued>,
    order: VecDeque<String>,
    /// Each client's tokens issued, and when its last was.
    per: HashMap<Key, (u32, Instant)>,
}

/// The tokens issued.
pub struct Tokens {
    key: [u8; 32],
    counter: AtomicU64,
    book: Mutex<Book>,
}

impl Default for Tokens {
    /// Tokens under a key made now.
    fn default() -> Tokens {
        let mut key = [0u8; 32];
        rand::fill(&mut key);
        Tokens::with_key(key)
    }
}

impl Tokens {
    fn with_key(key: [u8; 32]) -> Tokens {
        Tokens {
            key,
            counter: AtomicU64::new(0),
            book: Mutex::new(Book::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Book> {
        self.book.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A token for `client`, served at `path`, remembered, counted against
    /// its budget and logged.
    pub fn mint(&self, client: IpAddr, path: &str) -> String {
        self.mint_at(client, path, Instant::now())
    }

    fn mint_at(&self, client: IpAddr, path: &str, now: Instant) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        let mut mac =
            HmacSha256::new_from_slice(&self.key).expect("hmac takes a key of any length");
        mac.update(client.to_string().as_bytes());
        mac.update(&n.to_le_bytes());
        let digest = mac.finalize().into_bytes();
        let hex: String = digest
            .iter()
            .take(HEX / 2)
            .map(|b| format!("{b:02x}"))
            .collect();
        let token = format!("{PREFIX}{hex}");
        let mut book = self.lock();
        book.issued.insert(
            token.clone(),
            Issued {
                client,
                path: path.to_string(),
            },
        );
        book.order.push_back(token.clone());
        while book.order.len() > REMEMBERED {
            if let Some(old) = book.order.pop_front() {
                book.issued.remove(&old);
            }
        }
        let key = Key::of(client);
        let n = match book.per.get(&key) {
            Some((n, last)) if now.duration_since(*last) < FORGET_AFTER => *n,
            _ => 0,
        };
        book.per.insert(key, (n.saturating_add(1), now));
        if book.per.len() > COUNTED {
            book.per
                .retain(|_, (_, last)| now.duration_since(*last) < FORGET_AFTER);
        }
        drop(book);
        tracing::info!(target: "web::guard", client = %client, token, path, "honeytoken issued");
        token
    }

    /// Whether `key` has been issued its [`PER_CLIENT`] tokens within a day
    /// of `now`.
    pub fn spent(&self, key: Key, now: Instant) -> bool {
        matches!(
            self.lock().per.get(&key),
            Some((n, last)) if *n >= PER_CLIENT && now.duration_since(*last) < FORGET_AFTER
        )
    }

    /// Forget the counts of clients issued nothing for a day.
    pub fn sweep(&self, now: Instant) {
        self.lock()
            .per
            .retain(|_, (_, last)| now.duration_since(*last) < FORGET_AFTER);
    }

    /// Who `token` was issued to, while it is remembered.
    pub fn issued(&self, token: &str) -> Option<Issued> {
        self.lock().issued.get(token).cloned()
    }
}

/// Every token-shaped string in `text`: the prefix and 32 hex characters.
pub fn found_in(text: &str) -> Vec<&str> {
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(at) = text[from..].find(PREFIX) {
        let start = from + at;
        let end = start + PREFIX.len() + HEX;
        if let Some(candidate) = text.get(start..end) {
            if candidate[PREFIX.len()..]
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
            {
                found.push(candidate);
            }
        }
        from = start + PREFIX.len();
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    /// **A token is the prefix and 32 hex characters, one of its own each
    /// time**, and names who it was issued to.
    #[test]
    fn a_minted_token_is_unique_and_remembers_its_client() {
        let t = Tokens::with_key([7; 32]);
        let a = t.mint(ip("203.0.113.9"), "/.env");
        let b = t.mint(ip("203.0.113.9"), "/.env");
        assert_ne!(a, b);
        assert!(a.starts_with(PREFIX) && a.len() == PREFIX.len() + HEX);
        assert_eq!(
            t.issued(&a),
            Some(Issued {
                client: ip("203.0.113.9"),
                path: "/.env".into()
            })
        );
        assert_eq!(t.issued("tkr_00000000000000000000000000000000"), None);
    }

    /// **The same key and order mint the same tokens**: the counter and client
    /// are what the token is made of, raw bytes and all.
    #[test]
    fn a_token_is_the_hmac_of_its_client_and_counter() {
        let one = Tokens::with_key([1; 32]).mint(ip("198.51.100.1"), "/x");
        let two = Tokens::with_key([1; 32]).mint(ip("198.51.100.1"), "/x");
        let other = Tokens::with_key([1; 32]).mint(ip("198.51.100.2"), "/x");
        assert_eq!(one, two);
        assert_ne!(one, other);
    }

    /// **A client's budget is spent at its 64th token**, counted per IPv6
    /// /64, kept apart from other clients, and forgotten after a quiet day.
    #[test]
    fn a_clients_budget_is_spent_at_sixty_four_and_forgotten_after_a_day() {
        let t = Tokens::with_key([3; 32]);
        let now = Instant::now();
        let a = ip("2001:db8:1:2::9");
        let same_64 = ip("2001:db8:1:2::77");
        for _ in 0..PER_CLIENT - 1 {
            t.mint_at(a, "/.env", now);
        }
        assert!(!t.spent(Key::of(a), now), "63 issued: one left");
        t.mint_at(same_64, "/.env", now);
        assert!(t.spent(Key::of(a), now), "the 64th, from the same /64");
        assert!(!t.spent(Key::of(ip("2001:db8:1:3::9")), now));
        let tomorrow = now + FORGET_AFTER;
        assert!(!t.spent(Key::of(a), tomorrow));
        t.sweep(tomorrow);
        assert!(t.lock().per.is_empty());
        t.mint_at(a, "/.env", tomorrow);
        assert_eq!(t.lock().per.get(&Key::of(a)), Some(&(1, tomorrow)));
    }

    /// Tokens are found wherever they stand, and nothing shorter or not hex is.
    #[test]
    fn tokens_are_found_in_a_header_a_path_or_a_query() {
        let tok = "tkr_0123456789abcdef0123456789abcdef";
        assert_eq!(found_in(&format!("Bearer {tok}")), [tok]);
        assert_eq!(found_in(&format!("/v1/internal?key={tok}&x=1")), [tok]);
        assert_eq!(
            found_in(&format!("{tok}:{tok}")),
            [tok, tok],
            "two in one string"
        );
        assert!(found_in("tkr_0123").is_empty());
        assert!(found_in("tkr_zzzz456789abcdef0123456789abcdef").is_empty());
        assert!(found_in("no token here").is_empty());
    }
}
