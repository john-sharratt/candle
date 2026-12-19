//! Credentials minted for one client (`docs/gateway_deception.md` §6):
//! `tkr_` and 48 hex characters that **carry who they were issued to and
//! when**, sealed under the gateway's key. Nothing is remembered to recognise
//! one: a token opens to its issuer and its issue time, or to nothing, for as
//! long as [`RECOGNISED`] after it was minted — across restarts, and on every
//! gateway holding the same key. Each client's count is kept, and an actor —
//! every client found to be one operator — is issued at most [`PER_ACTOR`]
//! across its clients in a day: past that its budget is spent, and the
//! deception refuses each of them plainly.
//!
//! **The seal.** The plain fourteen bytes are the issuer (an IPv4 address, or
//! an IPv6 /64, eight bytes), the minute it was issued (four) and a counter
//! (two), so two tokens of one client in one minute differ. The tag is the
//! first ten bytes of an HMAC of them; the plain bytes are sent XORed with an
//! HMAC of the tag, so a token says nothing of its issuer to anyone without
//! the key. A token is the tag and the sealed bytes, in hex. An IPv6 /64
//! whose first 32 bits are zero (`::/32`, no global address) reads back as
//! the IPv4 address in its low half.

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hmac::{Hmac, Mac};
use sha2::Sha256;

use crate::auth::session::constant_time_eq;
use crate::guard::bans::Key;

type HmacSha256 = Hmac<Sha256>;

/// The most tokens one actor's clients (each an IPv4 address or an IPv6 /64)
/// are issued between them before its budget is spent.
pub const PER_ACTOR: u32 = 64;
/// How long a client's count is kept without a token issued to it.
const FORGET_AFTER: Duration = Duration::from_secs(24 * 3_600);
/// The most clients counted at once; past it the longest-quiet are dropped.
const COUNTED: usize = 100_000;

/// What every token starts with.
pub const PREFIX: &str = "tkr_";
/// Hex characters after the prefix.
pub const HEX: usize = 2 * (TAG + PLAIN);
/// The tag's bytes.
const TAG: usize = 10;
/// The sealed bytes: issuer, minute, counter.
const PLAIN: usize = 14;
/// How long after it was minted a token is recognised.
pub const RECOGNISED: Duration = Duration::from_secs(365 * 24 * 3_600);
/// How far ahead of this gateway's clock a token's minute may be: another
/// gateway's clock, a little fast.
const AHEAD_SECS: u64 = 10 * 60;

/// Who a token was issued to, and when.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Issued {
    /// The client: an IPv4 address, or an IPv6 /64.
    pub key: Key,
    /// Unix seconds, to the minute.
    pub at: u64,
}

/// The tokens: the key they are sealed under, and each client's count.
pub struct Tokens {
    key: [u8; 32],
    counter: AtomicU64,
    /// Each client's tokens issued, and when its last was.
    per: Mutex<HashMap<Key, (u32, Instant)>>,
}

impl Default for Tokens {
    /// Tokens under a key made now: a gateway without sign-in, whose session
    /// key it would otherwise draw one from (`Tokens::under`), and a test.
    fn default() -> Tokens {
        let mut key = [0u8; 32];
        rand::fill(&mut key);
        Tokens::under(key)
    }
}

/// Seconds since the epoch.
fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The issuer's eight bytes.
fn issuer_bytes(key: Key) -> [u8; 8] {
    match key {
        Key::V4(a) => u64::from(a).to_be_bytes(),
        Key::V6(p) => p.to_be_bytes(),
    }
}

/// The issuer eight bytes name.
fn issuer_of(bytes: [u8; 8]) -> Key {
    let v = u64::from_be_bytes(bytes);
    if v >> 32 == 0 {
        Key::V4(v as u32)
    } else {
        Key::V6(v)
    }
}

/// `bytes` as lower-case hex.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The bytes `text` spells in hex, two characters each.
fn unhex<const N: usize>(text: &str) -> Option<[u8; N]> {
    let raw = text.as_bytes();
    if raw.len() != 2 * N {
        return None;
    }
    let nibble = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    let mut out = [0u8; N];
    for (i, o) in out.iter_mut().enumerate() {
        *o = (nibble(raw[2 * i])? << 4) | nibble(raw[2 * i + 1])?;
    }
    Some(out)
}

impl Tokens {
    /// Tokens sealed under `key`: the estate's own, drawn from its session
    /// key, so every gateway recognises every other's and a restart forgets
    /// none.
    pub fn under(key: [u8; 32]) -> Tokens {
        Tokens {
            key,
            counter: AtomicU64::new(0),
            per: Mutex::new(HashMap::new()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<Key, (u32, Instant)>> {
        self.per.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn mac(&self, label: &[u8], msg: &[u8]) -> [u8; 32] {
        let mut mac =
            HmacSha256::new_from_slice(&self.key).expect("hmac takes a key of any length");
        mac.update(label);
        mac.update(msg);
        mac.finalize().into_bytes().into()
    }

    /// The token for `issuer` at unix `minute`, its counter `n`.
    fn seal(&self, issuer: Key, minute: u32, n: u16) -> String {
        let mut plain = [0u8; PLAIN];
        plain[..8].copy_from_slice(&issuer_bytes(issuer));
        plain[8..12].copy_from_slice(&minute.to_be_bytes());
        plain[12..].copy_from_slice(&n.to_be_bytes());
        let tag = &self.mac(b"tag", &plain)[..TAG];
        let pad = self.mac(b"pad", tag);
        let sealed: Vec<u8> = plain.iter().zip(pad).map(|(p, k)| p ^ k).collect();
        format!("{PREFIX}{}{}", hex(tag), hex(&sealed))
    }

    /// Who `token` was issued to and when, if this key sealed it within
    /// [`RECOGNISED`] of unix `now`.
    pub fn issued_at(&self, token: &str, now: u64) -> Option<Issued> {
        let body = token.strip_prefix(PREFIX)?;
        let tag: [u8; TAG] = unhex(body.get(..2 * TAG)?)?;
        let sealed: [u8; PLAIN] = unhex(body.get(2 * TAG..)?)?;
        let pad = self.mac(b"pad", &tag);
        let mut plain = [0u8; PLAIN];
        for (i, p) in plain.iter_mut().enumerate() {
            *p = sealed[i] ^ pad[i];
        }
        if !constant_time_eq(&self.mac(b"tag", &plain)[..TAG], &tag) {
            return None;
        }
        let mut issuer = [0u8; 8];
        issuer.copy_from_slice(&plain[..8]);
        let mut minute = [0u8; 4];
        minute.copy_from_slice(&plain[8..12]);
        let at = u64::from(u32::from_be_bytes(minute)) * 60;
        let fresh = at <= now + AHEAD_SECS && now.saturating_sub(at) < RECOGNISED.as_secs();
        fresh.then_some(Issued {
            key: issuer_of(issuer),
            at,
        })
    }

    /// Who `token` was issued to and when, if it is one of this gateway's.
    pub fn issued(&self, token: &str) -> Option<Issued> {
        self.issued_at(token, unix_secs())
    }

    /// A token for `client`, served at `path`, counted against its budget and
    /// logged.
    pub fn mint(&self, client: IpAddr, path: &str) -> String {
        self.mint_at(client, path, Instant::now(), unix_secs())
    }

    fn mint_at(&self, client: IpAddr, path: &str, now: Instant, unix: u64) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed) as u16;
        let key = Key::of(client);
        let token = self.seal(key, (unix / 60) as u32, n);
        let mut per = self.lock();
        let count = match per.get(&key) {
            Some((c, last)) if now.duration_since(*last) < FORGET_AFTER => *c,
            _ => 0,
        };
        per.insert(key, (count.saturating_add(1), now));
        if per.len() > COUNTED {
            per.retain(|_, (_, last)| now.duration_since(*last) < FORGET_AFTER);
        }
        drop(per);
        tracing::info!(target: "web::guard", client = %client, token, path, "honeytoken issued");
        token
    }

    /// Whether the clients `keys` — one actor's — have been issued
    /// [`PER_ACTOR`] tokens between them, each count kept within a day of
    /// `now`.
    pub fn spent(&self, keys: &[Key], now: Instant) -> bool {
        let per = self.lock();
        let issued: u32 = keys
            .iter()
            .filter_map(|k| per.get(k))
            .filter(|(_, last)| now.duration_since(*last) < FORGET_AFTER)
            .fold(0, |sum, (n, _)| sum.saturating_add(*n));
        issued >= PER_ACTOR
    }

    /// Forget the counts of clients issued nothing for a day.
    pub fn sweep(&self, now: Instant) {
        self.lock()
            .retain(|_, (_, last)| now.duration_since(*last) < FORGET_AFTER);
    }
}

/// Every token-shaped string in `text`: the prefix and 48 hex characters.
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

    /// 2026-12-18T13:00:00Z.
    const NOON: u64 = 1_797_598_800;

    /// **A token is the prefix and 48 hex characters, one of its own each
    /// time**, and opens to who it was issued to and when.
    #[test]
    fn a_minted_token_is_unique_and_names_its_issuer() {
        let t = Tokens::under([7; 32]);
        let now = Instant::now();
        let a = t.mint_at(ip("203.0.113.9"), "/.env", now, NOON + 59);
        let b = t.mint_at(ip("203.0.113.9"), "/.env", now, NOON + 59);
        assert_ne!(a, b);
        assert!(a.starts_with(PREFIX) && a.len() == PREFIX.len() + HEX);
        assert_eq!(
            t.issued_at(&a, NOON + 3_600),
            Some(Issued {
                key: Key::of(ip("203.0.113.9")),
                at: NOON
            })
        );
        assert_eq!(
            t.issued_at(&format!("{PREFIX}{}", "0".repeat(HEX)), NOON),
            None
        );
    }

    /// **The seal is exact**: one key, issuer, minute and counter make one
    /// token, byte for byte.
    #[test]
    fn a_token_is_its_sealed_issuer_minute_and_counter() {
        let t = Tokens::under([1; 32]);
        let minute = (NOON / 60) as u32;
        assert_eq!(
            t.seal(Key::of(ip("203.0.113.9")), minute, 0),
            "tkr_12222ac033a1a0f4a1b40fac9bd912050eb9417c520f2bd4"
        );
        assert_eq!(
            t.seal(Key::of(ip("2001:db8:1:2::9")), minute, 7),
            "tkr_730e8b90236648aa6d0df0891cb04c2970846ebc3d7ef9b8"
        );
        assert_ne!(
            t.seal(Key::of(ip("203.0.113.9")), minute, 0),
            Tokens::under([2; 32]).seal(Key::of(ip("203.0.113.9")), minute, 0),
            "another key, another token"
        );
    }

    /// **A token is recognised across a restart and on another gateway of the
    /// estate** — any holding its key — for [`RECOGNISED`] after it was
    /// minted; one edited, under another key, or from the future is not.
    #[test]
    fn a_token_is_recognised_for_a_year_wherever_the_key_is() {
        let minted =
            Tokens::under([5; 32]).mint_at(ip("2001:db8:1:2::9"), "/backup/", Instant::now(), NOON);
        let restarted = Tokens::under([5; 32]);
        let issued = Some(Issued {
            key: Key::of(ip("2001:db8:1:2::77")),
            at: NOON,
        });
        let ninety_days = 90 * 24 * 3_600;
        assert_eq!(restarted.issued_at(&minted, NOON + ninety_days), issued);
        assert_eq!(
            restarted.issued_at(&minted, NOON + RECOGNISED.as_secs() - 1),
            issued
        );
        assert_eq!(
            restarted.issued_at(&minted, NOON + RECOGNISED.as_secs()),
            None
        );
        assert_eq!(
            restarted.issued_at(&minted, NOON - 3_600),
            None,
            "from the future"
        );
        assert_eq!(Tokens::under([6; 32]).issued_at(&minted, NOON), None);
        let mut edited = minted.clone().into_bytes();
        let last = edited.len() - 1;
        edited[last] = if edited[last] == b'0' { b'1' } else { b'0' };
        let edited = String::from_utf8(edited).unwrap();
        assert_eq!(restarted.issued_at(&edited, NOON), None);
        assert_eq!(restarted.issued_at("tkr_0123", NOON), None);
    }

    /// **A client's budget is spent at its 64th token**, counted per IPv6
    /// /64, kept apart from other clients, and forgotten after a quiet day.
    #[test]
    fn a_clients_budget_is_spent_at_sixty_four_and_forgotten_after_a_day() {
        let t = Tokens::under([3; 32]);
        let now = Instant::now();
        let a = ip("2001:db8:1:2::9");
        let same_64 = ip("2001:db8:1:2::77");
        for _ in 0..PER_ACTOR - 1 {
            t.mint_at(a, "/.env", now, NOON);
        }
        assert!(!t.spent(&[Key::of(a)], now), "63 issued: one left");
        t.mint_at(same_64, "/.env", now, NOON);
        assert!(t.spent(&[Key::of(a)], now), "the 64th, from the same /64");
        assert!(!t.spent(&[Key::of(ip("2001:db8:1:3::9"))], now));
        let tomorrow = now + FORGET_AFTER;
        assert!(!t.spent(&[Key::of(a)], tomorrow));
        t.sweep(tomorrow);
        assert!(t.lock().is_empty());
        t.mint_at(a, "/.env", tomorrow, NOON);
        assert_eq!(t.lock().get(&Key::of(a)), Some(&(1, tomorrow)));
    }

    /// **An actor's clients share one budget**: on 2026-12-19 one Google
    /// Cloud pool took 42, 64 and 64 from three addresses linked as one
    /// actor. Counted together, the third address finds the budget spent; a
    /// count a day old is no longer counted.
    #[test]
    fn an_actors_clients_share_one_budget() {
        let t = Tokens::under([4; 32]);
        let now = Instant::now();
        let (a, b, c) = (ip("192.0.2.72"), ip("198.51.100.131"), ip("203.0.113.16"));
        for _ in 0..42 {
            t.mint_at(a, "/.env", now, NOON);
        }
        for _ in 0..21 {
            t.mint_at(b, "/.env", now, NOON);
        }
        let pool = [Key::of(a), Key::of(b), Key::of(c)];
        assert!(!t.spent(&pool, now), "63 between them: one left");
        assert!(!t.spent(&[Key::of(b)], now), "b alone took 21");
        t.mint_at(b, "/.env", now, NOON);
        assert!(t.spent(&pool, now), "the 64th, from the second address");
        assert!(t.spent(&[Key::of(c), Key::of(a), Key::of(b)], now));
        assert!(!t.spent(&[Key::of(c)], now), "c, of no actor, has its own");
        let later = now + Duration::from_secs(3_600);
        t.mint_at(c, "/.env", later, NOON);
        assert!(
            !t.spent(&pool, now + FORGET_AFTER),
            "a and b a day quiet: c's one alone"
        );
    }

    /// Tokens are found wherever they stand, and nothing shorter or not hex is.
    #[test]
    fn tokens_are_found_in_a_header_a_path_or_a_query() {
        let tok = "tkr_0123456789abcdef0123456789abcdef0123456789abcdef";
        assert_eq!(found_in(&format!("Bearer {tok}")), [tok]);
        assert_eq!(found_in(&format!("/v1/internal?key={tok}&x=1")), [tok]);
        assert_eq!(
            found_in(&format!("{tok}:{tok}")),
            [tok, tok],
            "two in one string"
        );
        assert!(found_in("tkr_0123456789abcdef0123456789abcdef").is_empty());
        assert!(found_in("tkr_zzzz456789abcdef0123456789abcdef0123456789abcdef").is_empty());
        assert!(found_in("no token here").is_empty());
    }
}
