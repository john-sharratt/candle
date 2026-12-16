//! Visits (`docs/gateway_deception.md` §8): from a source's first deceived
//! request, every request it makes, in order — the decision path, not the hits.
//! Each is written as it happens, one JSON line at `web::session` (the daily
//! `web/logs/sessions-YYYY-MM-DD.log`): an `open` line, a `hit` line per
//! request, a `chat` line per turn with the ops assistant, and a `close` line
//! with the visit's [`features`], its reading and the assistant's variant.
//!
//! A visit closes after [`IDLE`] without a request, or at [`MOST_HITS`]; at most
//! [`MOST_OPEN`] are open at once, the longest-quiet closed first.

pub mod features;

use std::collections::{HashMap, HashSet};
use std::net::IpAddr;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::json;

use super::assistant::Chat;
use super::fakes::Tried;
use crate::guard::bans::Key;
use features::{features, reading};

/// A visit with no request for this long is closed.
pub const IDLE: Duration = Duration::from_secs(30 * 60);
/// A visit is closed at this many requests, and a new one opened.
pub const MOST_HITS: usize = 2_000;
/// The most visits open at once.
pub const MOST_OPEN: usize = 10_000;
/// The most of a request's payload kept.
pub const PAYLOAD_KEPT: usize = 512;
/// How a turn with the ops assistant was answered (§10).
pub const CHAT: &str = "chat";

/// What a visit's source was, when it opened.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Source {
    pub country: String,
    pub asn: u32,
    pub as_name: String,
    pub network: String,
    pub ja4: String,
    pub ja4h: String,
    pub agent: String,
}

/// One request of a visit.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    /// Milliseconds since the visit opened.
    pub at_ms: u64,
    /// The wait it was given.
    pub wait_ms: u64,
    pub method: String,
    pub path: String,
    /// Its query and its body's start.
    pub payload: String,
    pub status: u16,
    /// `fast`, `slow`, `cut`, [`CHAT`], or `refused` past the caps.
    pub how: &'static str,
    pub tried: Option<Tried>,
    pub token_used: bool,
    pub clue_followed: bool,
    /// Whether its path is one a listing served to this visit linked to.
    pub followed_link: bool,
}

struct Visit {
    id: String,
    client: IpAddr,
    opened: Instant,
    last: Instant,
    hits: Vec<Hit>,
    links: HashSet<String>,
    /// The ops assistant's variant, once the visit has talked to it.
    variant: Option<&'static str>,
}

/// The open visits.
#[derive(Default)]
pub struct Sessions {
    open: Mutex<HashMap<Key, Visit>>,
}

fn unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

/// Write `line`, stamped with the time, as one JSON line of the day's visits.
fn write(mut line: serde_json::Value) {
    line["ts"] = json!(unix_ms() as u64);
    tracing::info!(target: "web::session", "{line}");
}

/// `s`'s first `n` characters.
fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

impl Sessions {
    fn lock(&self) -> MutexGuard<'_, HashMap<Key, Visit>> {
        self.open.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Requests in `key`'s open visit so far, opening one from `client` at
    /// `now` — written with its `source` — when none is.
    pub fn touch(&self, key: Key, client: IpAddr, source: &Source, now: Instant) -> usize {
        let mut open = self.lock();
        if let Some(v) = open.get(&key) {
            if now.duration_since(v.last) < IDLE && v.hits.len() < MOST_HITS {
                return v.hits.len();
            }
            let v = open.remove(&key).expect("just found");
            close(v);
        }
        if open.len() >= MOST_OPEN {
            if let Some(quiet) = open.iter().min_by_key(|(_, v)| v.last).map(|(k, _)| *k) {
                close(open.remove(&quiet).expect("just found"));
            }
        }
        let id = format!("{}@{}", key.spelled(), unix_ms());
        write(json!({
            "line": "open", "visit": id, "client": client.to_string(),
            "country": source.country, "asn": source.asn, "as_name": source.as_name,
            "network": source.network, "ja4": source.ja4, "ja4h": source.ja4h,
            "agent": source.agent,
        }));
        open.insert(
            key,
            Visit {
                id,
                client,
                opened: now,
                last: now,
                hits: Vec::new(),
                links: HashSet::new(),
                variant: None,
            },
        );
        0
    }

    /// Write a turn with the ops assistant in `key`'s open visit: its variant
    /// and number, what was said and answered, and the model's time.
    pub fn chat(&self, key: Key, chat: &Chat) {
        let mut open = self.lock();
        let Some(v) = open.get_mut(&key) else {
            return;
        };
        v.variant = Some(chat.variant.name());
        write(json!({
            "line": "chat", "visit": v.id, "variant": chat.variant.name(),
            "turn": chat.turn, "asked": chat.asked, "answered": chat.answered,
            "model_ms": chat.model_ms,
        }));
    }

    /// Whether `key` has a visit open.
    pub fn is_open(&self, key: Key) -> bool {
        self.lock().contains_key(&key)
    }

    /// Record `hit` — its `at_ms` and `followed_link` filled in here — in
    /// `key`'s open visit at `now`, and the links its answer served.
    pub fn record(&self, key: Key, mut hit: Hit, links: Vec<String>, now: Instant) {
        let mut open = self.lock();
        let Some(v) = open.get_mut(&key) else {
            return;
        };
        hit.at_ms = now.duration_since(v.opened).as_millis() as u64;
        hit.followed_link = v.links.contains(&hit.path);
        hit.payload = cut(&hit.payload, PAYLOAD_KEPT);
        v.last = now;
        write(json!({
            "line": "hit", "visit": v.id, "n": v.hits.len(), "t_ms": hit.at_ms,
            "method": hit.method, "path": hit.path, "payload": hit.payload,
            "status": hit.status, "how": hit.how, "wait_ms": hit.wait_ms,
            "login": hit.tried.as_ref().map(|t| json!({"user": t.user, "pass": t.pass, "accepted": t.accepted})),
            "token_used": hit.token_used, "clue_followed": hit.clue_followed,
            "followed_link": hit.followed_link,
        }));
        v.links.extend(links);
        v.hits.push(hit);
    }

    /// Close every visit quiet for [`IDLE`] at `now`.
    pub fn sweep(&self, now: Instant) {
        let mut open = self.lock();
        let quiet: Vec<Key> = open
            .iter()
            .filter(|(_, v)| now.duration_since(v.last) >= IDLE)
            .map(|(k, _)| *k)
            .collect();
        for k in quiet {
            if let Some(v) = open.remove(&k) {
                close(v);
            }
        }
    }
}

/// Write a visit's `close` line: its features and its reading.
fn close(v: Visit) {
    let seconds = v.last.duration_since(v.opened).as_secs();
    let f = features(&v.hits, seconds);
    let (maker, why) = reading(&f);
    write(json!({
        "line": "close", "visit": v.id, "client": v.client.to_string(),
        "maker": maker, "why": why, "variant": v.variant, "features": f,
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guard::deception::assistant::prompt::Variant;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    fn hit(path: &str, wait_ms: u64) -> Hit {
        Hit {
            at_ms: 0,
            wait_ms,
            method: "GET".into(),
            path: path.into(),
            payload: "x".repeat(2_000),
            status: 200,
            how: "fast",
            tried: None,
            token_used: false,
            clue_followed: false,
            followed_link: false,
        }
    }

    /// **A visit keeps its requests in order**, stamped from its opening, its
    /// payloads cut, a request for a link it was served marked followed.
    #[test]
    fn a_visit_keeps_its_requests_in_order() {
        let s = Sessions::default();
        let key = Key::V4(9);
        let t = Instant::now();
        assert_eq!(s.touch(key, ip("203.0.113.9"), &Source::default(), t), 0);
        s.record(
            key,
            hit("/backup", 100),
            vec!["/backup/db.sql".into()],
            t + Duration::from_millis(5),
        );
        assert_eq!(s.touch(key, ip("203.0.113.9"), &Source::default(), t), 1);
        s.record(
            key,
            hit("/backup/db.sql", 0),
            vec![],
            t + Duration::from_millis(900),
        );
        let open = s.lock();
        let v = &open[&key];
        assert_eq!(v.hits.iter().map(|h| h.at_ms).collect::<Vec<_>>(), [5, 900]);
        assert_eq!(v.hits[0].payload.len(), PAYLOAD_KEPT);
        assert!(!v.hits[0].followed_link);
        assert!(v.hits[1].followed_link);
    }

    /// **A turn with the assistant marks the visit with its variant**; with no
    /// visit open, nothing is written.
    #[test]
    fn a_chat_marks_the_visit_with_its_variant() {
        let s = Sessions::default();
        let key = Key::V4(9);
        let chat = Chat {
            variant: Variant::Cover,
            turn: 1,
            asked: "whoami".into(),
            answered: "Which change ticket is this for?".into(),
            model_ms: 900,
        };
        s.chat(key, &chat);
        assert!(!s.is_open(key));
        s.touch(key, ip("203.0.113.9"), &Source::default(), Instant::now());
        s.chat(key, &chat);
        assert_eq!(s.lock()[&key].variant, Some("cover"));
    }

    /// **A quiet visit closes; the next request opens another.** A request with
    /// no visit open is not recorded.
    #[test]
    fn a_quiet_visit_closes_and_the_next_opens_another() {
        let s = Sessions::default();
        let key = Key::V4(9);
        let t = Instant::now();
        s.record(key, hit("/x", 0), vec![], t);
        assert!(!s.is_open(key), "nothing recorded without a visit");
        s.touch(key, ip("203.0.113.9"), &Source::default(), t);
        s.record(key, hit("/a", 0), vec![], t);
        s.sweep(t + IDLE - Duration::from_secs(1));
        assert!(s.is_open(key));
        s.sweep(t + IDLE);
        assert!(!s.is_open(key));
        assert_eq!(
            s.touch(key, ip("203.0.113.9"), &Source::default(), t + IDLE),
            0
        );
    }
}
