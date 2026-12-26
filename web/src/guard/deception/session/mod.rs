//! Visits (`docs/gateway_deception.md` §8): from a source's first deceived
//! request, every request it makes, in order — the decision path, not the hits.
//! Each is written as it happens, one JSON line at `web::session` (the daily
//! `web/logs/sessions-YYYY-MM-DD.log`): an `open` line, a `hit` line per
//! request, a `chat` line per turn with the ops assistant, and a `close` line
//! with the visit's [`features`], its reading and the assistant's variant.
//! Every one of them names the visit's actor ([`actors`]) — the operator its
//! client is — and a `link` line says when two clients were found one.
//!
//! A visit closes — its `close` line saying why ([`Ended`]) — after [`IDLE`]
//! without a request, [`LONGEST`] after it opened, or at [`MOST_HITS`]. Memory
//! is bounded: a request is held as little as its features need (its payload a
//! digest once its line is written), at most [`MOST_OPEN`] visits and
//! [`MOST_KEPT`] requests across them are held, the quietest visit closed to
//! make room. A gateway that stops leaves its open visits for the next start
//! to close from the log ([`recover`]).

pub mod actors;
pub mod features;
pub mod recover;

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::net::IpAddr;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::json;

use super::assistant::Chat;
use super::fakes::Tried;
use crate::guard::asn::Network;
use crate::guard::bans::Key;
use actors::rules::{block_of, network, Signature};
use actors::{Actors, Linked, REMEMBERED};
use features::{features, reading, Maker};
use recover::Seed;

/// A visit with no request for this long is closed.
pub const IDLE: Duration = Duration::from_secs(30 * 60);
/// A visit is closed this long after it opened, however busy, and the next
/// request opens another.
pub const LONGEST: Duration = Duration::from_secs(2 * 3_600);
/// A visit is closed at this many requests, and a new one opened.
pub const MOST_HITS: usize = 2_000;
/// The most visits open at once.
pub const MOST_OPEN: usize = 2_000;
/// The most requests held across every open visit.
pub const MOST_KEPT: usize = 100_000;
/// The most links a visit remembers being served.
pub const MOST_LINKS: usize = 500;
/// The most of a request's payload written.
pub const PAYLOAD_KEPT: usize = 512;
/// The most of a path, or of a login's username or password, written and held.
pub const FIELD_KEPT: usize = 256;
/// The most clients remembered as read for a person.
pub const MOST_PEOPLE: usize = 10_000;

/// Why a visit closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ended {
    /// [`IDLE`] without a request.
    Idle,
    /// [`LONGEST`] since it opened.
    Longest,
    /// [`MOST_HITS`] requests.
    Full,
    /// Room was needed for other visits.
    Crowded,
    /// The gateway stopped with it open; closed from the log at the next start.
    Restart,
}

impl Ended {
    pub fn name(self) -> &'static str {
        match self {
            Ended::Idle => "idle",
            Ended::Longest => "longest",
            Ended::Full => "full",
            Ended::Crowded => "crowded",
            Ended::Restart => "restart",
        }
    }
}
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

impl Source {
    /// The hosting network the source is on — its operator's lead number
    /// ([`network`]) — or none: a visitor's provider, or a network unknown.
    pub fn hosting_network(&self) -> Option<u32> {
        (self.network == Network::Hosting.name() && self.asn != 0).then(|| network(self.asn))
    }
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
    /// The actor its client belongs to ([`actors`]).
    actor: String,
}

impl Visit {
    /// Why it must close at `now`, if it must.
    fn over(&self, now: Instant) -> Option<Ended> {
        if now.duration_since(self.last) >= IDLE {
            Some(Ended::Idle)
        } else if now.duration_since(self.opened) >= LONGEST {
            Some(Ended::Longest)
        } else if self.hits.len() >= MOST_HITS {
            Some(Ended::Full)
        } else {
            None
        }
    }
}

/// The visits held, the requests held across them, and the actors their
/// clients belong to.
#[derive(Default)]
struct Open {
    visits: HashMap<Key, Visit>,
    kept: usize,
    actors: Actors,
    /// The clients whose last visit read as a person's, and when it ended.
    people: HashMap<Key, Instant>,
}

impl Open {
    fn close(&mut self, key: Key, ended: Ended) {
        if let Some(l) = self.actors.compare_lists(key) {
            self.linked(&l);
        }
        if let Some(v) = self.visits.remove(&key) {
            self.kept = self.kept.saturating_sub(v.hits.len());
            let last = v.last;
            if close(v, ended) == Maker::Person {
                if self.people.len() >= MOST_PEOPLE {
                    self.people
                        .retain(|_, at| last.duration_since(*at) < REMEMBERED);
                }
                if self.people.len() < MOST_PEOPLE {
                    self.people.insert(key, last);
                }
            } else {
                self.people.remove(&key);
            }
        }
    }

    /// Write `l`'s `link` line, and move every open visit of the actor it
    /// merged into the one it kept.
    fn linked(&mut self, l: &Linked) {
        if let Some(gone) = &l.merged {
            for v in self.visits.values_mut() {
                if v.actor == *gone {
                    v.actor = l.actor.clone();
                }
            }
        }
        write(json!({
            "line": "link", "actor": l.actor, "merged": l.merged,
            "clients": l.clients, "why": l.why,
        }));
    }

    /// Close the quietest visit but `spare`'s.
    fn close_quietest(&mut self, spare: Key) {
        let quietest = self
            .visits
            .iter()
            .filter(|(k, _)| **k != spare)
            .min_by_key(|(_, v)| v.last)
            .map(|(k, _)| *k);
        if let Some(k) = quietest {
            self.close(k, Ended::Crowded);
        }
    }
}

/// The open visits.
#[derive(Default)]
pub struct Sessions {
    open: Mutex<Open>,
}

/// A payload as a visit holds it once its line is written: a digest, for the
/// features only ask whether two are the same. Empty stays empty.
fn digest(payload: &str) -> String {
    if payload.is_empty() {
        return String::new();
    }
    let mut h = DefaultHasher::new();
    payload.hash(&mut h);
    format!("{:016x}", h.finish())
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
    fn lock(&self) -> MutexGuard<'_, Open> {
        self.open.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Requests in `key`'s open visit so far, opening one from `client` at
    /// `now` — written with its `source` — when none is, or when the one open
    /// is over.
    pub fn touch(&self, key: Key, client: IpAddr, source: &Source, now: Instant) -> usize {
        let mut open = self.lock();
        if let Some(v) = open.visits.get(&key) {
            match v.over(now) {
                None => return v.hits.len(),
                Some(ended) => open.close(key, ended),
            }
        }
        if open.visits.len() >= MOST_OPEN {
            open.close_quietest(key);
        }
        let sig = Signature {
            block: block_of(client),
            asn: source.asn,
            ja4h: source.ja4h.clone(),
            agent: source.agent.clone(),
        };
        let (actor, linked) = open.actors.join(key, sig, now);
        let id = format!("{}@{}", key.spelled(), unix_ms());
        write(json!({
            "line": "open", "visit": id, "actor": actor, "client": client.to_string(),
            "country": source.country, "asn": source.asn, "as_name": source.as_name,
            "network": source.network, "ja4": source.ja4, "ja4h": source.ja4h,
            "agent": source.agent,
        }));
        if let Some(l) = linked {
            open.linked(&l);
        }
        open.visits.insert(
            key,
            Visit {
                id,
                client,
                opened: now,
                last: now,
                hits: Vec::new(),
                links: HashSet::new(),
                variant: None,
                actor,
            },
        );
        0
    }

    /// `a` and `b` are certainly one operator, by `why` — a canary minted for
    /// one brought back by the other, a clue given to one followed by the
    /// other — at `now`: their actors become one, and the link is written.
    pub fn link(&self, a: IpAddr, b: IpAddr, why: &str, now: Instant) {
        let mut open = self.lock();
        if let Some(l) = open.actors.link(Key::of(a), Key::of(b), why, now) {
            open.linked(&l);
        }
    }

    /// Take up the actors the log says the last run knew ([`recover`]), with
    /// the paths their clients asked for, and compare the list of each visit
    /// the start closed, as a live close does.
    pub fn seed(&self, seeds: Vec<Seed>, now: Instant) {
        let mut open = self.lock();
        for seed in seeds {
            match seed {
                Seed::Member {
                    client,
                    actor,
                    sig,
                    age,
                    paths,
                } => {
                    let seen = now.checked_sub(age).unwrap_or(now);
                    let key = Key::of(client);
                    open.actors.seed(key, &actor, sig, seen);
                    for path in &paths {
                        open.actors.note_path(key, path);
                    }
                }
                Seed::Merged { gone, kept } => open.actors.rename(&gone, &kept),
                Seed::Closed { client } => {
                    if let Some(l) = open.actors.compare_lists(Key::of(client)) {
                        open.linked(&l);
                    }
                }
            }
        }
    }

    /// The actor `client` belongs to, if one is remembered.
    pub fn actor_of(&self, client: IpAddr) -> Option<String> {
        self.lock()
            .actors
            .actor_of(Key::of(client))
            .map(str::to_string)
    }

    /// Every client of `key`'s actor, `key` among them (`actors`): whose
    /// tokens count against one budget.
    pub fn fellows(&self, key: Key) -> Vec<Key> {
        self.lock().actors.fellows(key)
    }

    /// Write a turn with the ops assistant in `key`'s open visit: its variant
    /// and number, and what was said and answered.
    pub fn chat(&self, key: Key, chat: &Chat) {
        let mut open = self.lock();
        let Some(v) = open.visits.get_mut(&key) else {
            return;
        };
        v.variant = Some(chat.variant.name());
        write(json!({
            "line": "chat", "visit": v.id, "actor": v.actor, "variant": chat.variant.name(),
            "turn": chat.turn, "asked": chat.asked, "answered": chat.answered,
        }));
    }

    /// Write that the ops assistant ended `key`'s conversation on its notice,
    /// and `why`.
    pub fn gave_up(&self, key: Key, why: &str) {
        let open = self.lock();
        let Some(v) = open.visits.get(&key) else {
            return;
        };
        write(json!({
            "line": "notice", "visit": v.id, "actor": v.actor, "why": why,
        }));
    }

    /// Write what `key` sent, whole, as a `line` of its visit: a `report` to
    /// the abuse desk, a spam `post`, a `command` to a webshell with the URLs
    /// in it.
    pub fn note(&self, key: Key, line: &str, body: &str, urls: &[String]) {
        let open = self.lock();
        let Some(v) = open.visits.get(&key) else {
            return;
        };
        write(json!({
            "line": line, "visit": v.id, "actor": v.actor, "body": body, "urls": urls,
        }));
    }

    /// Whether `key` has a visit open.
    pub fn is_open(&self, key: Key) -> bool {
        self.lock().visits.contains_key(&key)
    }

    /// Whether `key`'s last visit, closed within [`REMEMBERED`], read as a
    /// person's (`features::reading`).
    pub fn is_person(&self, key: Key) -> bool {
        self.lock().people.contains_key(&key)
    }

    /// Record `hit` — its `at_ms` and `followed_link` filled in here — in
    /// `key`'s open visit at `now`, and the links its answer served.
    pub fn record(&self, key: Key, mut hit: Hit, links: Vec<String>, now: Instant) {
        let mut open = self.lock();
        while open.kept >= MOST_KEPT && open.visits.len() > 1 {
            open.close_quietest(key);
        }
        let path = cut(&hit.path, FIELD_KEPT);
        open.actors.note_path(key, &path);
        let Some(v) = open.visits.get_mut(&key) else {
            return;
        };
        hit.at_ms = now.duration_since(v.opened).as_millis() as u64;
        hit.path = path;
        hit.followed_link = v.links.contains(&hit.path);
        hit.payload = cut(&hit.payload, PAYLOAD_KEPT);
        if let Some(t) = hit.tried.as_mut() {
            t.user = cut(&t.user, FIELD_KEPT);
            t.pass = cut(&t.pass, FIELD_KEPT);
        }
        v.last = now;
        write(json!({
            "line": "hit", "visit": v.id, "actor": v.actor, "n": v.hits.len(), "t_ms": hit.at_ms,
            "method": hit.method, "path": hit.path, "payload": hit.payload,
            "status": hit.status, "how": hit.how, "wait_ms": hit.wait_ms,
            "login": hit.tried.as_ref().map(|t| json!({"user": t.user, "pass": t.pass, "accepted": t.accepted})),
            "token_used": hit.token_used, "clue_followed": hit.clue_followed,
            "followed_link": hit.followed_link,
        }));
        let room = MOST_LINKS.saturating_sub(v.links.len());
        v.links.extend(links.into_iter().take(room));
        hit.payload = digest(&hit.payload);
        v.hits.push(hit);
        open.kept += 1;
    }

    /// Close every visit over at `now`: quiet for [`IDLE`], or open for
    /// [`LONGEST`].
    pub fn sweep(&self, now: Instant) {
        let mut open = self.lock();
        let over: Vec<(Key, Ended)> = open
            .visits
            .iter()
            .filter_map(|(k, v)| v.over(now).map(|e| (*k, e)))
            .collect();
        for (k, ended) in over {
            open.close(k, ended);
        }
        open.actors.forget(now);
        open.people
            .retain(|_, at| now.duration_since(*at) < REMEMBERED);
    }
}

/// Write a visit's `close` line; what made it.
fn close(v: Visit, ended: Ended) -> Maker {
    let seconds = v.last.duration_since(v.opened).as_secs();
    close_line(
        &Closing {
            id: &v.id,
            actor: Some(&v.actor),
            client: &v.client.to_string(),
            seconds,
            variant: v.variant,
            ended,
        },
        &v.hits,
    )
}

/// What a `close` line says of its visit besides its requests.
struct Closing<'a> {
    id: &'a str,
    actor: Option<&'a str>,
    client: &'a str,
    seconds: u64,
    variant: Option<&'a str>,
    ended: Ended,
}

/// Write the `close` line of `c`'s visit: its actor, why it ended, its
/// features over its seconds, its reading, and the assistant's variant; what
/// made it.
fn close_line(c: &Closing, hits: &[Hit]) -> Maker {
    let f = features(hits, c.seconds);
    let (maker, why) = reading(&f);
    write(json!({
        "line": "close", "visit": c.id, "actor": c.actor, "client": c.client,
        "ended": c.ended.name(), "maker": maker, "why": why, "variant": c.variant,
        "features": f,
    }));
    maker
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guard::deception::assistant::script::Variant;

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

    /// **A hosting network is named by its operator's lead number**; an
    /// internet provider's is none, nor is one with no number.
    #[test]
    fn a_hosting_network_is_its_operators() {
        let on = |asn: u32, network: &str| {
            Source {
                asn,
                network: network.into(),
                ..Source::default()
            }
            .hosting_network()
        };
        assert_eq!(on(396_982, "hosting"), Some(15_169));
        assert_eq!(on(8_075, "hosting"), Some(8_075));
        assert_eq!(on(137_409, "isp"), None);
        assert_eq!(on(0, "hosting"), None);
        assert_eq!(on(0, ""), None);
    }

    /// **A visit keeps its requests in order**, stamped from its opening, each
    /// payload held as a digest once written, a request for a link it was
    /// served marked followed.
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
        let v = &open.visits[&key];
        assert_eq!(v.hits.iter().map(|h| h.at_ms).collect::<Vec<_>>(), [5, 900]);
        assert_eq!(v.hits[0].payload, digest(&"x".repeat(PAYLOAD_KEPT)));
        assert_eq!(v.hits[0].payload.len(), 16);
        assert!(!v.hits[0].followed_link);
        assert!(v.hits[1].followed_link);
        assert_eq!(open.kept, 2);
    }

    /// **Memory is bounded**: past [`MOST_KEPT`] requests across visits the
    /// quietest is closed, its requests given back; a long path is cut; a
    /// visit remembers at most [`MOST_LINKS`] links.
    #[test]
    fn the_requests_held_are_bounded() {
        let s = Sessions::default();
        let (quiet, busy) = (Key::V4(1), Key::V4(2));
        let t = Instant::now();
        s.touch(quiet, ip("203.0.113.1"), &Source::default(), t);
        s.touch(busy, ip("203.0.113.2"), &Source::default(), t);
        s.record(quiet, hit("/a", 0), vec![], t);
        {
            let mut open = s.lock();
            open.kept = MOST_KEPT;
        }
        let links: Vec<String> = (0..MOST_LINKS + 50).map(|i| format!("/l{i}")).collect();
        s.record(
            busy,
            hit(&"/p".repeat(FIELD_KEPT), 0),
            links,
            t + Duration::from_secs(1),
        );
        let open = s.lock();
        assert!(!open.visits.contains_key(&quiet), "the quietest made room");
        assert_eq!(open.kept, MOST_KEPT, "one given back, one taken");
        let v = &open.visits[&busy];
        assert_eq!(v.hits[0].path.chars().count(), FIELD_KEPT);
        assert_eq!(v.links.len(), MOST_LINKS);
    }

    /// **However busy, a visit closes two hours after it opened**; the next
    /// request opens another.
    #[test]
    fn a_visit_closes_two_hours_after_it_opened() {
        let s = Sessions::default();
        let key = Key::V4(9);
        let t = Instant::now();
        s.touch(key, ip("203.0.113.9"), &Source::default(), t);
        let mut at = t;
        while at + Duration::from_secs(600) < t + LONGEST {
            at += Duration::from_secs(600);
            s.record(key, hit("/a", 0), vec![], at);
        }
        s.sweep(at);
        assert!(s.is_open(key));
        assert_eq!(
            s.lock().visits[&key].over(t + LONGEST),
            Some(Ended::Longest)
        );
        s.sweep(t + LONGEST);
        assert!(!s.is_open(key));
        assert_eq!(s.lock().kept, 0);
    }

    /// **A visit belongs to its client's actor**: one in the same block of the
    /// same network joins the first's; a certain link merges another, and
    /// moves its open visit with it.
    #[test]
    fn visits_carry_their_actor_and_move_on_a_link() {
        let s = Sessions::default();
        let t = Instant::now();
        let source = Source {
            asn: 197170,
            ..Source::default()
        };
        let (a, b, c) = (ip("85.11.167.33"), ip("85.11.167.246"), ip("35.195.10.40"));
        s.touch(Key::of(a), a, &source, t);
        s.touch(Key::of(b), b, &source, t);
        let actor = s.actor_of(a).unwrap();
        assert_eq!(s.actor_of(b).as_deref(), Some(actor.as_str()));
        let elsewhere = Source {
            asn: 396982,
            ..Source::default()
        };
        s.touch(Key::of(c), c, &elsewhere, t + Duration::from_secs(1));
        assert_ne!(s.actor_of(c).as_deref(), Some(actor.as_str()));
        s.link(a, c, "canary", t + Duration::from_secs(2));
        assert_eq!(s.actor_of(c).as_deref(), Some(actor.as_str()));
        assert_eq!(s.lock().visits[&Key::of(c)].actor, actor);
    }

    /// **The actors the last run knew are taken up**, merges and all.
    #[test]
    fn the_last_runs_actors_are_taken_up() {
        let s = Sessions::default();
        let a = ip("85.11.167.33");
        s.seed(
            vec![
                Seed::Member {
                    client: a,
                    actor: "actor-2".into(),
                    sig: Signature::default(),
                    age: Duration::from_secs(60),
                    paths: vec![],
                },
                Seed::Merged {
                    gone: "actor-2".into(),
                    kept: "actor-1".into(),
                },
            ],
            Instant::now(),
        );
        assert_eq!(s.actor_of(a).as_deref(), Some("actor-1"));
        s.touch(Key::of(a), a, &Source::default(), Instant::now());
        assert_eq!(s.lock().visits[&Key::of(a)].actor, "actor-1");
    }

    /// **One list walked before a restart still links**: on 2026-12-19
    /// 34.96.52.10 (`actor-f162be05`) and 34.34.246.230 (`actor-a16c86af`),
    /// Google Cloud on two request fingerprints, walked one list 26 s apart
    /// and were both closed by the 03:52Z deploy. Taken up with their paths,
    /// they stay two actors until a visit the start closed is compared; then
    /// they are one, the older kept, and a later client that resembles
    /// either belongs to it.
    #[test]
    fn one_list_walked_before_a_restart_still_links() {
        let s = Sessions::default();
        let t = Instant::now();
        let (f, a) = (ip("34.96.52.10"), ip("34.34.246.230"));
        let list: Vec<String> = [
            "/.env",
            "/lib/auth.js",
            "/config.js",
            "/env-config.js",
            "/runtime-config.js",
            "/env.js",
        ]
        .iter()
        .map(|p| p.to_string())
        .collect();
        let member = |client, actor: &str, ja4h: &str, age| Seed::Member {
            client,
            actor: actor.into(),
            sig: Signature {
                block: block_of(client),
                asn: 396982,
                ja4h: ja4h.into(),
                agent: "Kestrel/1.0".into(),
            },
            age: Duration::from_secs(age),
            paths: list.clone(),
        };
        s.seed(
            vec![
                member(f, "actor-f162be05", "ge20nn110000_206a56dcac2f", 600),
                member(a, "actor-a16c86af", "ge20nn110000_67e28192f314", 574),
            ],
            t,
        );
        assert_eq!(s.actor_of(f).as_deref(), Some("actor-f162be05"));
        assert_eq!(s.actor_of(a).as_deref(), Some("actor-a16c86af"));
        s.seed(
            vec![Seed::Closed { client: a }, Seed::Closed { client: f }],
            t,
        );
        assert_eq!(s.actor_of(a).as_deref(), Some("actor-f162be05"));
        assert_eq!(s.actor_of(f).as_deref(), Some("actor-f162be05"));
        let next = ip("34.34.246.57");
        s.touch(
            Key::of(next),
            next,
            &Source {
                asn: 396982,
                ..Source::default()
            },
            t,
        );
        assert_eq!(s.actor_of(next).as_deref(), Some("actor-f162be05"));
        let mut fellows = s.fellows(Key::of(f));
        fellows.sort_by_key(|k| k.spelled());
        assert_eq!(fellows, [Key::of(a), Key::of(next), Key::of(f)]);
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
        };
        s.chat(key, &chat);
        assert!(!s.is_open(key));
        s.touch(key, ip("203.0.113.9"), &Source::default(), Instant::now());
        s.chat(key, &chat);
        assert_eq!(s.lock().visits[&key].variant, Some("cover"));
    }

    /// **A client whose visit read as a person's is remembered so** for a
    /// day after it closed — few requests, slow and irregular — and a
    /// script's is not.
    #[test]
    fn a_visit_read_as_a_persons_marks_its_client() {
        let s = Sessions::default();
        let (person, script) = (Key::V4(9), Key::V4(10));
        let t = Instant::now();
        s.touch(person, ip("203.0.113.9"), &Source::default(), t);
        s.touch(script, ip("203.0.113.10"), &Source::default(), t);
        let mut at = t;
        for (i, gap) in [0, 4, 20, 6, 40].into_iter().enumerate() {
            at += Duration::from_secs(gap);
            s.record(person, hit("/a", 0), vec![], at);
            s.record(
                script,
                hit("/a", 0),
                vec![],
                t + Duration::from_secs(i as u64),
            );
        }
        assert!(!s.is_person(person), "read when it closes");
        s.sweep(at + IDLE);
        assert!(s.is_person(person));
        assert!(!s.is_person(script));
        s.sweep(at + IDLE + REMEMBERED);
        assert!(!s.is_person(person), "a day on, forgotten");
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
