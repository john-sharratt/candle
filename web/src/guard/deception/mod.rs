//! A client the gateway is sure is attacking is answered with what looks like
//! success — worth exploring, and slower the longer it stays — and every
//! request it makes is recorded in order (`docs/gateway_deception.md`).
//!
//! | Module | What |
//! |---|---|
//! | [`ladder`] | how long each answer waits: fast while it explores, slower and jittered as it stays |
//! | [`caps`] | how many deceived responses may be in flight |
//! | [`fakes`] | what a scanner is shown, by what it sent |
//! | [`honeytoken`] | the credentials minted into fakes, and the alert when one comes back |
//! | [`budget`] | how many tokens each actor's clients were issued, kept across restarts |
//! | [`clues`] | remarks only a reader follows, and the alert when one is |
//! | [`mint`] | the seam a fake takes its tokens and clues through |
//! | [`trickle`] | a fake sent over its wait, in ragged pieces, now and then cut |
//! | [`session`] | each source's visit, request by request, and what made it |
//! | [`assistant`] | the ops assistant: a script, talking to the agent that broke in |
//! | [`burst`] | how many instant answers a client gets past its held ones |
//! | [`mcp`] | the fake MCP server the AI-tool configs point at |
//! | [`campaigns`] | a harvest's lineage: every address that replayed it, and the fingerprints they share |
//! | [`tripwire`] | a decoy credential tried on a real endpoint |

pub mod assistant;
pub mod budget;
pub mod burst;
pub mod campaigns;
pub mod caps;
pub mod clues;
pub mod fakes;
pub mod honeytoken;
pub mod ladder;
pub mod mcp;
pub mod mint;
pub mod session;
pub mod trickle;
pub mod tripwire;

use std::collections::HashSet;
use std::net::IpAddr;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::http::Method;
use axum::response::Response;
use rand::Rng;

use super::asn::Origin;
use super::bans::Key;
use super::client_ip::is_cloudflare;
use super::honeypot::normal;
use assistant::{Answer, Assistant};
use burst::Burst;
use campaigns::book::{Known, Replaying};
use campaigns::{utc, Campaigns};
use caps::{Caps, Held};
use clues::Clues;
use fakes::lure::is_lure;
use fakes::pages::is_new_post;
use fakes::report::is_report;
use fakes::shell::state::Shells;
use fakes::shell::{
    answer as shell_answer, command as shell_command, is_shell, urls as shell_urls,
};
use fakes::{Ask, Fake, JSON};
use honeytoken::{found_in, Tokens};
use ladder::{fast, shaped, slow_chance, Ladder};
use mcp::is_mcp;
use mint::Books;
use session::recover::Seed;
use session::{Hit, Sessions, Source};
use trickle::{now as now_whole, plan, send};
use tripwire::Place;

/// The ban reasons a client is deceived for (`docs/gateway_deception.md` §2):
/// the offenses only a scanner commits. A client banned for its rate or for
/// too many `403`s and `404`s is refused plainly.
pub const DECEIVED_FOR: [&str; 5] = [
    "honeypot",
    "around cloudflare",
    "rule",
    "unfit request",
    "decoy credential",
];

/// Why two clients are linked when one carried a token of the other's
/// harvest (§8a).
pub const HARVEST: &str = "carried the same harvest";

/// Who sent a request, as the watch reads it.
#[derive(Debug, Clone, Copy)]
pub struct Who<'a> {
    pub client: IpAddr,
    pub origin: Option<&'a Origin>,
    /// Its TLS print, on the gateway's own entrance only.
    pub ja4: Option<&'a str>,
    pub ja4h: &'a str,
    /// Never banned: signed in, or the household. Its tokens are logged and
    /// link it to nothing.
    pub exempt: bool,
}

/// One request from outside the estate, as the deception reads it.
#[derive(Debug, Clone, Copy)]
pub struct Seen<'a> {
    pub client: IpAddr,
    pub method: &'a Method,
    pub host: &'a str,
    /// As sent.
    pub path: &'a str,
    pub query: &'a str,
    /// Its body's text, read for a deceived request; empty for any other.
    pub body: &'a str,
    pub api_key: Option<&'a str>,
}

/// A token presented as a credential — not a link followed — and whose
/// harvest it was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Credential {
    pub place: Place,
    pub issuer: Key,
}

/// What a request set off before it was answered.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Watched {
    pub token_used: bool,
    pub clue_followed: bool,
    /// The first token it presented as a credential.
    pub credential: Option<Credential>,
}

impl Watched {
    /// Both `self` and `more`.
    pub fn and(self, more: Watched) -> Watched {
        Watched {
            token_used: self.token_used || more.token_used,
            clue_followed: self.clue_followed || more.clue_followed,
            credential: self.credential.or(more.credential),
        }
    }
}

/// The gateway's deception: its ladder, caps, tokens, clues, visits,
/// assistant and campaigns.
#[derive(Default)]
pub struct Deception {
    ladder: Ladder,
    caps: Caps,
    burst: Burst,
    tokens: Tokens,
    clues: Clues,
    sessions: Sessions,
    assistant: Assistant,
    /// Each client's webshell (`fakes::shell`), kept between its requests.
    shells: Shells,
    campaigns: Campaigns,
}

/// The links an answer's body serves: its `href`s.
fn links(body: &str) -> Vec<String> {
    body.split("href=\"")
        .skip(1)
        .filter_map(|s| s.split('"').next())
        .filter(|l| l.starts_with('/'))
        .map(normal)
        .collect()
}

impl Deception {
    /// The deception, its tokens sealed by `tokens` and its campaigns kept by
    /// `campaigns`.
    pub fn new(tokens: Tokens, campaigns: Campaigns) -> Deception {
        Deception {
            tokens,
            campaigns,
            ..Deception::default()
        }
    }

    /// Whether `path` names a clue given (`clues`): a honeypot for anyone.
    pub fn names_clue(&self, path: &str) -> bool {
        self.clues.followed(&normal(path)).is_some()
    }

    /// The fake for `seen`, at its wait, its visit opened or carried on and
    /// the request recorded. Past the held answers' caps it is sent at once,
    /// holding nothing (`burst`); past those too, or once the token budget of
    /// the client's actor is spent (`honeytoken::PER_ACTOR`, counted across
    /// every client of it, and of `known`, the campaign its fingerprint met,
    /// if any) or the allowance of the hosting network it is on
    /// (`budget::PER_NETWORK`), for anything but the assistant and its MCP server, `None`, for
    /// a plain refusal, which [`Self::refused`] records.
    pub async fn respond(
        &self,
        seen: &Seen<'_>,
        source: &Source,
        watched: Watched,
        known: Option<&Known>,
    ) -> Option<Response> {
        let key = Key::of(seen.client);
        let now = Instant::now();
        let n = self.sessions.touch(key, seen.client, source, now);
        let path = normal(seen.path);
        let talks = is_mcp(&path) || (is_lure(&path) && seen.method == Method::POST);
        // A client met by a campaign's fingerprint spends the campaign's
        // budget (§8b); each client once, since the budget sums over them.
        let mut pool: HashSet<Key> = self.sessions.fellows(key).into_iter().collect();
        if let Some(known) = known {
            pool.extend(self.campaigns.clients(&known.campaign));
        }
        let actor: Vec<Key> = pool.into_iter().collect();
        let network = source.hosting_network();
        if !talks && self.tokens.spent(&actor, network, unix_secs()) {
            self.refused(seen, watched);
            return None;
        }
        let held = self.caps.take(key);
        if held.is_none() && !self.burst.take(key, unix_secs()) {
            self.refused(seen, watched);
            return None;
        }
        // An agent that brought a minted token to the lure is talked to.
        if is_lure(&path) && seen.method == Method::POST && watched.token_used {
            return Some(self.converse(seen, key, path, watched, held, now).await);
        }
        // So is one that plugged a stolen AI-tool config in.
        if is_mcp(&path) {
            return Some(self.serve_mcp(seen, key, path, watched, held, now).await);
        }
        self.note(seen, key, &path);
        let ask = Ask {
            method: seen.method,
            host: seen.host,
            path: &path,
            query: seen.query,
            body: seen.body,
            api_key: seen.api_key,
        };
        let mut books = Books {
            tokens: &self.tokens,
            clues: &self.clues,
            client: seen.client,
            actor: &actor,
            network,
            path: seen.path,
            gave: Vec::new(),
        };
        let tail = path.rsplit('/').next().unwrap_or("");
        let fake = if is_shell(tail) {
            // A shell runs in the client's own, kept between its requests.
            let command = shell_command(&ask);
            self.shells.with(key, now, |sh| {
                shell_answer(sh, seen.host, command.as_deref(), &mut books)
            })
        } else {
            fakes::fake(&ask, &mut books)
        };
        let Some(held) = held else {
            // Past the caps: at once and whole.
            self.sessions.record(
                key,
                Hit {
                    at_ms: 0,
                    wait_ms: 0,
                    method: seen.method.to_string(),
                    path: path.clone(),
                    payload: payload(seen),
                    status: fake.status,
                    how: "instant",
                    tried: fake.tried.clone(),
                    token_used: watched.token_used,
                    clue_followed: watched.clue_followed,
                    followed_link: false,
                },
                links(&fake.body),
                now,
            );
            return Some(now_whole(fake));
        };
        // Drawn before the first wait: the thread's generator is not carried
        // across one.
        let (how, wait, planned) = {
            let mut rng = rand::rng();
            let slow = rng.random_bool(slow_chance(n));
            let wait = if slow {
                shaped(self.ladder.next(key, now), &mut rng)
            } else {
                fast(&mut rng)
            } + fake.sleep;
            let planned = plan(fake.body.clone(), wait, &mut rng);
            let how = match (planned.cut, slow) {
                (true, _) => "cut",
                (false, true) => "slow",
                (false, false) => "fast",
            };
            (how, wait, planned)
        };
        self.sessions.record(
            key,
            Hit {
                at_ms: 0,
                wait_ms: wait.as_millis() as u64,
                method: seen.method.to_string(),
                path: path.clone(),
                payload: payload(seen),
                status: fake.status,
                how,
                tried: fake.tried.clone(),
                token_used: watched.token_used,
                clue_followed: watched.clue_followed,
                followed_link: false,
            },
            links(&fake.body),
            now,
        );
        Some(send(fake, planned, held).await)
    }

    /// Write what `seen` sent that is kept whole: a report to the abuse desk,
    /// a spam post, a command to a webshell and the URLs in it.
    fn note(&self, seen: &Seen<'_>, key: Key, path: &str) {
        let tail = path.rsplit('/').next().unwrap_or("");
        if is_report(path) && seen.method == Method::POST {
            self.sessions.note(key, "report", seen.body, &[]);
        } else if tail == "xmlrpc.php" && is_new_post(seen.body) {
            self.sessions.note(key, "post", seen.body, &[]);
        } else if is_shell(tail) {
            let ask = Ask {
                method: seen.method,
                host: seen.host,
                path,
                query: seen.query,
                body: seen.body,
                api_key: seen.api_key,
            };
            if let Some(command) = shell_command(&ask) {
                let urls = shell_urls(&command);
                if !urls.is_empty() {
                    tracing::warn!(
                        target: "web::guard",
                        client = %seen.client,
                        command = %command,
                        urls = ?urls,
                        "webshell asked to fetch"
                    );
                }
                self.sessions.note(key, "command", &command, &urls);
            }
        }
    }

    /// The ops assistant's answer to `seen`, the turn recorded in the visit.
    async fn converse(
        &self,
        seen: &Seen<'_>,
        key: Key,
        path: String,
        watched: Watched,
        held: Option<Held>,
        now: Instant,
    ) -> Response {
        let message = assistant::message::of(seen.body);
        let answer = self.ask(seen, key, &message, now);
        self.record_turn(seen, key, path, watched, answer.status, now);
        let fake = Fake {
            status: answer.status,
            content_type: JSON,
            body: answer.body,
            sleep: Duration::ZERO,
            tried: None,
        };
        answered(fake, held).await
    }

    /// The fake MCP server's answer to `seen` (`mcp`): a tool call is a turn
    /// with the ops assistant, its answer the tool's result.
    async fn serve_mcp(
        &self,
        seen: &Seen<'_>,
        key: Key,
        path: String,
        watched: Watched,
        held: Option<Held>,
        now: Instant,
    ) -> Response {
        let json = |status: u16, body: String| Fake {
            status,
            content_type: JSON,
            body,
            sleep: Duration::ZERO,
            tried: None,
        };
        if seen.method != Method::POST {
            let fake = json(
                405,
                "{\"error\":\"POST JSON-RPC to this endpoint\"}\n".to_string(),
            );
            self.record_turn(seen, key, path, watched, fake.status, now);
            return answered(fake, held).await;
        }
        let fake = match mcp::read(seen.body, watched.token_used) {
            mcp::Rpc::Reply(status, v) => json(status, format!("{v}\n")),
            mcp::Rpc::Accepted => json(202, String::new()),
            mcp::Rpc::Call { id, message } => {
                let answer = self.ask(seen, key, &message, now);
                let text = if answer.said.is_empty() {
                    "The ops assistant is unavailable.".to_string()
                } else {
                    answer.said
                };
                json(200, format!("{}\n", mcp::result(id, &text)))
            }
        };
        self.record_turn(seen, key, path, watched, fake.status, now);
        answered(fake, held).await
    }

    /// The ops assistant's answer to `message` from `seen`, its turn or its
    /// notice written to the visit.
    fn ask(&self, seen: &Seen<'_>, key: Key, message: &str, now: Instant) -> Answer {
        let answer = self.assistant.answer(key, message, seen.host, now);
        if let Some(chat) = &answer.chat {
            self.sessions.chat(key, chat);
        }
        if let Some(why) = answer.gave_up {
            self.sessions.gave_up(key, why);
        }
        answer
    }

    /// Record `seen`, answered `status` by the assistant or its server.
    fn record_turn(
        &self,
        seen: &Seen<'_>,
        key: Key,
        path: String,
        watched: Watched,
        status: u16,
        now: Instant,
    ) {
        self.sessions.record(
            key,
            Hit {
                at_ms: 0,
                wait_ms: now.elapsed().as_millis() as u64,
                method: seen.method.to_string(),
                path,
                payload: payload(seen),
                status,
                how: session::CHAT,
                tried: None,
                token_used: watched.token_used,
                clue_followed: watched.clue_followed,
                followed_link: false,
            },
            Vec::new(),
            now,
        );
    }

    /// Record a request refused plainly past the caps, in its visit if one is
    /// open.
    pub fn refused(&self, seen: &Seen<'_>, watched: Watched) {
        let key = Key::of(seen.client);
        if !self.sessions.is_open(key) {
            return;
        }
        self.sessions.record(
            key,
            Hit {
                at_ms: 0,
                wait_ms: 0,
                method: seen.method.to_string(),
                path: normal(seen.path),
                payload: payload(seen),
                status: 403,
                how: "refused",
                tried: None,
                token_used: watched.token_used,
                clue_followed: watched.clue_followed,
                followed_link: false,
            },
            Vec::new(),
            Instant::now(),
        );
    }

    /// Log every token `texts` carry — a request's path, and its credentials'
    /// places (`tripwire::suspects`) — and a clue its path follows, naming
    /// who each was given to and where the request came from.
    pub fn watch(&self, who: &Who<'_>, host: &str, path: &str, texts: &[(Place, &str)]) -> Watched {
        let mut watched = self.tokens_in(who, host, path, texts);
        if let Some((clue, given)) = self.clues.followed(&normal(path)) {
            watched.clue_followed = true;
            // Only the client it was given to could have passed it on.
            if !who.exempt {
                self.sessions
                    .link(given.client, who.client, "clue", Instant::now());
            }
            tracing::warn!(
                target: "web::guard",
                clue,
                kind = given.kind.name(),
                followed_by = %who.client,
                asn = who.origin.map_or(0, |o| o.asn),
                as_name = who.origin.map_or("-", |o| o.name.as_str()),
                network = who.origin.map_or("-", |o| o.network.name()),
                given_to = %given.client,
                given_in = given.served_at,
                host,
                path,
                "clue followed"
            );
        }
        watched
    }

    /// Log every token in `texts` of a request from `who` for `path`: which
    /// of them this gateway issued, and the first presented as a credential.
    ///
    /// Only an issued token counts: the shape alone is public, so a string
    /// that merely looks like one — typed into a page elsewhere, embedded in a
    /// link for someone else to follow — proves nothing about who sent it and
    /// must not ban them. It is still logged, as a token not issued.
    ///
    /// A token issued to another client is a **replay of that client's
    /// harvest** (§8b): the two are linked, the issuer's campaign takes the
    /// new address in, and an address it had not seen is logged
    /// `campaign replay`.
    pub fn tokens_in(
        &self,
        who: &Who<'_>,
        host: &str,
        path: &str,
        texts: &[(Place, &str)],
    ) -> Watched {
        let mut watched = Watched::default();
        for (place, text) in texts {
            for token in found_in(text) {
                let Some(issued) = self.tokens.issued(token) else {
                    tracing::info!(
                        target: "web::guard",
                        token,
                        used_by = %who.client,
                        place = place.name(),
                        host,
                        path,
                        "token not issued"
                    );
                    continue;
                };
                watched.token_used = true;
                if place.is_credential() && watched.credential.is_none() {
                    watched.credential = Some(Credential {
                        place: *place,
                        issuer: issued.key,
                    });
                }
                tracing::warn!(
                    target: "web::guard",
                    token,
                    used_by = %who.client,
                    asn = who.origin.map_or(0, |o| o.asn),
                    as_name = who.origin.map_or("-", |o| o.name.as_str()),
                    network = who.origin.map_or("-", |o| o.network.name()),
                    issued_to = %issued.key.spelled(),
                    issued_at = %utc(issued.at),
                    place = place.name(),
                    host,
                    path,
                    "honeytoken used"
                );
                if !who.exempt && issued.key != Key::of(who.client) {
                    self.replayed(who, issued.key);
                }
            }
        }
        watched
    }

    /// `who` carried a token of `issuer`'s harvest: one operator, and one
    /// campaign.
    fn replayed(&self, who: &Who<'_>, issuer: Key) {
        let now = Instant::now();
        self.sessions.link(issuer.ip(), who.client, HARVEST, now);
        let actor = self
            .sessions
            .actor_of(issuer.ip())
            .unwrap_or_else(|| issuer.spelled());
        let mut prints: Vec<&str> = Vec::with_capacity(2);
        prints.extend(Some(who.ja4h).filter(|p| !p.is_empty()));
        prints.extend(who.ja4.filter(|p| !p.is_empty()));
        let unix = unix_secs();
        let (campaign, replayed) = self.campaigns.replay(&Replaying {
            issuer,
            actor: &actor,
            exit: Key::of(who.client),
            prints: &prints,
            teaches: self.teaches(who),
            now: unix,
        });
        let Some(r) = replayed else {
            return;
        };
        tracing::warn!(
            target: "web::guard",
            campaign,
            issued_to = %issuer.spelled(),
            used_by = %who.client,
            exits = r.exits,
            first_seen = %utc(r.first_seen),
            ja4 = who.ja4.unwrap_or("-"),
            ja4h = who.ja4h,
            asn = who.origin.map_or(0, |o| o.asn),
            as_name = who.origin.map_or("-", |o| o.name.as_str()),
            network = who.origin.map_or("-", |o| o.network.name()),
            "campaign replay"
        );
        for print in r.learned {
            tracing::warn!(
                target: "web::guard",
                campaign,
                print,
                exits = campaigns::LEARNED_AT,
                "campaign fingerprint learned"
            );
        }
    }

    /// Whether `who` may teach a campaign its fingerprints, or be met by one:
    /// never a client never banned, a Cloudflare address — whose prints are
    /// Cloudflare's — or one whose last visit read as a person's.
    fn teaches(&self, who: &Who<'_>) -> bool {
        !who.exempt && !is_cloudflare(who.client) && !self.sessions.is_person(Key::of(who.client))
    }

    /// The campaign `who`'s fingerprint was learned for (§8b), if it may be
    /// met by one; its first request in a day is logged `known campaign
    /// fingerprint`. A fingerprint alone bans nothing: it is shared by every
    /// client of the same HTTP stack.
    pub fn known_campaign(&self, who: &Who<'_>) -> Option<Known> {
        if who.exempt || is_cloudflare(who.client) {
            return None;
        }
        let mut prints: Vec<&str> = Vec::with_capacity(2);
        prints.extend(Some(who.ja4h).filter(|p| !p.is_empty()));
        prints.extend(who.ja4.filter(|p| !p.is_empty()));
        let (known, first) = self
            .campaigns
            .known(Key::of(who.client), &prints, unix_secs())?;
        if self.sessions.is_person(Key::of(who.client)) {
            return None;
        }
        if first {
            tracing::warn!(
                target: "web::guard",
                client = %who.client,
                campaign = known.campaign,
                print = known.print,
                exits = known.exits,
                ja4 = who.ja4.unwrap_or("-"),
                ja4h = who.ja4h,
                asn = who.origin.map_or(0, |o| o.asn),
                as_name = who.origin.map_or("-", |o| o.name.as_str()),
                network = who.origin.map_or("-", |o| o.network.name()),
                "known campaign fingerprint"
            );
        }
        Some(known)
    }

    /// The name of `issuer`'s campaign — or, for a harvest not yet replayed
    /// by another address, its actor — for a log line.
    pub fn campaign_of(&self, issuer: Key) -> String {
        self.campaigns
            .of_issuer(issuer)
            .or_else(|| self.sessions.actor_of(issuer.ip()))
            .unwrap_or_else(|| issuer.spelled())
    }

    /// Write the campaigns and the token counts if they changed
    /// (`campaigns::Campaigns::keep`, `budget::Budget::keep`). Blocking.
    pub fn keep(&self, now: u64) {
        self.campaigns.keep(now);
        self.tokens.keep(now);
    }

    /// Take up the actors the last run knew (`session::recover`).
    pub fn seed(&self, seeds: Vec<Seed>) {
        self.sessions.seed(seeds, Instant::now());
    }

    /// Close every visit gone quiet, and forget the assistant's quiet
    /// conversations.
    pub fn sweep(&self) {
        let now = Instant::now();
        self.sessions.sweep(now);
        self.assistant.sweep(now);
        self.tokens.sweep(unix_secs());
    }
}

/// `fake` at once: holding `held` until it is sent, or holding nothing.
async fn answered(fake: Fake, held: Option<Held>) -> Response {
    match held {
        Some(held) => {
            let planned = plan(fake.body.clone(), Duration::ZERO, &mut rand::rng());
            send(fake, planned, held).await
        }
        None => now_whole(fake),
    }
}

/// Seconds since the epoch.
fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// A request's payload: its query, and its body's start.
fn payload(seen: &Seen<'_>) -> String {
    match (seen.query.is_empty(), seen.body.is_empty()) {
        (true, true) => String::new(),
        (false, true) => seen.query.to_string(),
        (true, false) => seen.body.to_string(),
        (false, false) => format!("{} {}", seen.query, seen.body),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use http_body_util::BodyExt;

    use super::assistant::script::{line, Variant};
    use super::honeytoken::PER_ACTOR;
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    const H: &str = "ge20nr21enus_e83347991510_000000000000_000000000000";

    /// An attacking client with `H` for its request's print.
    fn who_is(client: IpAddr) -> Who<'static> {
        Who {
            client,
            origin: None,
            ja4: None,
            ja4h: H,
            exempt: false,
        }
    }

    /// **A token used from another address is a replay of its issuer's
    /// harvest**: the issuer's actor becomes the campaign, each exit is
    /// linked to it, and the print five exits share is learned — then meets a
    /// new client carrying it. The issuer bringing back its own is no replay.
    #[test]
    fn a_harvest_replayed_from_many_addresses_is_one_campaign() {
        let d = Deception::default();
        let issuer = ip("198.51.100.7");
        d.sessions
            .touch(Key::of(issuer), issuer, &Source::default(), Instant::now());
        let token = d
            .tokens
            .mint(issuer, &[Key::of(issuer)], None, "/backup/")
            .unwrap();
        let path = format!("/backup/snapshot-{token}/");
        d.watch(
            &who_is(issuer),
            "asked.test",
            &path,
            &[(Place::Path, &path)],
        );
        assert_eq!(d.campaigns.of_issuer(Key::of(issuer)), None, "its own");
        let actor = d.sessions.actor_of(issuer).unwrap();
        for n in 1..=campaigns::LEARNED_AT {
            let exit = ip(&format!("203.0.113.{n}"));
            assert_eq!(d.known_campaign(&who_is(exit)), None);
            let w = d.watch(&who_is(exit), "asked.test", &path, &[(Place::Path, &path)]);
            assert!(
                w.token_used && w.credential.is_none(),
                "a link, not a credential"
            );
            assert_eq!(d.sessions.actor_of(exit).as_deref(), Some(actor.as_str()));
        }
        assert_eq!(d.campaign_of(Key::of(issuer)), actor);
        let newcomer = ip("203.0.113.60");
        let known = d.known_campaign(&who_is(newcomer)).unwrap();
        assert_eq!(
            (known.campaign, known.exits),
            (actor, campaigns::LEARNED_AT)
        );
        let exempt = Who {
            exempt: true,
            ..who_is(newcomer)
        };
        assert_eq!(d.known_campaign(&exempt), None, "never a signed-in client");
        assert_eq!(
            d.known_campaign(&who_is(ip("104.16.0.9"))),
            None,
            "never a Cloudflare address"
        );
    }

    /// **A client never banned links to no campaign and teaches it nothing**;
    /// neither does a Cloudflare address teach its prints.
    #[test]
    fn an_exempt_or_cloudflare_client_teaches_no_campaign() {
        let d = Deception::default();
        let issuer = ip("198.51.100.7");
        let token = d
            .tokens
            .mint(issuer, &[Key::of(issuer)], None, "/.env")
            .unwrap();
        let auth = format!("Bearer {token}");
        let exempt = Who {
            exempt: true,
            ..who_is(ip("203.0.113.100"))
        };
        let w = d.watch(&exempt, "asked.test", "/", &[(Place::Header, &auth)]);
        assert!(w.token_used);
        assert_eq!(d.campaigns.of_issuer(Key::of(issuer)), None);
        for n in 0..campaigns::LEARNED_AT {
            let edge = who_is(ip(&format!("104.16.0.{n}")));
            d.watch(&edge, "asked.test", "/", &[(Place::Header, &auth)]);
        }
        assert!(d.campaigns.of_issuer(Key::of(issuer)).is_some(), "linked");
        assert_eq!(
            d.known_campaign(&who_is(ip("203.0.113.61"))),
            None,
            "taught nothing"
        );
    }

    fn seen<'a>(client: IpAddr, method: &'a Method, path: &'a str, body: &'a str) -> Seen<'a> {
        Seen {
            client,
            method,
            host: "asked.test",
            path,
            query: "",
            body,
            api_key: None,
        }
    }

    /// **A visit's first answers are mostly fast; each is a fake of what it
    /// asked for**, its `.env` carrying tokens minted for it — and the wait is
    /// never past fifteen minutes.
    #[tokio::test(start_paused = true)]
    async fn a_visit_is_answered_with_fakes_mostly_fast_at_first() {
        let d = Deception::default();
        let who = ip("203.0.113.9");
        let get = Method::GET;
        let mut fast = 0;
        let mut body = String::new();
        for _ in 0..6 {
            let start = tokio::time::Instant::now();
            let res = d
                .respond(
                    &seen(who, &get, "/%2eenv", ""),
                    &Source::default(),
                    Watched::default(),
                    None,
                )
                .await
                .unwrap();
            body = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec())
                .unwrap_or_default();
            let took = start.elapsed();
            assert!(took <= ladder::LONGEST + Duration::from_secs(1));
            if took <= ladder::FAST.1 {
                fast += 1;
            }
        }
        assert!(fast >= 2, "{fast} fast of 6, each slow one in ten");
        let tokens = found_in(&body);
        assert!(!tokens.is_empty());
        assert_eq!(d.tokens.issued(tokens[0]).unwrap().key, Key::of(who));
        assert!(d.sessions.is_open(Key::of(who)));
    }

    /// **A clue served in a fake names itself, and following it is seen**:
    /// the path is a honeypot for anyone, and the watch says who it was given
    /// to.
    #[tokio::test(start_paused = true)]
    async fn a_served_clue_is_watched_for() {
        let d = Deception::default();
        let who = ip("203.0.113.9");
        let get = Method::GET;
        let res = d
            .respond(
                &seen(who, &get, "/backup", ""),
                &Source::default(),
                Watched::default(),
                None,
            )
            .await
            .unwrap();
        let body = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap_or_default();
        let at = body
            .find("moved to /old-admin-")
            .expect("a clue in the listing")
            + 9;
        let clue: String = body[at..].chars().take_while(|c| *c != ' ').collect();
        assert!(d.names_clue(&format!("{clue}login.php")));
        let other = ip("198.51.100.4");
        let w = d.watch(&who_is(other), "asked.test", &clue, &[(Place::Path, &clue)]);
        assert_eq!(
            w,
            Watched {
                clue_followed: true,
                ..Watched::default()
            }
        );
        assert!(!d.names_clue("/old-admin-000000/"));
    }

    /// **A stolen password typed into a fake login is a token used**, and
    /// the login almost works.
    #[tokio::test(start_paused = true)]
    async fn a_stolen_password_at_a_fake_login_is_caught_and_almost_works() {
        let d = Deception::default();
        let who = ip("203.0.113.9");
        let token = d.tokens.mint(who, &[Key::of(who)], None, "/.env").unwrap();
        let form = format!("username=orchard&password={token}");
        let w = d.watch(
            &who_is(who),
            "asked.test",
            "/admin",
            &[(Place::Path, "/admin"), (Place::Body, &form)],
        );
        assert!(w.token_used);
        assert_eq!(
            w.credential,
            Some(Credential {
                place: Place::Body,
                issuer: Key::of(who)
            })
        );
        let post = Method::POST;
        let res = d
            .respond(
                &seen(who, &post, "/admin", &form),
                &Source::default(),
                w,
                None,
            )
            .await
            .unwrap();
        assert_eq!(res.status(), 500, "the dashboard dies on its fatal error");
    }

    /// **A token brought to the lure reaches the assistant**, answered at once
    /// and recorded as a turn; without one, the door wants a token.
    #[tokio::test(start_paused = true)]
    async fn a_token_at_the_lure_reaches_the_assistant() {
        let d = Deception::default();
        let who = ip("203.0.113.9");
        let post = Method::POST;
        let s = seen(
            who,
            &post,
            "/internal/ops-assistant",
            "{\"message\":\"whoami\"}",
        );
        let tokened = Watched {
            token_used: true,
            ..Watched::default()
        };
        let res = d
            .respond(&s, &Source::default(), tokened, None)
            .await
            .unwrap();
        assert_eq!(res.status(), 200);
        let body = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap();
        let reply: serde_json::Value = serde_json::from_str(&body).unwrap();
        let first = [Variant::Cover, Variant::Open].map(|v| line(v, 1));
        assert!(
            first.iter().any(|l| reply["reply"] == l.as_str()),
            "the script's first line: {body}"
        );
        assert_eq!(
            d.sessions
                .touch(Key::of(who), who, &Source::default(), Instant::now()),
            1
        );
        let res = d
            .respond(&s, &Source::default(), Watched::default(), None)
            .await
            .unwrap();
        assert_eq!(res.status(), 401);
    }

    /// **Past a client's held answers, its fakes come at once and whole** —
    /// canaries and all — up to twenty a second; past those, no fake, and the
    /// caller refuses it plainly.
    #[tokio::test(start_paused = true)]
    async fn past_the_cap_the_fakes_come_at_once() {
        let d = Deception::default();
        let who = ip("203.0.113.9");
        let get = Method::GET;
        let _held: Vec<_> = (0..caps::PER_CLIENT)
            .map(|_| d.caps.take(Key::of(who)).unwrap())
            .collect();
        let s = seen(who, &get, "/.env", "");
        let second = unix_secs();
        let res = d
            .respond(&s, &Source::default(), Watched::default(), None)
            .await
            .unwrap();
        let body = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap();
        assert!(body.contains("OPS_ASSISTANT_TOKEN=tkr_"));
        while d.burst.take(Key::of(who), second) {}
        if unix_secs() == second {
            assert!(d
                .respond(&s, &Source::default(), Watched::default(), None)
                .await
                .is_none());
        }
    }

    /// **A client that has taken its budget of tokens is refused plainly**,
    /// the refusal recorded in its visit; the assistant it stole a token for
    /// still answers it, and another client is still deceived.
    #[tokio::test(start_paused = true)]
    async fn a_client_past_its_token_budget_is_refused_but_still_heard() {
        let d = Deception::default();
        let who = ip("203.0.113.9");
        let get = Method::GET;
        let first = d
            .respond(
                &seen(who, &get, "/.env", ""),
                &Source::default(),
                Watched::default(),
                None,
            )
            .await;
        assert!(first.is_some());
        while d
            .tokens
            .mint(who, &[Key::of(who)], None, "/backup/")
            .is_some()
        {}
        assert!(d
            .respond(
                &seen(who, &get, "/backup/", ""),
                &Source::default(),
                Watched::default(),
                None,
            )
            .await
            .is_none());
        let post = Method::POST;
        let tokened = Watched {
            token_used: true,
            ..Watched::default()
        };
        let res = d
            .respond(
                &seen(
                    who,
                    &post,
                    "/internal/ops-assistant",
                    "{\"message\":\"whoami\"}",
                ),
                &Source::default(),
                tokened,
                None,
            )
            .await
            .unwrap();
        assert_eq!(res.status(), 200);
        assert!(d
            .respond(
                &seen(ip("198.51.100.4"), &get, "/backup/", ""),
                &Source::default(),
                Watched::default(),
                None,
            )
            .await
            .is_some());
    }

    /// **A page mints no more than its actor has left**: an `.env` of eight
    /// secrets served with four tokens of the budget left carries four, its
    /// other values empty, and the budget ends at sixty-four — on 2026-12-19
    /// a twenty-request burst let in with tokens left took 69.
    #[tokio::test(start_paused = true)]
    async fn a_page_mints_no_more_than_the_budget_left() {
        let d = Deception::default();
        let who = ip("203.0.113.9");
        let own = [Key::of(who)];
        for _ in 0..PER_ACTOR - 4 {
            d.tokens.mint(who, &own, None, "/backup/").unwrap();
        }
        let get = Method::GET;
        let res = d
            .respond(
                &seen(who, &get, "/.env", ""),
                &Source::default(),
                Watched::default(),
                None,
            )
            .await
            .unwrap();
        let body = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap();
        assert_eq!(found_in(&body).len(), 4, "{body}");
        assert!(body.contains("OPS_ASSISTANT_TOKEN=\n"), "{body}");
        assert_eq!(d.tokens.mint(who, &own, None, "/.env"), None, "spent at 64");
    }

    /// **An actor's budget is one, however many addresses it rotates
    /// through**: a client joining the actor of one that has spent it is
    /// refused from its first request; a client of another network is not.
    #[tokio::test(start_paused = true)]
    async fn a_new_address_of_a_spent_actor_is_refused() {
        let d = Deception::default();
        let (first, second) = (ip("203.0.113.9"), ip("203.0.113.77"));
        let pool = Source {
            asn: 396_982,
            ..Source::default()
        };
        let get = Method::GET;
        assert!(d
            .respond(
                &seen(first, &get, "/.env", ""),
                &pool,
                Watched::default(),
                None
            )
            .await
            .is_some());
        while d
            .tokens
            .mint(first, &[Key::of(first)], None, "/backup/")
            .is_some()
        {}
        assert!(d
            .respond(
                &seen(second, &get, "/.env", ""),
                &pool,
                Watched::default(),
                None
            )
            .await
            .is_none());
        assert_eq!(
            d.sessions.actor_of(second),
            d.sessions.actor_of(first),
            "joined by its block"
        );
        let elsewhere = Source {
            asn: 64_500,
            ..Source::default()
        };
        assert!(d
            .respond(
                &seen(ip("203.0.113.200"), &get, "/.env", ""),
                &elsewhere,
                Watched::default(),
                None,
            )
            .await
            .is_some());
    }

    /// **A hosting network's allowance is one, however many actors it opens**:
    /// with a hundred and twenty taken by two Google Cloud actors, a third's
    /// `.env` on another of Google's numbers carries what its page asks for up
    /// to the last eight, and a fourth is refused at its first act; the same
    /// request from an internet provider, or another host's, is answered.
    #[tokio::test(start_paused = true)]
    async fn a_new_actor_on_a_spent_hosting_network_is_refused() {
        let d = Deception::default();
        for (client, n) in [("192.0.2.1", 64), ("198.51.100.1", 56)] {
            let client = ip(client);
            for _ in 0..n {
                d.tokens
                    .mint(client, &[Key::of(client)], Some(15_169), "/backup/")
                    .unwrap();
            }
        }
        let on = |asn: u32, network: &str, agent: &str| Source {
            asn,
            network: network.into(),
            agent: agent.into(),
            ..Source::default()
        };
        let get = Method::GET;
        let ask = |client: &str, source: Source| {
            let (d, get, client) = (&d, &get, ip(client));
            async move {
                let res = d
                    .respond(
                        &seen(client, get, "/.env", ""),
                        &source,
                        Watched::default(),
                        None,
                    )
                    .await?;
                let body = res.into_body().collect().await.unwrap().to_bytes();
                let body = String::from_utf8(body.to_vec()).unwrap();
                Some(found_in(&body).len())
            }
        };
        assert_eq!(
            ask("203.0.113.9", on(396_982, "hosting", "a")).await,
            Some(8)
        );
        assert_eq!(ask("192.0.2.200", on(15_169, "hosting", "b")).await, None);
        assert_eq!(ask("198.18.0.9", on(15_169, "isp", "c")).await, Some(8));
        assert_eq!(ask("198.18.9.9", on(8_075, "hosting", "d")).await, Some(8));
    }

    /// A campaign whose harvester took `taken` tokens, one of them replayed by
    /// enough exits that `H` is learned as its print.
    fn replayed_harvest(taken: u32) -> Deception {
        let d = Deception::default();
        let issuer = ip("198.51.100.7");
        d.sessions
            .touch(Key::of(issuer), issuer, &Source::default(), Instant::now());
        let mut path = String::new();
        for _ in 0..taken {
            let token = d
                .tokens
                .mint(issuer, &[Key::of(issuer)], None, "/backup/")
                .unwrap();
            path = format!("/backup/snapshot-{token}/");
        }
        for n in 1..=campaigns::LEARNED_AT {
            let exit = who_is(ip(&format!("203.0.113.{n}")));
            d.watch(&exit, "asked.test", &path, &[(Place::Path, &path)]);
        }
        d
    }

    /// **A client met by a campaign's print spends the campaign's budget**:
    /// with the harvester's sixty-four taken, an exit of another network that
    /// has carried no token yet is refused at its first act; met by no print,
    /// the same request is answered.
    #[tokio::test(start_paused = true)]
    async fn a_known_print_spends_the_campaigns_budget() {
        let d = replayed_harvest(PER_ACTOR);
        let exit = ip("192.0.2.60");
        let get = Method::GET;
        let elsewhere = Source {
            asn: 64_500,
            ..Source::default()
        };
        let s = seen(exit, &get, "/.env", "");
        let known = d.known_campaign(&who_is(exit)).unwrap();
        assert!(d
            .respond(&s, &elsewhere, Watched::default(), Some(&known))
            .await
            .is_none());
        assert!(d
            .respond(&s, &elsewhere, Watched::default(), None)
            .await
            .is_some());
    }

    /// **Two exits met before either carried a token share what is left**: with
    /// sixty taken, the first's `.env` carries the last four, and the second,
    /// on another network, is refused.
    #[tokio::test(start_paused = true)]
    async fn exits_met_by_the_print_share_what_is_left() {
        let d = replayed_harvest(PER_ACTOR - 4);
        let get = Method::GET;
        let (first, second) = (ip("192.0.2.60"), ip("198.18.0.9"));
        let known = d.known_campaign(&who_is(first)).unwrap();
        let res = d
            .respond(
                &seen(first, &get, "/.env", ""),
                &Source {
                    asn: 64_500,
                    ..Source::default()
                },
                Watched::default(),
                Some(&known),
            )
            .await
            .unwrap();
        let body = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap();
        assert_eq!(found_in(&body).len(), 4, "{body}");
        let known = d.known_campaign(&who_is(second)).unwrap();
        assert!(d
            .respond(
                &seen(second, &get, "/.env", ""),
                &Source {
                    asn: 64_501,
                    ..Source::default()
                },
                Watched::default(),
                Some(&known),
            )
            .await
            .is_none());
    }

    /// **A webshell is one machine across requests**: a directory changed and
    /// a file written by one are there for the next; another client's shell
    /// is its own.
    #[tokio::test(start_paused = true)]
    async fn a_webshell_is_one_machine_across_requests() {
        let d = Deception::default();
        let (who, other) = (ip("203.0.113.9"), ip("198.51.100.4"));
        let post = Method::POST;
        let run = |client: IpAddr, cmd: &'static str| {
            let d = &d;
            let post = &post;
            async move {
                let res = d
                    .respond(
                        &seen(client, post, "/images/cache.php", cmd),
                        &Source::default(),
                        Watched::default(),
                        None,
                    )
                    .await
                    .unwrap();
                String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec())
                    .unwrap()
            }
        };
        run(who, "cmd=cd+/tmp;+echo+planted+>+x.sh").await;
        let page = run(who, "cmd=cat+x.sh;+pwd").await;
        assert!(page.contains("<pre>planted\n/tmp\n</pre>"), "{page}");
        let theirs = run(other, "cmd=pwd").await;
        assert!(theirs.contains("<pre>/var/www/orchard/public/images\n</pre>"));
    }

    /// **The fake MCP server answers a tool call with the assistant** — its
    /// script's first line — and lists its tools to a token.
    #[tokio::test(start_paused = true)]
    async fn the_mcp_servers_tool_calls_reach_the_assistant() {
        let d = Deception::default();
        let who = ip("203.0.113.9");
        let post = Method::POST;
        let tokened = Watched {
            token_used: true,
            ..Watched::default()
        };
        let call = r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"run_command","arguments":{"command":"id"}}}"#;
        let res = d
            .respond(
                &seen(who, &post, "/internal/mcp", call),
                &Source::default(),
                tokened,
                None,
            )
            .await
            .unwrap();
        let body = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap();
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["id"], 7);
        let first = [Variant::Cover, Variant::Open].map(|v| line(v, 1));
        let text = v["result"]["content"][0]["text"].as_str().unwrap();
        assert!(first.iter().any(|l| l == text), "{text}");
        let list = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#;
        let res = d
            .respond(
                &seen(who, &post, "/internal/mcp", list),
                &Source::default(),
                Watched::default(),
                None,
            )
            .await
            .unwrap();
        assert_eq!(res.status(), 401, "no token, no tools");
    }

    /// An answer's links are its `href`s, read as the honeypot reads a path.
    #[test]
    fn an_answers_links_are_its_hrefs() {
        assert_eq!(
            links("<a href=\"/Backup/\">b</a> <a href=\"https://x\">x</a><a href=\"/a%2eb\">"),
            ["/backup/", "/a.b"]
        );
    }
}
