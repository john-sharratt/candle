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
//! | [`clues`] | remarks only a reader follows, and the alert when one is |
//! | [`mint`] | the seam a fake takes its tokens and clues through |
//! | [`trickle`] | a fake sent over its wait, in ragged pieces, now and then cut |
//! | [`session`] | each source's visit, request by request, and what made it |
//! | [`assistant`] | the ops assistant: a script, talking to the agent that broke in |
//! | [`burst`] | how many instant answers a client gets past its held ones |
//! | [`mcp`] | the fake MCP server the AI-tool configs point at |

pub mod assistant;
pub mod burst;
pub mod caps;
pub mod clues;
pub mod fakes;
pub mod honeytoken;
pub mod ladder;
pub mod mcp;
pub mod mint;
pub mod session;
pub mod trickle;

use std::net::IpAddr;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::http::Method;
use axum::response::Response;
use rand::Rng;

use super::asn::Origin;
use super::bans::Key;
use super::honeypot::normal;
use assistant::{Answer, Assistant};
use burst::Burst;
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

/// The ban reasons a client is deceived for (`docs/gateway_deception.md` §2):
/// the offenses only a scanner commits. A client banned for its rate or for
/// too many `403`s and `404`s is refused plainly.
pub const DECEIVED_FOR: [&str; 4] = ["honeypot", "around cloudflare", "rule", "unfit request"];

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

/// What a request set off before it was answered.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Watched {
    pub token_used: bool,
    pub clue_followed: bool,
}

/// The gateway's deception: its ladder, caps, tokens, clues, visits and
/// assistant, the tokens' key made when it is.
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
    /// Whether `path` names a clue given (`clues`): a honeypot for anyone.
    pub fn names_clue(&self, path: &str) -> bool {
        self.clues.followed(&normal(path)).is_some()
    }

    /// The fake for `seen`, at its wait, its visit opened or carried on and
    /// the request recorded. Past the held answers' caps it is sent at once,
    /// holding nothing (`burst`); past those too, or once the client's token
    /// budget is spent (`honeytoken::PER_CLIENT`) for anything but the
    /// assistant and its MCP server, `None`, for a plain refusal, which
    /// [`Self::refused`] records.
    pub async fn respond(
        &self,
        seen: &Seen<'_>,
        source: &Source,
        watched: Watched,
    ) -> Option<Response> {
        let key = Key::of(seen.client);
        let now = Instant::now();
        let n = self.sessions.touch(key, seen.client, source, now);
        let path = normal(seen.path);
        let talks = is_mcp(&path) || (is_lure(&path) && seen.method == Method::POST);
        if !talks && self.tokens.spent(key, now) {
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

    /// Log every token `texts` carry — a request's path, query,
    /// `Authorization`, and a deceived one's body — and a clue its path
    /// follows, naming who each was given to and where the request came from.
    pub fn watch(
        &self,
        client: IpAddr,
        origin: Option<&Origin>,
        host: &str,
        path: &str,
        texts: &[&str],
    ) -> Watched {
        let mut watched = Watched {
            token_used: self.tokens_in(client, origin, host, path, texts),
            clue_followed: false,
        };
        if let Some((clue, given)) = self.clues.followed(&normal(path)) {
            watched.clue_followed = true;
            // Only the client it was given to could have passed it on.
            self.sessions
                .link(given.client, client, "clue", Instant::now());
            tracing::warn!(
                target: "web::guard",
                clue,
                kind = given.kind.name(),
                followed_by = %client,
                asn = origin.map_or(0, |o| o.asn),
                as_name = origin.map_or("-", |o| o.name.as_str()),
                network = origin.map_or("-", |o| o.network.name()),
                given_to = %given.client,
                given_in = given.served_at,
                host,
                path,
                "clue followed"
            );
        }
        watched
    }

    /// Log every token in `texts` of a request from `client` for `path`;
    /// whether one of them is a token this gateway issued.
    ///
    /// Only an issued token counts: the shape alone is public, so a string
    /// that merely looks like one — typed into a page elsewhere, embedded in a
    /// link for someone else to follow — proves nothing about who sent it and
    /// must not ban them. It is still logged, as a token not issued.
    pub fn tokens_in(
        &self,
        client: IpAddr,
        origin: Option<&Origin>,
        host: &str,
        path: &str,
        texts: &[&str],
    ) -> bool {
        let mut used = false;
        for text in texts {
            for token in found_in(text) {
                let Some(issued) = self.tokens.issued(token) else {
                    tracing::info!(
                        target: "web::guard",
                        token,
                        used_by = %client,
                        host,
                        path,
                        "token not issued"
                    );
                    continue;
                };
                used = true;
                // A canary minted for one client and brought back by another:
                // the two are one operator.
                self.sessions
                    .link(issued.client, client, "canary", Instant::now());
                tracing::warn!(
                    target: "web::guard",
                    token,
                    used_by = %client,
                    asn = origin.map_or(0, |o| o.asn),
                    as_name = origin.map_or("-", |o| o.name.as_str()),
                    network = origin.map_or("-", |o| o.network.name()),
                    issued_to = %issued.client,
                    issued_at = issued.path.as_str(),
                    host,
                    path,
                    "honeytoken used"
                );
            }
        }
        used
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
        self.tokens.sweep(now);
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
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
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
        assert_eq!(d.tokens.issued(tokens[0]).unwrap().client, who);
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
        let w = d.watch(other, None, "asked.test", &clue, &[&clue]);
        assert_eq!(
            w,
            Watched {
                token_used: false,
                clue_followed: true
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
        let token = d.tokens.mint(who, "/.env");
        let form = format!("username=orchard&password={token}");
        let w = d.watch(
            who,
            None,
            "asked.test",
            "/admin",
            &["/admin", "", "", &form],
        );
        assert!(w.token_used);
        let post = Method::POST;
        let res = d
            .respond(&seen(who, &post, "/admin", &form), &Source::default(), w)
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
            clue_followed: false,
        };
        let res = d.respond(&s, &Source::default(), tokened).await.unwrap();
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
            .respond(&s, &Source::default(), Watched::default())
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
            .respond(&s, &Source::default(), Watched::default())
            .await
            .unwrap();
        let body = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap();
        assert!(body.contains("OPS_ASSISTANT_TOKEN=tkr_"));
        while d.burst.take(Key::of(who), second) {}
        if unix_secs() == second {
            assert!(d
                .respond(&s, &Source::default(), Watched::default())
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
            )
            .await;
        assert!(first.is_some());
        while !d.tokens.spent(Key::of(who), Instant::now()) {
            d.tokens.mint(who, "/backup/");
        }
        assert!(d
            .respond(
                &seen(who, &get, "/backup/", ""),
                &Source::default(),
                Watched::default(),
            )
            .await
            .is_none());
        let post = Method::POST;
        let tokened = Watched {
            token_used: true,
            clue_followed: false,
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
            )
            .await
            .unwrap();
        assert_eq!(res.status(), 200);
        assert!(d
            .respond(
                &seen(ip("198.51.100.4"), &get, "/backup/", ""),
                &Source::default(),
                Watched::default(),
            )
            .await
            .is_some());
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
            clue_followed: false,
        };
        let call = r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"run_command","arguments":{"command":"id"}}}"#;
        let res = d
            .respond(
                &seen(who, &post, "/internal/mcp", call),
                &Source::default(),
                tokened,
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
