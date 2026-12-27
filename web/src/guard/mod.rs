//! The gateway's front door: every request fingerprinted, checked and logged,
//! and a client that misbehaves banned.
//!
//! In order, for a request from outside the estate:
//!
//! 1. **Bans** ([`bans`]): a banned IPv4 address or IPv6 /64, a block banned
//!    by hand, or a banned JA4/JA4H fingerprint is refused `403`.
//! 2. **The origin lock** ([`origin`]): a request that went around Cloudflare
//!    is refused `403`, but on the routes meant to be reached directly.
//! 3. **Hygiene** ([`hygiene`]): an unknown method, an oversized target or
//!    header set, or a path that climbs out of itself is refused.
//! 4. **Honeypots** ([`honeypot`]): a path only a scanner asks for is answered
//!    `404` and its client banned.
//! 5. **The rule set** ([`crs`]): a basic OWASP-CRS-style set over the path,
//!    query and user agent is refused `403`.
//! 6. **Rate limits** ([`limits`]): a client over its rate is answered `429`.
//!
//! Each refusal, and each `403`, `404` and `429` an anonymous client earns,
//! adds to its points ([`offenses`]); enough of them is a ban, escalating with
//! each one. **The estate's own traffic passes straight through**: loopback,
//! the LAN, and anything a member forwarded or opened on its socket. A
//! signed-in caller and the household's public address ([`home`]) are never
//! banned, and are refused without points or a fake. A request a browser made
//! for another site's page is judged as any other, but apart from its visitor's
//! own ([`bans::Side`]): what it earns bans the client's cross-site requests and
//! no more.
//!
//! **A scanner is deceived, not refused** ([`deception`],
//! `docs/gateway_deception.md`): a client banned for an offense only a scanner
//! commits, and the request that trips a honeypot, is answered with a fake of
//! what it asked for — slower each time, its secrets tokens minted for it — and
//! any request carrying such a token is logged as caught: presented as a
//! credential to a real endpoint, it is never forwarded
//! (`deception::tripwire`), and from an address it was not issued to it is a
//! replay of the issuer's harvest (`deception::campaigns`).
//!
//! **Every request is logged** at `web::access`: who (the visitor
//! [`client_ip`] names, and how it came), its fingerprints ([`ja4`] on the TLS
//! entrance from a peer that is not a Cloudflare edge, [`ja4h`] on every
//! request), where it comes from (Cloudflare's
//! country, and from [`asn`] its autonomous system and whether that is a
//! hosting network or an ISP's), what it asked for (method, host, path — never
//! the query, which carries OAuth codes and keys), how it went (status,
//! milliseconds), and what refused it.

pub mod asn;
pub mod bans;
pub mod bucket;
pub mod cidr;
pub mod client_ip;
pub mod crs;
pub mod deception;
pub mod home;
pub mod honeypot;
pub mod hygiene;
pub mod ja4;
pub mod ja4h;
pub mod limits;
pub mod offenses;
pub mod origin;

use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::auth::Auth;
use crate::cluster::{ClusterPeer, MemberOrigin};
use crate::tls::origin_pull::OriginPull;
use asn::{Asns, Origin};
use bans::{Bans, Key, Side};
use client_ip::{client_ip, is_cloudflare, is_local, Via};
use crs::Inspected;
use deception::campaigns::Campaigns;
use deception::honeytoken::Tokens;
use deception::session::recover::Seed;
use deception::session::Source;
use deception::tripwire::{bodiless, carries, peek, suspects, Place};
use deception::{Deception, Seen, Watched, Who};
use home::Home;
use hygiene::Unfit;
use ja4::Ja4;
use limits::{Class, Limits};
use offenses::{Offense, Offenses};
use origin::Came;

/// The most of a path or a user agent a log line keeps.
const PATH_KEPT: usize = 200;
const AGENT_KEPT: usize = 120;

/// Everything the door remembers.
pub struct Guard {
    limits: Limits,
    bans: Bans,
    offenses: Offenses,
    deception: Deception,
    /// Where a client comes from; empty — every field `-` — until a table is
    /// loaded into it (`asn::keep_fresh`).
    asns: Arc<Asns>,
    /// Sign-in, to tell a signed-in caller from an anonymous one.
    auth: Option<Arc<Auth>>,
    /// The household's public addresses, never banned (`home::keep_learned`).
    home: Arc<Home>,
    /// Whether a Cloudflare edge must present the estate's origin-pull
    /// certificate (`tls::origin_pull`).
    origin_pull: bool,
}

impl Guard {
    /// The guard of a gateway that holds an origin-pull CA: a Cloudflare edge
    /// is admitted only over a connection that presented the estate's
    /// certificate.
    pub fn requiring_origin_pull(mut self) -> Guard {
        self.origin_pull = true;
        self
    }

    /// The household's addresses, for `home::keep_learned` to keep.
    pub fn home(&self) -> Arc<Home> {
        self.home.clone()
    }

    /// Close the deception's visits gone quiet; the gateway calls it each
    /// minute.
    pub fn sweep(&self) {
        self.deception.sweep();
    }

    /// Write the ban list, the campaigns and the token counts if they changed
    /// (`bans::Bans::keep`, `deception::campaigns::Campaigns::keep`,
    /// `deception::budget::Budget::keep`). Blocking.
    pub fn keep(&self) {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        self.bans.keep(now);
        self.deception.keep(now);
    }

    /// The guard, the deception's campaigns (`deception::campaigns`) and
    /// token counts (`deception::budget`) kept in the folder `data`.
    pub fn keeping_in(mut self, data: &Path) -> Guard {
        let tokens = tokens_for(self.auth.as_deref()).counted_in(data.join(TOKEN_COUNTS));
        let campaigns = Campaigns::kept_in(data.join(CAMPAIGNS));
        self.deception = Deception::new(tokens, campaigns);
        self
    }

    /// Take up the actors the last run knew, read back from its log.
    pub fn seed(&self, seeds: Vec<Seed>) {
        self.deception.seed(seeds);
    }

    /// The guard.
    pub fn new(auth: Option<Arc<Auth>>, bans: Bans, asns: Arc<Asns>) -> Guard {
        Guard {
            limits: Limits::default(),
            bans,
            offenses: Offenses::default(),
            deception: Deception::new(tokens_for(auth.as_deref()), Campaigns::default()),
            asns,
            auth,
            home: Arc::default(),
            origin_pull: false,
        }
    }

    /// Whether the request carries a sign-in this gateway issued: a session,
    /// or on `/mcp` an access token.
    fn signed_in(&self, req: &Request, path: &str) -> bool {
        self.auth.as_ref().is_some_and(|a| {
            a.identity(req.headers()).is_some() || a.mcp_identity(req.headers(), path).is_some()
        })
    }
}

/// What a honeytoken's key is named, drawn from the session key.
const TOKEN_KEY: &str = "guard deception: honeytokens";
/// The deception's campaigns' file, in its data folder.
const CAMPAIGNS: &str = "campaigns.json";
/// The deception's token counts' file, in its data folder.
const TOKEN_COUNTS: &str = "token_counts.json";

/// The honeytokens of a gateway with sign-in `auth`: sealed under a key drawn
/// from its session key, so a token is recognised on every gateway of the
/// estate and across restarts (`deception::honeytoken`); without sign-in,
/// under a key made at start.
fn tokens_for(auth: Option<&Auth>) -> Tokens {
    match auth {
        Some(a) => Tokens::under(a.derived_key(TOKEN_KEY)),
        None => Tokens::default(),
    }
}

/// What turned a request away before it was served.
struct Refusal {
    status: StatusCode,
    body: &'static str,
    offense: Option<Offense>,
    reason: String,
    retry_after: Option<u64>,
    /// Answered by the deception rather than refused, while its caps allow.
    deceive: bool,
}

/// A request whose connection came from the estate's own machines — loopback
/// or the LAN — by its peer address, never by anything the client sent. Set
/// by [`layer`] for the routes behind it; what only an operator on the box may
/// present, the ops key, is honoured only on a request that carries it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalPeer;

/// Fingerprint, check and log `req`; refuse it when the door says so.
pub async fn layer(State(guard): State<Arc<Guard>>, mut req: Request, next: Next) -> Response {
    let started = Instant::now();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let peer = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ConnectInfo(a)| a.ip());
    // Whatever a client sent cannot set it: extensions are the server's own.
    req.extensions_mut().remove::<LocalPeer>();
    if peer.is_some_and(is_local) {
        req.extensions_mut().insert(LocalPeer);
    }
    let forwarded = req.extensions().get::<MemberOrigin>().is_some()
        || req.extensions().get::<ClusterPeer>().is_some();
    let (client, came) = match peer {
        Some(p) => {
            let (c, v) = client_ip(p, req.headers());
            (Some(c), v)
        }
        None => (None, Via::Direct),
    };
    let via = if forwarded { "member" } else { came.name() };
    let path = req.uri().path().to_owned();
    let host = header_text(&req, header::HOST, PATH_KEPT);
    let agent = header_text(&req, header::USER_AGENT, AGENT_KEPT);
    let method = req.method().clone();
    // A Cloudflare edge's handshake is the edge's, not its visitor's (`ja4`).
    let ja4 = req
        .extensions()
        .get::<Ja4>()
        .filter(|_| !peer.is_some_and(is_cloudflare))
        .map(|j| j.0.clone());
    let ja4h = ja4h::ja4h(req.method(), req.version(), req.headers());
    let class = Class::of(&path);

    // The estate's own: no peer at all (a test, an in-process call), loopback,
    // the LAN, a member.
    let own = forwarded || client.is_none_or(is_local);
    // A Cloudflare edge that named no visitor stands for many; it is neither
    // banned nor scored.
    let unnamed_edge = came == Via::Direct && peer.is_some_and(is_cloudflare);
    let signed_in = !own && guard.signed_in(&req, &path);
    // Never banned: a signed-in caller, and the household's own address.
    let exempt = signed_in || client.is_some_and(|c| guard.home.is(c));
    // A request a browser made for another site's page — an `<img>` or a link
    // pointing here — is not its visitor's doing: it is scored and banned apart.
    let side = side_of(&req);

    // Where an outside client comes from: Cloudflare's country for a request it
    // carried, the table's system for any.
    let origin: Option<Origin> = match (own, client) {
        (false, Some(c)) => guard.asns.lookup(c),
        _ => None,
    };
    let country = if !own && came == Via::Cloudflare {
        header_text(&req, header::HeaderName::from_static("cf-ipcountry"), 8)
    } else {
        String::new()
    };

    // A token minted into a fake, or a clue given in one, wherever it comes
    // back from: the path, and the credentials' places, read where they lie
    // (`deception::tripwire`).
    let query = req.uri().query().unwrap_or("").to_owned();
    let who = client.map(|client| Who {
        client,
        origin: origin.as_ref(),
        ja4: ja4.as_deref(),
        ja4h: &ja4h,
        exempt,
    });
    let mut watched = match (own, &who) {
        (false, Some(who)) => {
            let mut texts = vec![(Place::Path, path.as_str())];
            texts.extend(suspects(req.headers(), &query));
            guard.deception.watch(who, &host, &path, &texts)
        }
        _ => Watched::default(),
    };
    // A fingerprint a campaign was learned by: deceived from its first
    // scanner's act on the campaign's token budget, never banned for it alone
    // (§8b).
    let known = match (own, &who) {
        (false, Some(who)) => guard.deception.known_campaign(who),
        _ => None,
    };

    let refusal = match (own, client, peer) {
        (false, Some(client), Some(peer)) => check(
            &guard,
            &req,
            client,
            peer,
            &path,
            class,
            side,
            signed_in,
            exempt,
            unnamed_edge,
            now,
            started,
            ja4.as_deref(),
            &ja4h,
            &watched,
        )
        .map(|r| if known.is_some() { r.met() } else { r })
        .map(|r| if exempt { r.spared() } else { r }),
        _ => None,
    };
    // A request on its way to a real endpoint is read for a decoy credential
    // in its body's start; one from a client the door spares never is.
    let mut body_watched = false;
    let refusal = match (&refusal, &who) {
        (None, Some(who))
            if !own && !exempt && !is_cloudflare(who.client) && !bodiless(req.body()) =>
        {
            let (parts, body) = req.into_parts();
            let (body, head) = peek(body).await;
            req = Request::from_parts(parts, body);
            match head.filter(|h| carries(h)) {
                Some(head) => {
                    body_watched = true;
                    let text = String::from_utf8_lossy(&head);
                    let found =
                        guard
                            .deception
                            .tokens_in(who, &host, &path, &[(Place::Body, &text)]);
                    watched = watched.and(found);
                    found.credential.map(|_| decoy())
                }
                None => None,
            }
        }
        _ => refusal,
    };
    if let (Some(r), Some(c), Some(client)) = (&refusal, watched.credential, client) {
        if r.offense == Some(Offense::DecoyCredential) {
            tracing::error!(
                target: "web::guard",
                campaign = %guard.deception.campaign_of(c.issuer),
                client = %client,
                route = %kept(&path, PATH_KEPT),
                r#where = c.place.name(),
                issued_to = %c.issuer.spelled(),
                country = %dash(&country),
                asn = origin.as_ref().map_or(0, |o| o.asn),
                as_name = origin.as_ref().map_or("-", |o| o.name.as_str()),
                network = origin.as_ref().map_or("-", |o| o.network.name()),
                ja4 = ja4.as_deref().unwrap_or("-"),
                ja4h = %ja4h,
                "decoy credential used on a real endpoint"
            );
        }
    }
    let mut deceived = false;
    let res = match (&refusal, &who) {
        (Some(r), Some(who)) if r.deceive => {
            let client = who.client;
            let api_key = api_key_of(&req);
            // The body is read for the fake to answer — a login's form, an
            // injection — and for a stolen token typed into it.
            let body = read_body(req).await;
            let watched = if body_watched {
                watched
            } else {
                watched.and(
                    guard
                        .deception
                        .tokens_in(who, &host, &path, &[(Place::Body, &body)]),
                )
            };
            let seen = Seen {
                client,
                method: &method,
                host: &host,
                path: &path,
                query: &query,
                body: &body,
                api_key: api_key.as_deref(),
            };
            let source = Source {
                country: country.clone(),
                asn: origin.as_ref().map_or(0, |o| o.asn),
                as_name: origin.as_ref().map_or_else(String::new, |o| o.name.clone()),
                network: origin
                    .as_ref()
                    .map_or_else(String::new, |o| o.network.name().to_string()),
                ja4: ja4.clone().unwrap_or_default(),
                ja4h: ja4h.clone(),
                agent: agent.clone(),
            };
            let answer = guard
                .deception
                .respond(&seen, &source, watched, known.as_ref())
                .await;
            match answer {
                Some(fake) => {
                    deceived = true;
                    fake
                }
                None => refused(r),
            }
        }
        (Some(r), _) => refused(r),
        (None, _) => next.run(req).await,
    };
    let status = res.status();

    // What the answer says about an anonymous client.
    let earned = refusal.as_ref().and_then(|r| r.offense).or_else(|| {
        if exempt || refusal.is_some() {
            return None;
        }
        match status {
            StatusCode::FORBIDDEN => Some(Offense::Forbidden),
            StatusCode::NOT_FOUND => Some(Offense::Missing),
            _ => None,
        }
    });
    // A Cloudflare address a visitor's header names — a Worker's fetch — is
    // Cloudflare's, shared by every one of its customers: never banned.
    let bannable = client.is_some_and(|c| !is_cloudflare(c));
    if let (Some(offense), Some(client), false, false, true) =
        (earned, client, own, unnamed_edge, bannable)
    {
        let banned = guard
            .offenses
            .add((Key::of(client), side), offense, started)
            .then(|| guard.bans.ban(client, side, offense.name(), now))
            .flatten();
        if let Some(secs) = banned {
            tracing::warn!(
                target: "web::guard",
                client = %client,
                offense = offense.name(),
                cross_site = side == Side::CrossSite,
                secs,
                country = %dash(&country),
                asn = origin.as_ref().map_or(0, |o| o.asn),
                as_name = origin.as_ref().map_or("-", |o| o.name.as_str()),
                network = origin.as_ref().map_or("-", |o| o.network.name()),
                ja4 = ja4.as_deref().unwrap_or("-"),
                ja4h = %ja4h,
                agent = %agent,
                "banned"
            );
        }
    }

    tracing::info!(
        target: "web::access",
        client = %client.map_or_else(|| "-".to_string(), |c: IpAddr| c.to_string()),
        via,
        method = %method,
        host = %host,
        path = %kept(&path, PATH_KEPT),
        status = status.as_u16(),
        ms = started.elapsed().as_millis() as u64,
        class = class.name(),
        refused = %refusal.as_ref().map_or_else(
            || "-".to_string(),
            |r| if deceived { format!("{}; deceived", r.reason) } else { r.reason.clone() }
        ),
        country = %dash(&country),
        asn = origin.as_ref().map_or(0, |o| o.asn),
        as_name = origin.as_ref().map_or("-", |o| o.name.as_str()),
        network = origin.as_ref().map_or("-", |o| o.network.name()),
        ja4 = ja4.as_deref().unwrap_or("-"),
        ja4h = %ja4h,
        agent = %agent,
        "request"
    );
    res
}

/// The door's checks, in order, for a request from outside the estate.
#[allow(clippy::too_many_arguments)]
fn check(
    guard: &Guard,
    req: &Request,
    client: IpAddr,
    peer: IpAddr,
    path: &str,
    class: Class,
    side: Side,
    signed_in: bool,
    exempt: bool,
    unnamed_edge: bool,
    now: u64,
    started: Instant,
    ja4: Option<&str>,
    ja4h: &str,
    watched: &Watched,
) -> Option<Refusal> {
    let mut prints: Vec<&str> = vec![ja4h];
    prints.extend(ja4);
    if !exempt {
        if let Some(barred) = guard.bans.refused(client, side, &prints, now) {
            let mut r = refusal(StatusCode::FORBIDDEN, "forbidden\n", None, barred.why);
            r.deceive = barred.deceive;
            return Some(r);
        }
    }
    let came = if req.extensions().get::<OriginPull>().is_some() {
        Came::Pulled
    } else {
        Came::Plain
    };
    if !origin::admits(peer, path, came, guard.origin_pull) {
        // An edge pulling for someone else's zone names whoever it likes, so
        // the visitor it names is not banned for it.
        return Some(if is_cloudflare(peer) {
            refusal(
                StatusCode::FORBIDDEN,
                "forbidden\n",
                None,
                "origin: a cloudflare edge without the estate's origin-pull certificate"
                    .to_string(),
            )
        } else {
            refusal(
                StatusCode::FORBIDDEN,
                "forbidden\n",
                Some(Offense::AroundCloudflare),
                "origin: not through cloudflare".to_string(),
            )
        });
    }
    if let Err(unfit) = hygiene::check(req.method(), req.uri(), req.headers()) {
        let status = match unfit {
            Unfit::Method => StatusCode::METHOD_NOT_ALLOWED,
            Unfit::TargetTooLong => StatusCode::URI_TOO_LONG,
            Unfit::HeadersTooLarge | Unfit::TooManyHeaders => {
                StatusCode::REQUEST_HEADER_FIELDS_TOO_LARGE
            }
            _ => StatusCode::BAD_REQUEST,
        };
        return Some(refusal(
            status,
            "bad request\n",
            Some(Offense::Unfit),
            format!("hygiene: {}", unfit.says()),
        ));
    }
    // A clue given in a fake is a honeypot too: only a reader of one can ask.
    // So is a minted token brought back, from any address: only the operator
    // it was minted for has one, so a new address carrying it is theirs, and
    // is banned and deceived on that request. Presented as a credential to a
    // route the gateway would forward, it is a decoy tried on the real thing.
    let trap = honeypot::is_honeypot(path) || guard.deception.names_clue(path);
    if !trap && !exempt && watched.credential.is_some() {
        return Some(decoy());
    }
    if trap || watched.token_used {
        // The scan's first ask already looks like a find.
        let mut r = refusal(
            StatusCode::NOT_FOUND,
            "not found\n",
            Some(Offense::Honeypot),
            if trap { "honeypot" } else { "honeytoken" }.to_string(),
        );
        r.deceive = true;
        return Some(r);
    }
    let agent = req
        .headers()
        .get(header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let inspected = Inspected {
        path,
        query: req.uri().query(),
        agent,
        signed_in,
    };
    if let Some(hit) = crs::inspect(&inspected) {
        return Some(refusal(
            StatusCode::FORBIDDEN,
            "forbidden\n",
            Some(Offense::Rule),
            format!("rule {} {}", hit.id, hit.family),
        ));
    }
    if !unnamed_edge {
        if let Err(wait) = guard.limits.take(client, class, started) {
            let mut r = refusal(
                StatusCode::TOO_MANY_REQUESTS,
                "too many requests — slow down\n",
                Some(Offense::TooMany),
                format!("rate: {}", class.name()),
            );
            r.retry_after = Some(wait.ceil().max(1.0) as u64);
            return Some(r);
        }
    }
    None
}

fn refusal(
    status: StatusCode,
    body: &'static str,
    offense: Option<Offense>,
    reason: String,
) -> Refusal {
    Refusal {
        status,
        body,
        offense,
        reason,
        retry_after: None,
        deceive: false,
    }
}

/// The refusal of a decoy credential presented to a real endpoint: banned at
/// once, and deceived.
fn decoy() -> Refusal {
    let mut r = refusal(
        StatusCode::NOT_FOUND,
        "not found\n",
        Some(Offense::DecoyCredential),
        "decoy credential".to_string(),
    );
    r.deceive = true;
    r
}

impl Refusal {
    /// The refusal for a client the door spares: the same answer, but no
    /// points toward a ban and no fake.
    fn spared(self) -> Refusal {
        Refusal {
            offense: None,
            deceive: false,
            ..self
        }
    }

    /// The refusal for a client carrying a campaign's fingerprint (§8b): an
    /// offense only a scanner commits is deceived at once, not once its points
    /// reach a ban; its points are what they would be.
    fn met(self) -> Refusal {
        let deceive = self.deceive || self.offense.is_some_and(Offense::is_scanners);
        Refusal { deceive, ..self }
    }
}

/// The key `req` presents: its `X-Api-Key`, or its `Authorization` bearer.
fn api_key_of(req: &Request) -> Option<String> {
    let x_api_key = header_text(req, header::HeaderName::from_static("x-api-key"), 512);
    if !x_api_key.is_empty() {
        return Some(x_api_key);
    }
    header_text(req, header::AUTHORIZATION, 512)
        .strip_prefix("Bearer ")
        .map(str::to_owned)
}

/// Which side of its client `req` is: cross-site when a browser says it sent it
/// for another site's page (`Sec-Fetch-Site: cross-site`), an embedded image or a
/// followed link the visitor did not write.
fn side_of(req: &Request) -> Side {
    let cross = req
        .headers()
        .get(header::HeaderName::from_static("sec-fetch-site"))
        .is_some_and(|v| v.as_bytes().eq_ignore_ascii_case(b"cross-site"));
    if cross {
        Side::CrossSite
    } else {
        Side::Direct
    }
}

/// The answer a refusal gives.
fn refused(r: &Refusal) -> Response {
    let mut res = (r.status, r.body).into_response();
    if let Some(secs) = r.retry_after {
        if let Ok(v) = HeaderValue::from_str(&secs.to_string()) {
            res.headers_mut().insert(header::RETRY_AFTER, v);
        }
    }
    res
}

/// A header's text, cut to `max` characters; empty when absent or not text.
fn header_text(req: &Request, name: header::HeaderName, max: usize) -> String {
    req.headers()
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|v| kept(v, max))
        .unwrap_or_default()
}

/// The most of a deceived request's body read.
const BODY_READ: usize = 16 * 1024;
/// How long a deceived request's body is waited for.
const BODY_WAIT: Duration = Duration::from_secs(10);

/// `req`'s body as text, at most [`BODY_READ`] within [`BODY_WAIT`]: empty
/// when it is longer, slower or not there.
async fn read_body(req: Request) -> String {
    let body = req.into_body();
    match tokio::time::timeout(BODY_WAIT, axum::body::to_bytes(body, BODY_READ)).await {
        Ok(Ok(bytes)) => String::from_utf8_lossy(&bytes).into_owned(),
        _ => String::new(),
    }
}

/// `s`, or `-` when it is empty.
fn dash(s: &str) -> &str {
    if s.is_empty() {
        "-"
    } else {
        s
    }
}

/// The first `max` characters of `s`.
fn kept(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_tripwire;
