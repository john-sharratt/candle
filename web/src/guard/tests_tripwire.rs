//! The door's tripwire and campaigns end to end (`docs/gateway_deception.md`
//! §6a, §8b): a decoy credential on a real route is never forwarded, a real
//! body reaches its backend whole, a harvest's fingerprint meets a newcomer —
//! and nobody the door must never ban is banned for any of it.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Method, Request as HttpRequest, StatusCode};
use axum::middleware;
use axum::routing::{get, post};
use axum::Router;

use super::deception::campaigns::LEARNED_AT;
use super::deception::honeytoken::found_in;
use super::tests::{body_of, deceived, from, status, EDGE};
use super::*;
use crate::auth::session::{self, Identity};
use crate::auth::{cookie, Roles};
use crate::config::Auth as AuthConfig;

/// A door before a backend that counts what reaches it and echoes a posted
/// body.
fn backend(guard: Arc<Guard>) -> (Router, Arc<AtomicUsize>) {
    let reached = Arc::new(AtomicUsize::new(0));
    let (a, b) = (reached.clone(), reached.clone());
    let app = Router::new()
        .route(
            "/",
            get(move || async move {
                a.fetch_add(1, Ordering::SeqCst);
                "home"
            }),
        )
        .route(
            "/submit",
            post(move |body: String| async move {
                b.fetch_add(1, Ordering::SeqCst);
                body
            }),
        )
        .fallback(|| async { (StatusCode::NOT_FOUND, "missing") })
        .layer(middleware::from_fn_with_state(guard, layer));
    (app, reached)
}

fn plain_guard() -> Arc<Guard> {
    Arc::new(Guard::new(None, Bans::in_memory(), Arc::default()))
}

/// A token the gateway minted into a fake for `harvester`.
async fn harvested(app: &Router, harvester: &str) -> String {
    let env = body_of(app, from(EDGE, Some(harvester), "/.env")).await;
    found_in(&env)[0].to_string()
}

/// A post of `body` to `/submit` from `visitor`.
fn posting(visitor: &str, body: &str) -> HttpRequest<Body> {
    let mut req = from(EDGE, Some(visitor), "/submit");
    *req.method_mut() = Method::POST;
    *req.body_mut() = Body::from(body.to_string());
    req
}

/// **A decoy credential on a real route is never forwarded**: in the
/// `Authorization` header, a cookie or the query, the client is deceived and
/// banned, and the backend never sees the request.
#[tokio::test(start_paused = true)]
async fn a_decoy_credential_on_a_real_route_is_never_forwarded() {
    let (app, reached) = backend(plain_guard());
    let token = harvested(&app, "198.51.100.20").await;
    let mut bearer = from(EDGE, Some("203.0.113.120"), "/");
    bearer.headers_mut().insert(
        header::AUTHORIZATION,
        format!("Bearer {token}").parse().unwrap(),
    );
    assert!(deceived(&app, bearer).await);
    assert!(
        deceived(&app, from(EDGE, Some("203.0.113.120"), "/")).await,
        "banned"
    );
    let mut cookie = from(EDGE, Some("203.0.113.121"), "/");
    cookie
        .headers_mut()
        .insert(header::COOKIE, format!("sid={token}").parse().unwrap());
    assert!(deceived(&app, cookie).await);
    let query = format!("/?api_key={token}");
    assert!(deceived(&app, from(EDGE, Some("203.0.113.122"), &query)).await);
    assert_eq!(
        reached.load(Ordering::SeqCst),
        0,
        "nothing reached the backend"
    );
    assert_eq!(
        status(&app, from(EDGE, Some("203.0.113.123"), "/")).await,
        StatusCode::OK
    );
    assert_eq!(reached.load(Ordering::SeqCst), 1);
}

/// **A decoy credential in a body's start is caught before the backend**,
/// and an ordinary body reaches it whole, byte for byte.
#[tokio::test(start_paused = true)]
async fn a_decoy_in_a_body_is_caught_and_a_real_body_is_forwarded_whole() {
    let (app, reached) = backend(plain_guard());
    let token = harvested(&app, "198.51.100.21").await;
    let stolen = format!("user=deploy&password={token}");
    assert!(deceived(&app, posting("203.0.113.124", &stolen)).await);
    assert_eq!(reached.load(Ordering::SeqCst), 0);
    let real = "title=hello&text=".to_string() + &"x".repeat(20_000);
    assert_eq!(body_of(&app, posting("203.0.113.125", &real)).await, real);
    assert_eq!(reached.load(Ordering::SeqCst), 1);
    let made_up = "key=tkr_0123456789abcdef0123456789abcdef0123456789abcdef";
    assert_eq!(
        body_of(&app, posting("203.0.113.126", made_up)).await,
        made_up,
        "a token never issued is no credential"
    );
}

/// An `Auth` over a session key in `dir`.
fn auth(dir: &Path) -> Arc<Auth> {
    fs::write(dir.join("session.key"), [7u8; 48]).unwrap();
    fs::write(dir.join("client.secret"), "s3cret\n").unwrap();
    let cfg: AuthConfig = serde_yaml::from_str(&format!(
        "cookie_domain: .example.test\n\
         session_secret_file: '{}'\n\
         google:\n  client_id: c\n  client_secret_file: '{}'\n  \
         redirect_uri: https://example.test/auth/callback\n",
        dir.join("session.key").display(),
        dir.join("client.secret").display()
    ))
    .unwrap();
    let roles: Roles = serde_yaml::from_str("people: []\n").unwrap();
    Arc::new(Auth::new(cfg, roles).unwrap())
}

/// A session cookie signed under the key `auth` was made with.
fn signed_in(mut req: HttpRequest<Body>) -> HttpRequest<Body> {
    let key = session::Key::new(vec![7u8; 48]).unwrap();
    let id = Identity {
        provider: "google".into(),
        sub: "sub-1".into(),
        email: "someone@example.test".into(),
        name: "N".into(),
        picture: String::new(),
        exp: session::now_secs() + 600,
    };
    let token = session::sign(&key, &id);
    req.headers_mut().insert(
        header::COOKIE,
        format!("{}={token}", cookie::SESSION).parse().unwrap(),
    );
    req
}

/// **A signed-in user and the household are never banned for a decoy**: a
/// log they paste with a token in it reaches the backend, and their next
/// visit is served. A token in their header is refused plainly, never
/// deceived.
#[tokio::test(start_paused = true)]
async fn the_signed_in_and_the_household_are_never_banned_for_a_decoy() {
    let dir = tempfile::tempdir().unwrap();
    let guard = Arc::new(Guard::new(
        Some(auth(dir.path())),
        Bans::in_memory(),
        Arc::default(),
    ));
    let (app, reached) = backend(guard.clone());
    let token = harvested(&app, "198.51.100.22").await;
    let pasted = format!("log=honeytoken used token={token}");
    let user = "203.0.113.130";
    assert_eq!(
        body_of(&app, signed_in(posting(user, &pasted))).await,
        pasted
    );
    let mut bearer = signed_in(from(EDGE, Some(user), "/"));
    bearer.headers_mut().insert(
        header::AUTHORIZATION,
        format!("Bearer {token}").parse().unwrap(),
    );
    assert!(!deceived(&app, bearer).await);
    assert_eq!(
        status(&app, signed_in(from(EDGE, Some(user), "/"))).await,
        StatusCode::OK
    );
    let house = "203.0.113.131";
    guard.home().learn(&[house.parse().unwrap()]);
    assert_eq!(body_of(&app, posting(house, &pasted)).await, pasted);
    let query = format!("/?key={token}");
    assert!(!deceived(&app, from(EDGE, Some(house), &query)).await);
    assert_eq!(
        status(&app, from(EDGE, Some(house), "/")).await,
        StatusCode::OK
    );
    assert_eq!(reached.load(Ordering::SeqCst), 4);
}

/// **A token minted on one gateway is recognised on another holding the
/// same session key** — as after a restart.
#[tokio::test(start_paused = true)]
async fn a_token_is_recognised_across_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let make = || {
        Arc::new(Guard::new(
            Some(auth(dir.path())),
            Bans::in_memory(),
            Arc::default(),
        ))
    };
    let (before, _) = backend(make());
    let token = harvested(&before, "198.51.100.23").await;
    let (after, reached) = backend(make());
    let mut bearer = from(EDGE, Some("203.0.113.132"), "/");
    bearer.headers_mut().insert(
        header::AUTHORIZATION,
        format!("Bearer {token}").parse().unwrap(),
    );
    assert!(deceived(&after, bearer).await);
    assert_eq!(reached.load(Ordering::SeqCst), 0);
}

/// **A Cloudflare address a visitor's header names is never banned**: a
/// Worker's fetch for a honeypot is answered, and its next ask served.
#[tokio::test(start_paused = true)]
async fn a_cloudflare_address_is_never_banned() {
    let (app, _) = backend(plain_guard());
    let worker = "104.16.0.9";
    for _ in 0..3 {
        status(&app, from(EDGE, Some(worker), "/.env")).await;
    }
    assert_eq!(
        status(&app, from(EDGE, Some(worker), "/")).await,
        StatusCode::OK
    );
}

/// **A fingerprint five replaying exits shared meets a newcomer at its first
/// scanner's act** — a rule match deceived at once — but never bans it alone:
/// its plain request is served. Another fingerprint's rule match is refused
/// as ever, and the household's is never deceived.
#[tokio::test(start_paused = true)]
async fn a_campaigns_fingerprint_meets_a_newcomer() {
    let guard = plain_guard();
    let (app, _) = backend(guard.clone());
    let token = harvested(&app, "198.51.100.24").await;
    let keyed = |visitor: &str, uri: &str, key: &str| {
        let mut req = from(EDGE, Some(visitor), uri);
        req.headers_mut().insert("x-api-key", key.parse().unwrap());
        req
    };
    for n in 1..=LEARNED_AT {
        let exit = format!("203.0.113.{}", 140 + n);
        assert!(deceived(&app, keyed(&exit, "/", &token)).await);
    }
    let newcomer = "203.0.113.150";
    assert_eq!(
        status(&app, keyed(newcomer, "/", "none")).await,
        StatusCode::OK,
        "a fingerprint alone bans nothing"
    );
    let rule = "/?id=1+UNION+SELECT+password";
    assert!(deceived(&app, keyed(newcomer, rule, "none")).await);
    assert_eq!(
        status(&app, from(EDGE, Some("203.0.113.151"), rule)).await,
        StatusCode::FORBIDDEN,
        "another fingerprint waits for the ladder"
    );
    let house = "203.0.113.152";
    guard.home().learn(&[house.parse().unwrap()]);
    assert!(!deceived(&app, keyed(house, rule, "none")).await);
}
