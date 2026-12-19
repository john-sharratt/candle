//! The door end to end: a router behind [`layer`], called as a request would
//! arrive — from a Cloudflare edge naming its visitor, straight from the
//! internet, or from the LAN.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Request as HttpRequest, StatusCode};
use axum::middleware;
use axum::routing::get;
use axum::Router;
use tower::ServiceExt;

use super::deception::honeytoken::found_in;
use super::*;

fn door() -> Router {
    Router::new()
        .route("/", get(|| async { "home" }))
        .route("/auth/login", get(|| async { "sign in" }))
        .route("/v1/cluster/:app", get(|| async { "dial" }))
        .fallback(|| async { (StatusCode::NOT_FOUND, "missing") })
        .layer(middleware::from_fn_with_state(
            Arc::new(Guard::new(None, Bans::in_memory(), Arc::default())),
            layer,
        ))
}

/// A request from `peer`, through Cloudflare naming `visitor` when given.
pub(super) fn from(peer: &str, visitor: Option<&str>, uri: &str) -> HttpRequest<Body> {
    let mut b = HttpRequest::get(uri).header("host", "tokera.com");
    if let Some(v) = visitor {
        b = b.header("cf-connecting-ip", v);
    }
    let mut req = b.body(Body::empty()).unwrap();
    let addr: SocketAddr = format!("{peer}:443").parse().unwrap();
    req.extensions_mut().insert(ConnectInfo(addr));
    req
}

pub(super) const EDGE: &str = "172.68.10.4";

pub(super) async fn status(app: &Router, req: HttpRequest<Body>) -> StatusCode {
    app.clone().oneshot(req).await.unwrap().status()
}

/// Whether `req` is answered by the deception: a fake, which says a server
/// that is not the gateway served it.
pub(super) async fn deceived(app: &Router, req: HttpRequest<Body>) -> bool {
    let res = app.clone().oneshot(req).await.unwrap();
    res.headers()
        .get(header::SERVER)
        .is_some_and(|s| s == "Apache/2.4.58 (Ubuntu)")
}

#[tokio::test]
async fn a_visitor_through_cloudflare_is_served() {
    let app = door();
    assert_eq!(
        status(&app, from(EDGE, Some("203.0.113.9"), "/")).await,
        StatusCode::OK
    );
}

/// The LAN reaches anything, a scanner's path included, and is never banned.
#[tokio::test]
async fn the_estates_own_traffic_passes_straight_through() {
    let app = door();
    for _ in 0..3 {
        assert_eq!(
            status(&app, from("192.168.1.3", None, "/wp-login.php")).await,
            StatusCode::NOT_FOUND
        );
    }
    assert_eq!(
        status(&app, from("192.168.1.3", None, "/")).await,
        StatusCode::OK
    );
    assert_eq!(
        status(&app, from("127.0.0.1", None, "/")).await,
        StatusCode::OK
    );
}

/// Straight from the internet only the self-authenticating routes answer.
#[tokio::test]
async fn going_around_cloudflare_is_refused() {
    let app = door();
    assert_eq!(
        status(&app, from("198.51.100.7", None, "/")).await,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        status(&app, from("198.51.100.8", None, "/v1/cluster/zend")).await,
        StatusCode::OK
    );
    // A direct caller naming someone in the header is still itself.
    assert_eq!(
        status(&app, from("198.51.100.9", Some("203.0.113.9"), "/")).await,
        StatusCode::FORBIDDEN
    );
}

/// **One honeypot bans its visitor's /64, deceived from its first ask**:
/// another address in it is deceived too, another /64 is served.
#[tokio::test(start_paused = true)]
async fn a_honeypot_bans_the_whole_64() {
    let app = door();
    let edge6 = "2a06:98c1::5";
    let req = |v: &str, uri: &str| {
        let mut r = from(EDGE, Some(v), uri);
        r.extensions_mut()
            .insert(ConnectInfo(SocketAddr::new(edge6.parse().unwrap(), 443)));
        r
    };
    assert!(deceived(&app, req("2001:db8:1:2::5", "/.env")).await);
    assert!(deceived(&app, req("2001:db8:1:2::77", "/")).await);
    assert_eq!(
        status(&app, req("2001:db8:1:3::5", "/")).await,
        StatusCode::OK
    );
}

/// **A honeypot's fake is the thing asked for**, its secrets tokens: a
/// `.env`, however the path was spelled.
#[tokio::test(start_paused = true)]
async fn a_honeypots_fake_is_a_env_of_minted_tokens() {
    let app = door();
    let res = app
        .clone()
        .oneshot(from(EDGE, Some("203.0.113.70"), "/%2eenv"))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = http_body_util::BodyExt::collect(res.into_body())
        .await
        .unwrap()
        .to_bytes();
    let body = String::from_utf8(body.to_vec()).unwrap();
    assert!(body.contains("DB_PASSWORD=tkr_"), "{body}");
    assert!(body.contains("INTERNAL_API_URL=https://tokera.com/api/internal/v2"));
}

/// The body of `req`'s answer, as text.
pub(super) async fn body_of(app: &Router, req: HttpRequest<Body>) -> String {
    let res = app.clone().oneshot(req).await.unwrap();
    let body = http_body_util::BodyExt::collect(res.into_body())
        .await
        .unwrap()
        .to_bytes();
    String::from_utf8(body.to_vec()).unwrap()
}

/// **A minted token brought back from a new address bans it, deceived from
/// that request** — in a header or in the query — and its next ask is
/// deceived too.
#[tokio::test(start_paused = true)]
async fn a_token_brought_back_from_a_new_address_is_deceived() {
    let app = door();
    let env = body_of(&app, from(EDGE, Some("203.0.113.79"), "/.env")).await;
    let token = found_in(&env)[0].to_string();
    let mut req = from(EDGE, Some("203.0.113.80"), "/");
    req.headers_mut()
        .insert("x-api-key", token.parse().unwrap());
    assert!(deceived(&app, req).await);
    assert!(deceived(&app, from(EDGE, Some("203.0.113.80"), "/")).await);
    let q = format!("/?key={token}");
    assert!(deceived(&app, from(EDGE, Some("203.0.113.81"), &q)).await);
    assert_eq!(
        status(&app, from(EDGE, Some("203.0.113.82"), "/")).await,
        StatusCode::OK
    );
}

/// **A token-shaped string the gateway never issued is no token**: anyone can
/// write one into a page or a link, so it bans nobody and the page is served.
#[tokio::test(start_paused = true)]
async fn a_token_never_issued_is_served_as_usual() {
    let app = door();
    let made_up = "/?key=tkr_0123456789abcdef0123456789abcdef0123456789abcdef";
    for _ in 0..3 {
        assert_eq!(
            status(&app, from(EDGE, Some("203.0.113.83"), made_up)).await,
            StatusCode::OK
        );
    }
    assert_eq!(
        status(&app, from(EDGE, Some("203.0.113.83"), "/")).await,
        StatusCode::OK
    );
}

/// A request from `visitor` through Cloudflare that a browser made for
/// another site's page.
fn cross_site_from(visitor: &str, uri: &str) -> HttpRequest<Body> {
    let mut req = from(EDGE, Some(visitor), uri);
    req.headers_mut()
        .insert("sec-fetch-site", "cross-site".parse().unwrap());
    req.headers_mut()
        .insert("sec-fetch-dest", "image".parse().unwrap());
    req
}

/// **A page elsewhere cannot get its readers banned**: an image it embeds
/// that points at a honeypot, or at a rule's pattern, is refused plainly —
/// never deceived — and the reader's next visit is served.
#[tokio::test(start_paused = true)]
async fn a_cross_site_request_is_refused_but_never_banned() {
    let app = door();
    let reader = "203.0.113.90";
    for _ in 0..5 {
        assert_eq!(
            status(&app, cross_site_from(reader, "/.env")).await,
            StatusCode::NOT_FOUND
        );
        assert!(!deceived(&app, cross_site_from(reader, "/.git/config")).await);
        assert_eq!(
            status(
                &app,
                cross_site_from(reader, "/?id=1+UNION+SELECT+password")
            )
            .await,
            StatusCode::FORBIDDEN
        );
    }
    assert_eq!(
        status(&app, from(EDGE, Some(reader), "/")).await,
        StatusCode::OK
    );
    // Without the header the same ask is a scanner's, and bans.
    assert!(deceived(&app, from(EDGE, Some("203.0.113.91"), "/.env")).await);
    assert!(deceived(&app, from(EDGE, Some("203.0.113.91"), "/")).await);
}

/// **The household is never banned**, whatever it is tricked into asking for,
/// and a ban it already holds does not keep it out; its neighbour is not
/// spared.
#[tokio::test(start_paused = true)]
async fn the_household_is_never_banned() {
    let guard = Arc::new(Guard::new(None, Bans::in_memory(), Arc::default()));
    let app = Router::new()
        .route("/", get(|| async { "home" }))
        .fallback(|| async { (StatusCode::NOT_FOUND, "missing") })
        .layer(middleware::from_fn_with_state(guard.clone(), layer));
    let house = "203.0.113.100";
    // Banned before the address was learned.
    assert!(deceived(&app, from(EDGE, Some(house), "/.env")).await);
    guard.home().learn(&[house.parse().unwrap()]);
    assert_eq!(
        status(&app, from(EDGE, Some(house), "/")).await,
        StatusCode::OK
    );
    for _ in 0..3 {
        assert_eq!(
            status(&app, from(EDGE, Some(house), "/wp-login.php")).await,
            StatusCode::NOT_FOUND
        );
    }
    assert_eq!(
        status(&app, from(EDGE, Some(house), "/")).await,
        StatusCode::OK
    );
    assert!(deceived(&app, from(EDGE, Some("203.0.113.101"), "/wp-login.php")).await);
}

/// Rule matches are refused as they come; the ban three earn is deceived.
#[tokio::test(start_paused = true)]
async fn a_rule_match_is_refused_and_three_ban() {
    let app = door();
    let v = Some("203.0.113.20");
    for _ in 0..3 {
        assert_eq!(
            status(&app, from(EDGE, v, "/?id=1+UNION+SELECT+password")).await,
            StatusCode::FORBIDDEN
        );
    }
    assert!(deceived(&app, from(EDGE, v, "/")).await);
}

#[tokio::test]
async fn an_unfit_path_is_refused() {
    let app = door();
    assert_eq!(
        status(&app, from(EDGE, Some("203.0.113.30"), "/a/%2e%2e/b")).await,
        StatusCode::BAD_REQUEST
    );
}

/// Past twenty sign-ins at once a client is told to wait; the page still loads.
#[tokio::test]
async fn sign_in_is_rate_limited_with_retry_after() {
    let app = door();
    let v = Some("203.0.113.40");
    for _ in 0..20 {
        assert_eq!(
            status(&app, from(EDGE, v, "/auth/login")).await,
            StatusCode::OK
        );
    }
    let res = app
        .clone()
        .oneshot(from(EDGE, v, "/auth/login"))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(res.headers()[header::RETRY_AFTER], "6");
    assert_eq!(status(&app, from(EDGE, v, "/")).await, StatusCode::OK);
}

/// A visitor's ordinary misses are not a ban: a dozen 404s pass.
#[tokio::test]
async fn a_few_misses_do_not_ban() {
    let app = door();
    let v = Some("203.0.113.50");
    for _ in 0..12 {
        assert_eq!(
            status(&app, from(EDGE, v, "/no-such-page")).await,
            StatusCode::NOT_FOUND
        );
    }
    assert_eq!(status(&app, from(EDGE, v, "/")).await, StatusCode::OK);
}

/// A fingerprint banned by hand is deceived whatever its address.
#[tokio::test(start_paused = true)]
async fn a_banned_fingerprint_is_deceived() {
    let dir = std::env::temp_dir().join(format!("guard-fp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("bans.json");
    let mut probe = from(EDGE, Some("203.0.113.60"), "/");
    probe.headers_mut().remove("host");
    let print = ja4h::ja4h(probe.method(), probe.version(), probe.headers());
    std::fs::write(
        &file,
        format!(r#"{{"fingerprints":[{{"value":"{print}","reason":"bot"}}]}}"#),
    )
    .unwrap();
    let app =
        Router::new()
            .route("/", get(|| async { "home" }))
            .layer(middleware::from_fn_with_state(
                Arc::new(Guard::new(None, Bans::kept_in(file), Arc::default())),
                layer,
            ));
    let mut req = from(EDGE, Some("203.0.113.61"), "/");
    req.headers_mut().remove("host");
    assert!(deceived(&app, req).await);
    let _ = std::fs::remove_dir_all(&dir);
}

/// **With an origin-pull CA, a Cloudflare edge is served only over a
/// connection that presented the estate's certificate**: another account's
/// zone pulls from the same edges without it and is refused — its named
/// visitor never banned, since that edge names whoever it likes.
#[tokio::test(start_paused = true)]
async fn an_edge_without_the_estates_certificate_is_refused() {
    let app =
        Router::new()
            .route("/", get(|| async { "home" }))
            .layer(middleware::from_fn_with_state(
                Arc::new(
                    Guard::new(None, Bans::in_memory(), Arc::default()).requiring_origin_pull(),
                ),
                layer,
            ));
    let pulled = |mut req: HttpRequest<Body>| {
        req.extensions_mut().insert(OriginPull);
        req
    };
    let named = "203.0.113.110";
    for _ in 0..5 {
        assert_eq!(
            status(&app, from(EDGE, Some(named), "/")).await,
            StatusCode::FORBIDDEN
        );
    }
    assert_eq!(
        status(&app, pulled(from(EDGE, Some(named), "/"))).await,
        StatusCode::OK,
        "never banned by the foreign edge's refusals"
    );
}

/// **A JA4 banned by hand bans a direct client's handshake, never a Cloudflare
/// edge's**: through the edge the handshake is the edge's own, shared by every
/// visitor, so a request carrying it is served.
#[tokio::test(start_paused = true)]
async fn a_banned_ja4_counts_only_off_cloudflare() {
    let dir = std::env::temp_dir().join(format!("guard-ja4-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("bans.json");
    let print = "t13d1516h2_8daaf6152771_e5627efa2ab1";
    std::fs::write(
        &file,
        format!(r#"{{"fingerprints":[{{"value":"{print}","reason":"bot"}}]}}"#),
    )
    .unwrap();
    let app = Router::new()
        .route("/", get(|| async { "home" }))
        .route("/v1/cluster/:app", get(|| async { "dial" }))
        .layer(middleware::from_fn_with_state(
            Arc::new(Guard::new(None, Bans::kept_in(file), Arc::default())),
            layer,
        ));
    let carrying = |mut req: HttpRequest<Body>| {
        req.extensions_mut().insert(Ja4(print.to_string()));
        req
    };
    assert_eq!(
        status(&app, carrying(from(EDGE, Some("203.0.113.62"), "/"))).await,
        StatusCode::OK
    );
    assert!(
        deceived(
            &app,
            carrying(from("198.51.100.40", None, "/v1/cluster/zend"))
        )
        .await
    );
    let _ = std::fs::remove_dir_all(&dir);
}
