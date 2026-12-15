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

use super::*;

fn door() -> Router {
    Router::new()
        .route("/", get(|| async { "home" }))
        .route("/auth/login", get(|| async { "sign in" }))
        .route("/v1/cluster/:app", get(|| async { "dial" }))
        .fallback(|| async { (StatusCode::NOT_FOUND, "missing") })
        .layer(middleware::from_fn_with_state(
            Arc::new(Guard::new(None, Bans::in_memory())),
            layer,
        ))
}

/// A request from `peer`, through Cloudflare naming `visitor` when given.
fn from(peer: &str, visitor: Option<&str>, uri: &str) -> HttpRequest<Body> {
    let mut b = HttpRequest::get(uri).header("host", "tokera.com");
    if let Some(v) = visitor {
        b = b.header("cf-connecting-ip", v);
    }
    let mut req = b.body(Body::empty()).unwrap();
    let addr: SocketAddr = format!("{peer}:443").parse().unwrap();
    req.extensions_mut().insert(ConnectInfo(addr));
    req
}

const EDGE: &str = "172.68.10.4";

async fn status(app: &Router, req: HttpRequest<Body>) -> StatusCode {
    app.clone().oneshot(req).await.unwrap().status()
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

/// One honeypot bans its visitor's /64; another address in it is refused,
/// another /64 is not.
#[tokio::test]
async fn a_honeypot_bans_the_whole_64() {
    let app = door();
    let edge6 = "2a06:98c1::5";
    let req = |v: &str, uri: &str| {
        let mut r = from(EDGE, Some(v), uri);
        r.extensions_mut()
            .insert(ConnectInfo(SocketAddr::new(edge6.parse().unwrap(), 443)));
        r
    };
    assert_eq!(
        status(&app, req("2001:db8:1:2::5", "/.env")).await,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        status(&app, req("2001:db8:1:2::77", "/")).await,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        status(&app, req("2001:db8:1:3::5", "/")).await,
        StatusCode::OK
    );
}

#[tokio::test]
async fn a_rule_match_is_refused_and_three_ban() {
    let app = door();
    let v = Some("203.0.113.20");
    for _ in 0..3 {
        assert_eq!(
            status(&app, from(EDGE, v, "/?id=1+UNION+SELECT+password")).await,
            StatusCode::FORBIDDEN
        );
    }
    assert_eq!(
        status(&app, from(EDGE, v, "/")).await,
        StatusCode::FORBIDDEN
    );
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

/// A banned fingerprint is refused whatever its address.
#[tokio::test]
async fn a_banned_fingerprint_is_refused() {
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
                Arc::new(Guard::new(None, Bans::kept_in(file))),
                layer,
            ));
    let mut req = from(EDGE, Some("203.0.113.61"), "/");
    req.headers_mut().remove("host");
    assert_eq!(status(&app, req).await, StatusCode::FORBIDDEN);
    let _ = std::fs::remove_dir_all(&dir);
}
