//! `POST /v1/agent/hold` (`docs/build_agent.md` §5): keep asks it before it
//! stops this process, so the build agent in it holds its builds — the deploy
//! build running waited for, any other run set aside, the queue parked on keep
//! — and answers once it has. Only a program on this machine is answered
//! ([`asked_on_this_machine`]): keep, from loopback or this machine's own
//! address. A request over a cluster socket carries no peer address, and is
//! refused like any other.
//!
//! A hold keep asked for lifts by itself if the process is still running
//! [`LIFT_AFTER`] after it answered: the stop it was for did not happen.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use agent::jobs::Jobs;
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::routing::post;
use axum::Router;
use web::auth::gateways::{browser_sent, from_gateway, names_server};

/// The route keep asks.
pub const HOLD_PATH: &str = "/v1/agent/hold";

/// How long a hold keep asked for stands once it has answered.
pub const LIFT_AFTER: Duration = Duration::from_secs(5 * 60);

#[derive(Clone)]
struct Hold {
    jobs: Arc<Jobs>,
    /// The address this process listens on: a caller there is on this machine.
    own: IpAddr,
}

/// `router` with the hold route, holding `jobs`, for callers on this machine,
/// which listens on `own`.
pub fn with_hold(router: Router, jobs: Arc<Jobs>, own: IpAddr) -> Router {
    router.merge(
        Router::new()
            .route(HOLD_PATH, post(hold))
            .with_state(Hold { jobs, own }),
    )
}

/// Whether a program on this machine, which listens on `own`, asked for itself:
/// the peer is here, and the request is neither one the gateway beside this
/// process relays for somebody else nor one a browser sends for a page, and is
/// addressed to this process by its own address.
pub(crate) fn asked_on_this_machine(
    peer: Option<SocketAddr>,
    own: IpAddr,
    headers: &HeaderMap,
) -> bool {
    peer.is_some_and(|p| p.ip().is_loopback() || p.ip() == own)
        && !from_gateway(headers)
        && !browser_sent(headers)
        && names_server(headers, |_| false)
}

async fn hold(State(h): State<Hold>, req: Request) -> StatusCode {
    let peer = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ConnectInfo(a)| *a);
    if !asked_on_this_machine(peer, h.own, req.headers()) {
        return StatusCode::FORBIDDEN;
    }
    let held = h.jobs.hold();
    tracing::warn!("keep asked to hold this process's builds before it stops it");
    held.until_drained().await;
    tracing::warn!("the builds are held: keep may stop this process");
    tokio::spawn(async move {
        tokio::time::sleep(LIFT_AFTER).await;
        tracing::warn!("keep held the builds and did not stop this process: the hold lifts");
        drop(held);
    });
    StatusCode::OK
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use axum::http::HeaderValue;
    use web::auth::gateways::{GATEWAY_HOP, GATEWAY_HOP_VALUE};

    /// A request's headers: its `Host`, and whatever else it carries.
    pub(crate) fn headers(
        host: &'static str,
        more: &[(&'static str, &'static str)],
    ) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert("host", HeaderValue::from_static(host));
        for (k, v) in more {
            h.insert(*k, HeaderValue::from_static(v));
        }
        h
    }

    #[test]
    fn only_a_caller_on_this_machine_is_answered() {
        let own: IpAddr = "192.168.1.2".parse().unwrap();
        let at = |s: &str| Some(s.parse::<SocketAddr>().unwrap());
        // As keep asks: the address its entry names, and nothing else said.
        let keep = headers("192.168.1.2:8081", &[]);
        assert!(asked_on_this_machine(at("127.0.0.1:5000"), own, &keep));
        assert!(asked_on_this_machine(at("[::1]:5000"), own, &keep));
        assert!(asked_on_this_machine(at("192.168.1.2:5000"), own, &keep));
        assert!(!asked_on_this_machine(at("192.168.1.3:5000"), own, &keep));
        assert!(!asked_on_this_machine(None, own, &keep));
    }

    /// **What another program here relays is not this machine asking**: a
    /// visitor's request through the gateway, by its mark or by the name it
    /// was sent to, and a page's in a browser.
    #[test]
    fn a_relayed_request_and_a_pages_are_refused() {
        let own: IpAddr = "192.168.1.2".parse().unwrap();
        for relayed in [
            headers("192.168.1.2:8081", &[(GATEWAY_HOP, GATEWAY_HOP_VALUE)]),
            headers("code.tokera.com", &[(GATEWAY_HOP, GATEWAY_HOP_VALUE)]),
            headers("bot.tokera.com", &[]),
            headers("127.0.0.1:8081", &[("origin", "https://attacker.example")]),
            headers("127.0.0.1:8081", &[("sec-fetch-site", "cross-site")]),
            HeaderMap::new(),
        ] {
            for peer in ["127.0.0.1:5000", "192.168.1.2:5000"] {
                let peer = Some(peer.parse().unwrap());
                assert!(!asked_on_this_machine(peer, own, &relayed), "{relayed:?}");
            }
        }
    }
}
