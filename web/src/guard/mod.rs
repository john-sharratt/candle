//! The gateway's front door: every request logged, and each client held to a
//! rate.
//!
//! **The access log** is one line a request at `web::access`: who (the visitor
//! [`client_ip`] names, and how it came), what (method, host, path), and how it
//! went (status, milliseconds), with the user agent. The query string is left
//! out — an OAuth code, a sign-in's state and a share link's key all ride in
//! it. Before this the gateway logged no request at all, so nothing said who
//! had asked for what, or from where.
//!
//! **The rate limits** ([`limits`]) answer a client over its rate `429` with
//! `Retry-After`, before the request reaches sign-in, a site or a member. The
//! estate's own traffic is never limited: loopback and the LAN, and anything a
//! member forwarded up or opened on its socket, which the member has already
//! admitted by its own rules.

pub mod bucket;
pub mod cidr;
pub mod client_ip;
pub mod limits;

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Instant;

use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::cluster::{ClusterPeer, MemberOrigin};
use client_ip::{client_ip, is_local, Via};
use limits::{Class, Limits};

/// The most of a path or a user agent a log line keeps.
const PATH_KEPT: usize = 200;
const AGENT_KEPT: usize = 120;

/// Log `req`, and refuse it when its client is over its rate.
pub async fn layer(State(limits): State<Arc<Limits>>, req: Request, next: Next) -> Response {
    let started = Instant::now();
    let peer = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ConnectInfo(a)| a.ip());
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
    let method = req.method().clone();
    let path = kept(req.uri().path(), PATH_KEPT);
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(|h| kept(h, PATH_KEPT))
        .unwrap_or_default();
    let agent = req
        .headers()
        .get(header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .map(|a| kept(a, AGENT_KEPT))
        .unwrap_or_default();
    let class = Class::of(req.uri().path());

    let limited = match client {
        Some(c) if !forwarded && !is_local(c) => limits.take(c, class, started).err(),
        _ => None,
    };
    let res = match limited {
        Some(wait) => too_many(wait),
        None => next.run(req).await,
    };
    tracing::info!(
        target: "web::access",
        client = %client.map_or_else(|| "-".to_string(), |c: IpAddr| c.to_string()),
        via,
        method = %method,
        host = %host,
        path = %path,
        status = res.status().as_u16(),
        ms = started.elapsed().as_millis() as u64,
        class = class.name(),
        limited = limited.is_some(),
        agent = %agent,
        "request"
    );
    res
}

/// `429` with the whole seconds until the client may ask again.
fn too_many(wait: f64) -> Response {
    let secs = wait.ceil().max(1.0) as u64;
    let mut res = (
        StatusCode::TOO_MANY_REQUESTS,
        "too many requests — slow down\n",
    )
        .into_response();
    if let Ok(v) = HeaderValue::from_str(&secs.to_string()) {
        res.headers_mut().insert(header::RETRY_AFTER, v);
    }
    res
}

/// The first `max` characters of `s`.
fn kept(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_says_when_to_come_back_in_whole_seconds() {
        let res = too_many(5.2);
        assert_eq!(res.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(res.headers()[header::RETRY_AFTER], "6");
        assert_eq!(too_many(0.1).headers()[header::RETRY_AFTER], "1");
    }

    #[test]
    fn what_is_kept_is_cut_by_character_not_byte() {
        assert_eq!(kept("/añb/c", 3), "/añ");
        assert_eq!(kept("/x", 200), "/x");
    }
}
