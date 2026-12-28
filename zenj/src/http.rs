//! What `zenj` serves, on its listener and on the streams its cluster socket
//! carries alike (§3.1, §13):
//!
//! | Route | |
//! |---|---|
//! | `/v1/zenj/mcp` | the tools |
//! | `GET /v1/zenj/status` | the live view, for a page or a watcher |
//! | `GET /v1/zenj/events?since=N` | the event log after a cursor |
//! | `GET /v1/status` | what keep's guard reads: the decks' state, refusing nothing |
//! | `/` | the page, its files and what it is told ([`crate::page`], §14.1) |
//!
//! Identity headers are believed only from the socket and from a listed
//! gateway, as the aggregator believes them; from anyone else they are
//! dropped before anything reads them.
//!
//! What followers read is served on a listener of the house's own
//! ([`crate::follow::feed`], §8.1) and is none of these.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use axum::extract::{ConnectInfo, Query, Request, State};
use axum::http::HeaderMap;
use axum::middleware::{from_fn_with_state, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use mcp_server::http;
use serde_json::{json, Value};
use web::auth::gateways::from_gateway;
use web::cluster::ClusterPeer;
use web::proxy::IDENTITY_HEADERS;

use crate::live::Live;
use crate::tools::Dj;

pub const MCP_PATH: &str = "/v1/zenj/mcp";
pub const STATUS_PATH: &str = "/v1/zenj/status";
pub const EVENTS_PATH: &str = "/v1/zenj/events";
/// keep's guard reads every service's status here.
pub const KEEP_STATUS_PATH: &str = "/v1/status";

/// What keep's guard is told: the decks' state, and never a refusal. The
/// decks do not reserve the machine (`docs/house_modes.md` §4): builds,
/// deploys and ingest run beside an open rekordbox, playing or not.
pub fn keep_status(l: &Live) -> Value {
    json!({
        "app": "zenj",
        "live": l.live,
        "rekordbox": l.rekordbox,
        "hands": l.holder.name(),
    })
}

async fn status(State(dj): State<Arc<Dj>>) -> Json<Value> {
    Json(serde_json::to_value(&**dj.live.load()).unwrap_or(Value::Null))
}

async fn keep(State(dj): State<Arc<Dj>>) -> Json<Value> {
    Json(keep_status(&dj.live.load()))
}

async fn events(State(dj): State<Arc<Dj>>, Query(q): Query<HashMap<String, String>>) -> Response {
    let since = q.get("since").and_then(|s| s.parse().ok()).unwrap_or(0);
    let got = dj.events.since(since, 500);
    Json(json!({"events": got, "cursor": got.last().map_or(dj.events.last().max(since), |e| e.id)}))
        .into_response()
}

/// Whether a request's identity is believed: it came off the socket, or from a
/// listed gateway carrying the gateway's mark, which no page in a browser on
/// the gateway's machine can set.
pub fn believed(
    on_socket: bool,
    peer: Option<IpAddr>,
    headers: &HeaderMap,
    gateways: &[IpAddr],
) -> bool {
    on_socket || (from_gateway(headers) && peer.is_some_and(|p| gateways.contains(&p)))
}

async fn believe(State(gateways): State<Arc<[IpAddr]>>, mut req: Request, next: Next) -> Response {
    let on_socket = req.extensions().get::<ClusterPeer>().is_some();
    let peer = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ConnectInfo(a)| a.ip());
    if !believed(on_socket, peer, req.headers(), &gateways) {
        for name in IDENTITY_HEADERS {
            req.headers_mut().remove(name);
        }
    }
    next.run(req).await
}

pub fn router(dj: Arc<Dj>, page: Router, gateways: Arc<[IpAddr]>) -> Router {
    Router::new()
        .route(
            MCP_PATH,
            post(http::post::<Dj>)
                .get(http::get)
                .delete(http::delete::<Dj>),
        )
        .route(STATUS_PATH, get(status))
        .route(EVENTS_PATH, get(events))
        .route(KEEP_STATUS_PATH, get(keep))
        .with_state(dj)
        .merge(page)
        .layer(from_fn_with_state(gateways, believe))
}

#[cfg(test)]
mod tests {
    use axum::body::{to_bytes, Body};
    use axum::http::{HeaderValue, Request as HttpRequest};
    use tower::ServiceExt;
    use web::auth::gateways::{GATEWAY_HOP, GATEWAY_HOP_VALUE};

    use super::*;
    use crate::tools::fixture::dj;

    /// **keep is never told to refuse**: closed, open between tracks, or
    /// playing, the status carries the decks' state and no `refuse`.
    #[test]
    fn keep_is_never_refused() {
        let closed = keep_status(&Live::default());
        assert_eq!(
            closed,
            json!({"app": "zenj", "live": false, "rekordbox": false, "hands": "human"})
        );
        let playing = keep_status(&Live {
            rekordbox: true,
            live: true,
            ..Live::default()
        });
        assert_eq!(
            playing,
            json!({"app": "zenj", "live": true, "rekordbox": true, "hands": "human"})
        );
    }

    #[test]
    fn identity_is_believed_from_the_socket_or_a_listed_gateway() {
        let gw: IpAddr = "127.0.0.1".parse().unwrap();
        let other: IpAddr = "192.168.0.9".parse().unwrap();
        let bare = HeaderMap::new();
        let mut marked = HeaderMap::new();
        marked.insert(GATEWAY_HOP, HeaderValue::from_static(GATEWAY_HOP_VALUE));
        assert!(believed(true, None, &bare, &[gw]));
        assert!(believed(false, Some(gw), &marked, &[gw]));
        assert!(!believed(false, Some(gw), &bare, &[gw]), "a browser there");
        assert!(!believed(false, Some(other), &marked, &[gw]));
        assert!(!believed(false, None, &marked, &[gw]));
    }

    /// **The page is told who sent a request by a gateway alone**: the same
    /// headers from anyone else are gone before it reads them.
    #[tokio::test]
    async fn the_page_believes_only_a_gateway() {
        async fn who(headers: HeaderMap) -> String {
            let named = headers.contains_key("x-tokera-user");
            named.to_string()
        }
        let (dj, _rx) = dj();
        let gw: IpAddr = "127.0.0.1".parse().unwrap();
        let page = Router::new().route("/", get(who));
        let r = router(Arc::new(dj), page, Arc::from(vec![gw]));
        let ask = |from: [u8; 4]| {
            let mut req = HttpRequest::get("/")
                .header("x-tokera-user", "1")
                .header(GATEWAY_HOP, GATEWAY_HOP_VALUE)
                .body(Body::empty())
                .unwrap();
            req.extensions_mut()
                .insert(ConnectInfo(SocketAddr::from((from, 9))));
            let r = r.clone();
            async move {
                let res = r.oneshot(req).await.unwrap();
                to_bytes(res.into_body(), 1 << 10).await.unwrap()
            }
        };
        assert_eq!(ask([127, 0, 0, 1]).await, "true");
        assert_eq!(ask([192, 168, 0, 9]).await, "false");
    }

    /// **keep's status answers on the path keep reads**, from the live view.
    #[tokio::test]
    async fn the_status_keep_reads_is_served() {
        let (dj, _rx) = dj();
        dj.live.store(Arc::new(Live {
            live: true,
            ..Live::default()
        }));
        let r = router(Arc::new(dj), Router::new(), Arc::from(vec![]));
        let res = r
            .oneshot(
                HttpRequest::get(KEEP_STATUS_PATH)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body: Value =
            serde_json::from_slice(&to_bytes(res.into_body(), 1 << 16).await.unwrap()).unwrap();
        assert_eq!(body["live"], true);
        assert!(body.get("refuse").is_none());
    }
}
