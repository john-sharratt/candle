//! Reverse proxy, with health gating.
//!
//! Three things it must get right:
//!
//!   * **Streaming** — SSE bodies are piped, never collected, so a stream that
//!     stays open for an hour costs nothing here.
//!   * **Upgrades** — on a 101 it stops speaking HTTP and becomes a byte tunnel
//!     between the two upgraded connections. That is how `/ws` works.
//!   * **Backoff** — a down upstream is not retried on every request. See
//!     [`crate::health`]; requests inside the window fail fast, and one probe
//!     is released when it expires.
//!
//! The request goes one of two ways ([`To`]): to the route's configured URL,
//! marked `x-tokera-hop: dumb` so the daemon there serves it rather than
//! forwarding it back up; or to a cluster member, over a stream on its socket
//! (`docs/replicated_substrate.md` §5.1). The header rewriting, streaming and
//! upgrade splice are the same either way. A member's socket that drops fails
//! what rides it (§5.6): `503` before the response head, an aborted body after,
//! `1011` on a tunnelled WebSocket.

use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode, Uri};
use axum::response::Response;
use cluster::clock::now_ms;
use cluster::gateway::{Failure, Hub};
use cluster::member::{DUMB_HOP, DUMB_HOP_VALUE, FROM_MEMBER};
use http_body_util::BodyExt;
use hyper::upgrade::OnUpgrade;
use hyper_util::rt::TokioIo;
use tokio::io::copy_bidirectional;

use crate::asset::relay_cache;
use crate::auth::gateways::{GATEWAY_HOP, GATEWAY_HOP_VALUE};
use crate::auth::{cookie, Identity};
use crate::cluster::{transport, tunnel};
use crate::config::Cache;
use crate::errors::{self, Problem};
use crate::health::{Gate, Health};
use crate::upstream_tls::HttpClient;

/// Hop-by-hop headers belong to one connection and are never forwarded
/// (RFC 9110 §7.6.1). `Upgrade` is handled explicitly rather than stripped —
/// tunnelling is the whole point for `/ws`.
pub const HOP_BY_HOP: [header::HeaderName; 7] = [
    header::CONNECTION,
    header::PROXY_AUTHENTICATE,
    header::PROXY_AUTHORIZATION,
    header::TE,
    header::TRAILER,
    header::TRANSFER_ENCODING,
    header::HeaderName::from_static("keep-alive"),
];

/// Identity headers the gateway sets on every forwarded request.
///
/// **These are the daemons' only source of identity**, which makes stripping
/// whatever the client sent non-negotiable: an inbound `X-Tokera-Email` that
/// survived would let anyone be anyone. They are cleared unconditionally and
/// re-set only from a session this gateway itself verified.
///
/// Cleared from every inbound request on ingress (`server::handle`) unless it
/// comes from a peer [`Builder::trust`] names — a client that sets one is
/// otherwise claiming to be someone — and set again here only from an identity
/// this gateway itself resolved.
///
/// [`Builder::trust`]: crate::server::Builder::trust
pub const IDENTITY_HEADERS: [&str; 9] = [
    "x-tokera-user",
    // The issuer half of the account key. In this list because it decides
    // *which* account a subject resolves to: a client able to set it could pick
    // its own namespace and, with a subject it knows, land on somebody else's
    // record. It is exactly as sensitive as the subject beside it.
    "x-tokera-provider",
    "x-tokera-email",
    "x-tokera-name",
    "x-tokera-picture",
    // Nothing sets this and nothing reads it. It is cleared because its name
    // says proof, and a client's word under it must reach no one.
    "x-tokera-assertion",
    // What a bearer token was granted, as the game's API reads it
    // (`docs/battlecities_app.md` §6): a caller that set it would be naming
    // its own rights.
    "x-tokera-scope",
    // The mark of a request that is this gateway's own, not one passed on for
    // a caller (`docs/battlecities_app.md` §4.4, §5): a member believes a
    // push's word and a flow's announcement only with it, so a client that
    // sent it would be speaking as the gateway.
    "x-tokera-forwarder",
    // The member a request came from, when another member sent it: what a
    // member's internal routes believe (§9.3). Set only from a stream the
    // member itself opened, so a client claiming it is claiming to be one.
    FROM_MEMBER,
];

/// The header a bearer token's scopes are stated upstream on, space-separated
/// (`docs/battlecities_app.md` §6).
pub const SCOPE_HEADER: &str = "x-tokera-scope";

/// The scopes of the bearer token a request's identity came from,
/// space-separated: put on the request by the server when it reads a token
/// for the site's API (`Auth::api_grant`), and stated upstream on
/// [`SCOPE_HEADER`]. A request whose identity is a browser's session carries
/// none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scope(pub String);

/// What a visitor is told when a daemon behind the gateway is not answering.
///
/// Deliberately says nothing about *where* it is. The page carrying this is
/// public, and the thing it is reporting on is by definition on a private
/// address — naming it turns an outage into a free map of the estate.
const UPSTREAM_DOWN: &str =
    "The service this page needs is not responding. It may be restarting or briefly offline.";

/// Where a request is sent.
pub enum To<'a> {
    /// The route's configured upstream.
    Url {
        client: &'a HttpClient,
        health: &'a Health,
        url: &'a str,
    },
    /// Member `node` of `app`, over its socket.
    Member {
        hub: &'a Arc<Hub>,
        app: &'a str,
        node: u64,
    },
}

pub struct Forward<'a> {
    pub to: To<'a>,
    pub rewrite_host: bool,
    pub peer: Option<IpAddr>,
    pub want_html: bool,
    /// Who the gateway decided this request is, if anyone.
    pub identity: Option<&'a Identity>,
    /// Whether the public entrance to this gateway is https, for
    /// `X-Forwarded-Proto`.
    ///
    /// From the deployment's own configuration, never from the request: an
    /// inbound `X-Forwarded-Proto` is only trustworthy when something trusted
    /// set it, and this gateway cannot tell that from a client that simply says
    /// so.
    pub secure: bool,
    /// The cache policy to apply **only where the upstream stated none** — see
    /// [`crate::asset::relay_cache`].
    pub cache: Cache,
    /// The member that opened the stream this request came on, if one did.
    pub from_member: Option<u64>,
}

/// Set the identity headers that name `id`, as every request this gateway
/// forwards carries them.
pub fn name_caller(headers: &mut HeaderMap, id: &Identity) {
    for (name, value) in [
        ("x-tokera-user", id.sub.as_str()),
        ("x-tokera-provider", id.provider.as_str()),
        ("x-tokera-email", id.email.as_str()),
        ("x-tokera-name", id.name.as_str()),
        ("x-tokera-picture", id.picture.as_str()),
    ] {
        // A name can hold anything a provider allows, including bytes no
        // header may carry. Skipping one field is the right failure: it must
        // never be able to inject a second header.
        if let Ok(v) = HeaderValue::from_str(value) {
            headers.insert(HeaderName::from_static(name), v);
        }
    }
}

/// How long a browser is told to wait before retrying a request a member's
/// dropped socket failed: it lands on another member, or the configured
/// upstream, as soon as it comes back.
const MEMBER_RETRY: Duration = Duration::from_secs(1);

pub async fn forward(f: Forward<'_>, req: Request) -> Response {
    // Fail fast while the backoff window is open — never hold a socket against
    // a machine we already know is not answering.
    if let To::Url { health, url, .. } = &f.to {
        if let Gate::Blocked {
            retry_after,
            last_error,
        } = health.gate(url)
        {
            // The visitor is told what is happening; the address it is
            // happening to stays in the log. This page is served to the
            // internet, and it used to name the host and port of whichever
            // daemon was down.
            let internal = match last_error {
                Some(e) => format!("{url} is not answering ({e})"),
                None => format!("{url} is not answering"),
            };
            return errors::respond(
                Problem::backing_off(UPSTREAM_DOWN, retry_after)
                    .with_cap(health.max_backoff())
                    .because(internal),
                f.want_html,
            );
        }
    }

    let (mut parts, body) = req.into_parts();
    let pq = parts
        .uri
        .path_and_query()
        .map(|p| p.as_str())
        .unwrap_or("/");
    // A member is sent the origin form over a stream of its own; an upstream
    // URL is dialled by the pooled client, which takes the absolute form.
    let target = match &f.to {
        To::Url { url, .. } => format!("{}{pq}", url.trim_end_matches('/')),
        To::Member { .. } => pq.to_string(),
    };
    let uri: Uri = match target.parse() {
        Ok(u) => u,
        Err(e) => {
            return errors::respond(
                Problem::upstream_down("This route is misconfigured.", None)
                    .because(format!("bad upstream URI `{target}`: {e}")),
                f.want_html,
            )
        }
    };

    let is_upgrade = parts.headers.contains_key(header::UPGRADE);
    // Take the client's upgrade handle BEFORE the parts are consumed, or the
    // 101 arrives with nothing to tunnel to.
    let client_upgrade = parts.extensions.remove::<OnUpgrade>();
    let orig_host = parts
        .headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);

    // Moved, not copied: nothing reads the request's own headers after this.
    let mut headers = std::mem::take(&mut parts.headers);
    for h in HOP_BY_HOP {
        headers.remove(&h);
    }
    // Strip first, always — before deciding whether we have anyone to name.
    // Anything the client sent under these names is a forgery attempt by
    // construction, since only this process may set them.
    for name in IDENTITY_HEADERS {
        headers.remove(name);
    }
    if let Some(id) = f.identity {
        name_caller(&mut headers, id);
        // What the caller's bearer token may do, when the identity came from
        // one for this site's API. Always said for such a token, even when it
        // holds no scope the site still names: upstream reads a caller with no
        // such header as a browser's session, which may do everything.
        if let Some(Scope(granted)) = parts.extensions.get::<Scope>() {
            let said = HeaderValue::from_str(granted).unwrap_or(HeaderValue::from_static(""));
            headers.insert(header::HeaderName::from_static(SCOPE_HEADER), said);
        }
    }
    match &f.to {
        // The daemon at the configured URL serves this itself, whatever its
        // own link to the cluster says (§5.8), and reads this gateway's word
        // for the caller off a hop no page can claim to be ([`GATEWAY_HOP`]).
        // The visitor's session is replayable on every site, so it goes no
        // further than here; the upstream's own cookies are its own.
        To::Url { .. } => {
            headers.insert(
                header::HeaderName::from_static(DUMB_HOP),
                HeaderValue::from_static(DUMB_HOP_VALUE),
            );
            headers.insert(
                header::HeaderName::from_static(GATEWAY_HOP),
                HeaderValue::from_static(GATEWAY_HOP_VALUE),
            );
            cookie::strip_own(&mut headers);
        }
        // Nothing a member serves reads a cookie (§5.1), and its socket is what
        // says the gateway sent this.
        To::Member { .. } => {
            headers.remove(GATEWAY_HOP);
            headers.remove(header::COOKIE);
            if let Some(node) = f.from_member {
                if let Ok(v) = HeaderValue::from_str(&format!("{node:016x}")) {
                    headers.insert(HeaderName::from_static(FROM_MEMBER), v);
                }
            }
        }
    }
    if is_upgrade {
        // Hop-by-hop, but exactly what the upstream must see for a websocket.
        headers.insert(header::CONNECTION, HeaderValue::from_static("upgrade"));
    }
    if f.rewrite_host {
        if let Some(v) = uri
            .authority()
            .and_then(|a| HeaderValue::from_str(a.as_str()).ok())
        {
            headers.insert(header::HOST, v);
        }
    }
    if let Some(v) = orig_host
        .as_deref()
        .and_then(|h| HeaderValue::from_str(h).ok())
    {
        headers.insert(header::HeaderName::from_static("x-forwarded-host"), v);
    }
    // The scheme the *client* used, which on a TLS deployment is not the scheme
    // of this hop. Hardcoding `http` told every daemon behind the gateway that
    // the connection was insecure, so any of them setting cookie `Secure` flags,
    // building absolute redirect or callback URLs, or enforcing HSTS from this
    // header did the wrong thing on the production https site — with no config
    // available to correct it.
    headers.insert(
        header::HeaderName::from_static("x-forwarded-proto"),
        HeaderValue::from_static(if f.secure { "https" } else { "http" }),
    );
    if let Some(v) = f
        .peer
        .and_then(|ip| HeaderValue::from_str(&ip.to_string()).ok())
    {
        headers.insert(header::HeaderName::from_static("x-forwarded-for"), v);
    }

    let mut up_req = hyper::Request::builder()
        .method(parts.method.clone())
        .uri(uri)
        .body(body)
        .expect("parts came from a valid request");
    *up_req.headers_mut() = headers;

    let mut up_res = match &f.to {
        To::Url {
            client,
            health,
            url,
        } => match client.request(up_req).await {
            // Reaching the upstream at all counts — a 500 from a live daemon is
            // the daemon's answer to pass through, not a reason to take the
            // route out of service. Only transport failures open the window.
            Ok(r) => {
                health.on_success(url);
                r
            }
            Err(e) => {
                let retry = health.on_failure(url, &e.to_string());
                return errors::respond(
                    Problem::upstream_down(UPSTREAM_DOWN, Some(retry))
                        .with_cap(health.max_backoff())
                        .because(format!("{url} is not answering: {e}")),
                    f.want_html,
                );
            }
        },
        To::Member { hub, app, node } => match transport::send(hub, app, *node, up_req).await {
            Ok(r) => r,
            Err(e) => {
                hub.traffic.failed(Failure::BeforeHead, now_ms());
                return errors::respond(
                    Problem::upstream_down(UPSTREAM_DOWN, Some(MEMBER_RETRY))
                        .because(format!("{app} member {node:016x}: {e}")),
                    f.want_html,
                );
            }
        },
    };

    if up_res.status() == StatusCode::SWITCHING_PROTOCOLS {
        let upstream_upgrade = up_res.extensions_mut().remove::<OnUpgrade>();
        let member_hub = match &f.to {
            To::Member { hub, .. } => Some(Arc::clone(hub)),
            To::Url { .. } => None,
        };
        match (client_upgrade, upstream_upgrade) {
            (Some(cu), Some(uu)) => {
                tokio::spawn(async move {
                    match tokio::try_join!(cu, uu) {
                        Ok((c, u)) => {
                            let mut c = TokioIo::new(c);
                            let mut u = TokioIo::new(u);
                            match member_hub {
                                Some(hub) => tunnel::splice(c, u, hub).await,
                                None => {
                                    // A websocket ending is routine, so this
                                    // is debug.
                                    if let Err(e) = copy_bidirectional(&mut c, &mut u).await {
                                        tracing::debug!(error = %e, "tunnel closed");
                                    }
                                }
                            }
                        }
                        Err(e) => tracing::warn!(error = %e, "upgrade handshake failed"),
                    }
                });
            }
            _ => tracing::warn!("101 from upstream with no upgrade handle on one side"),
        }
    }

    let upgraded = up_res.status() == StatusCode::SWITCHING_PROTOCOLS;
    let (rp, rb) = up_res.into_parts();
    // Piped, not collected. A member's body that fails part-way is counted, and
    // its error carried on, so the client sees a truncated response rather than
    // a short one that looks complete (§5.6).
    let body = match &f.to {
        To::Url { .. } => Body::new(rb),
        To::Member { hub, .. } => {
            let hub = Arc::clone(hub);
            Body::new(rb.map_err(move |e| {
                hub.traffic.failed(Failure::MidBody, now_ms());
                e
            }))
        }
    };
    let mut out = Response::from_parts(rp, body);
    for h in HOP_BY_HOP {
        out.headers_mut().remove(&h);
    }
    // An upstream's `Alt-Svc` names *its* ports — zend on its TLS entrance
    // advertises HTTP/3 on 8444, a private port. Passed through, a browser
    // would try QUIC there on the public name and mark HTTP/3 broken for it.
    // What the gateway offers is the gateway's to say: its own TLS entrance
    // sets the header on the way out.
    out.headers_mut().remove(header::ALT_SVC);
    if upgraded {
        // `Connection` is hop-by-hop and was just stripped with the rest — but
        // on a 101 it is the header that makes the handshake valid, and a
        // client that does not see it rejects the response outright rather than
        // switching protocols. It describes this hop, so we state it for this
        // hop instead of forwarding the upstream's.
        out.headers_mut()
            .insert(header::CONNECTION, HeaderValue::from_static("upgrade"));
    } else {
        relay_cache(out.headers_mut(), f.cache);
    }
    out
}
