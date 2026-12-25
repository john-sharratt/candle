//! The gateway status page (§12): `GET /gateway` serves it and
//! `GET /gateway/status.json` its data, on every host, merged ahead of site
//! routing, and an admin's only — roles resolved from the estate's role table
//! (`roles_file:`). The page wears tokera.com's own top bar and stylesheets, so
//! it reads as part of the site it is linked from. It polls once a second. The
//! gateway's own commands,
//! `drain-gateway`, `undrain-gateway` (§12.4) and `revoke-sign-in`, which ends
//! everything one person is signed in to, are `POST`s beside them, and
//! a member's maintenance commands go down its socket from
//! `/gateway/member/<app>/<node>/…`.

use std::net::SocketAddr;
use std::sync::{Arc, LazyLock};

use axum::extract::{ConnectInfo, Path, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode, Uri};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Extension, Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use super::route::{forward, Context};
use super::{upgrades, Gateway, MemberOrigin};
use crate::auth::revoked::Who;
use crate::auth::{Auth, Identity, Role, Roles};
use crate::config::Cache;
use crate::guard::LocalPeer;
use crate::site::tokera::page::{nav_bar, Nav};

/// Where the page's template takes tokera.com's top bar.
const TOP_BAR: &str = "{{TOP_BAR}}";

/// The page itself: static, reading `status.json`, under the site's top bar.
static PAGE: LazyLock<String> =
    LazyLock::new(|| include_str!("gateway.html").replace(TOP_BAR, nav_bar(Nav::Admin)));

/// How many coordination-log entries `status.json` carries by default.
const LOG_LIMIT: usize = 500;

#[derive(Clone)]
struct PageState {
    gateway: Arc<Gateway>,
    auth: Option<Arc<Auth>>,
    roles: Roles,
}

pub fn router(gateway: Arc<Gateway>, auth: Option<Arc<Auth>>, roles: Roles) -> Router {
    Router::new()
        .route("/gateway", get(page))
        .route("/gateway/status.json", get(status))
        .route("/gateway/command/drain-gateway", post(drain))
        .route("/gateway/command/undrain-gateway", post(undrain))
        .route("/gateway/command/revoke-sign-in", post(revoke_sign_in))
        .route("/gateway/member/:app/:node/*rest", any(member))
        .with_state(PageState {
            gateway: gateway.clone(),
            auth: auth.clone(),
            roles: roles.clone(),
        })
        .merge(upgrades::router(gateway, auth, roles))
}

/// The caller, if an admin — by session or by the ops key
/// ([`Gateway::caller`]) — else the refusal for one who is not. Boxed because
/// a `Response` is large and this is the cold path.
fn admin(
    s: &PageState,
    headers: &HeaderMap,
    origin: Option<&MemberOrigin>,
    local: bool,
) -> Result<Option<Identity>, Box<Response>> {
    let identity = s.gateway.caller(s.auth.as_deref(), headers, origin, local);
    let role = s.roles.of(identity.as_ref());
    if role.at_least(Role::Admin) {
        return Ok(identity);
    }
    let status = if identity.is_none() {
        StatusCode::UNAUTHORIZED
    } else {
        StatusCode::FORBIDDEN
    };
    Err(Box::new(
        (
            status,
            Json(json!({
                "error": if identity.is_none() { "unauthorized" } else { "forbidden" },
                "detail": format!("the gateway's status is an admin's; you are `{role}`"),
            })),
        )
            .into_response(),
    ))
}

/// The member a request came up from, when one did ([`MemberOrigin`]).
type Origin = Option<Extension<MemberOrigin>>;

fn origin_of(origin: &Origin) -> Option<&MemberOrigin> {
    origin.as_ref().map(|Extension(o)| o)
}

/// Whether the request came from the estate's own machines ([`LocalPeer`]).
type Local = Option<Extension<LocalPeer>>;

async fn page(
    State(s): State<PageState>,
    origin: Origin,
    local: Local,
    headers: HeaderMap,
) -> Response {
    if let Err(refused) = admin(&s, &headers, origin_of(&origin), local.is_some()) {
        return *refused;
    }
    ([(header::CACHE_CONTROL, "no-store")], Html(PAGE.as_str())).into_response()
}

/// **A member is reached for its commands and its log search, nothing else.**
#[cfg(test)]
#[test]
fn a_member_is_reached_for_its_commands_and_its_logs() {
    assert!(reaches_member("v1/cluster/command/drain"));
    assert!(reaches_member("v1/logs"));
    assert!(!reaches_member("v1/logs/../substrate"));
    assert!(!reaches_member("v1/status"));
    assert!(!reaches_member("v1/npc/1/discord/trace"));
}

/// **The page wears tokera.com's bar and stylesheets**, so it reads as part of
/// the site it is linked from; its template has no placeholder left over.
#[cfg(test)]
#[test]
fn the_page_wears_the_sites_bar() {
    assert!(!PAGE.contains(TOP_BAR));
    assert!(PAGE.contains(r#"<header class="site-top">"#));
    assert!(PAGE.contains(r#"<body class="tokera">"#));
    for sheet in ["/base.css", "/lib/estate.css", "/site.css"] {
        assert!(PAGE.contains(&format!(r#"href="{sheet}""#)), "{sheet}");
    }
    // No link in the public nav is marked as this page.
    assert!(!PAGE.contains(r#"aria-current="page""#));
}

#[derive(Deserialize)]
struct LogQuery {
    #[serde(default)]
    log: Option<usize>,
}

/// The gateway's status, as the page reads it: an admin's, or a caller's that
/// presents the status key (`status_key.rs`) — how a script or an operator
/// without a browser session reads how the cluster stands.
async fn status(
    State(s): State<PageState>,
    origin: Origin,
    local: Local,
    headers: HeaderMap,
    Query(q): Query<LogQuery>,
) -> Response {
    let keyed = s
        .gateway
        .status_key
        .as_ref()
        .is_some_and(|k| k.presented(&headers));
    if !keyed {
        if let Err(refused) = admin(&s, &headers, origin_of(&origin), local.is_some()) {
            return *refused;
        }
    }
    let mut status = match serde_json::to_value(s.gateway.hub.status(q.log.unwrap_or(LOG_LIMIT))) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("the status did not serialize: {e}"),
            )
                .into_response()
        }
    };
    status["peers"] = s.gateway.peers_view().unwrap_or(Value::Null);
    ([(header::CACHE_CONTROL, "no-store")], Json(status)).into_response()
}

/// Stop admitting member sockets, close the ones there with `1001`, and
/// answer once the requests in flight have finished, or a minute has passed.
async fn drain(
    State(s): State<PageState>,
    origin: Origin,
    local: Local,
    headers: HeaderMap,
) -> Response {
    if let Err(refused) = admin(&s, &headers, origin_of(&origin), local.is_some()) {
        return *refused;
    }
    let still_open = s.gateway.hub.drain_gateway().await;
    Json(json!({ "draining": true, "still_open": still_open })).into_response()
}

async fn undrain(
    State(s): State<PageState>,
    origin: Origin,
    local: Local,
    headers: HeaderMap,
) -> Response {
    if let Err(refused) = admin(&s, &headers, origin_of(&origin), local.is_some()) {
        return *refused;
    }
    s.gateway.hub.undrain_gateway();
    Json(json!({ "draining": false })).into_response()
}

/// End everything a person holds — their sessions, and what clients were
/// granted as them — issued up to now ([`Auth::revoke`]): `{"email": "…"}`, or
/// the account, `{"provider": "…", "sub": "…"}`. They may sign in again; the
/// role table is what keeps somebody out.
///
/// A socket already open stays open until it closes: what is ended is what the
/// person presents next.
async fn revoke_sign_in(
    State(s): State<PageState>,
    origin: Origin,
    local: Local,
    headers: HeaderMap,
    Json(who): Json<Who>,
) -> Response {
    let by = match admin(&s, &headers, origin_of(&origin), local.is_some()) {
        Ok(by) => by,
        Err(refused) => return *refused,
    };
    let refuse = |status: StatusCode, detail: String| {
        (status, Json(json!({"error": "refused", "detail": detail}))).into_response()
    };
    let Some(auth) = s.auth.clone() else {
        return refuse(
            StatusCode::CONFLICT,
            "this gateway signs nobody in, so there is nothing to revoke".into(),
        );
    };
    let who = match who.checked() {
        Ok(who) => who,
        Err(why) => return refuse(StatusCode::BAD_REQUEST, why),
    };
    let revoking = who.clone();
    let revoked = tokio::task::spawn_blocking(move || auth.revoke(revoking)).await;
    let failed = match revoked {
        Ok(Ok(at)) => {
            tracing::warn!(
                target: "web::auth",
                ?who,
                by = by.map_or_else(String::new, |i| i.email),
                "every sign-in of a person revoked"
            );
            return Json(json!({ "revoked": who, "issued_up_to": at })).into_response();
        }
        Ok(Err(e)) => format!("{e:#}"),
        Err(e) => e.to_string(),
    };
    tracing::error!(target: "web::auth", ?who, "a revocation was not recorded: {failed}");
    refuse(
        StatusCode::INTERNAL_SERVER_ERROR,
        "the revocation could not be recorded, so nothing was revoked".into(),
    )
}

/// The member routes the page reaches through this gateway: its maintenance
/// commands and their jobs.
const MEMBER_ROUTES: &str = "v1/cluster/";

/// A member's log search. A machine's log is its daemon's, not one app's, so
/// it is read through whichever of the machine's members is joined — the
/// npcd member while the zend one is still loading, and the other way round.
const MEMBER_LOGS: &str = "v1/logs";

/// Whether `rest` is a route [`member`] forwards.
fn reaches_member(rest: &str) -> bool {
    rest.starts_with(MEMBER_ROUTES) || rest == MEMBER_LOGS
}

/// A maintenance command or a log search for one member, forwarded down its
/// socket (§12.4): `/gateway/member/<app>/<node>/v1/cluster/command/…`, or
/// `…/v1/logs?…`. The page is served on every host, so the member is named by
/// its app here rather than by the host the request arrived on.
async fn member(
    State(s): State<PageState>,
    Path((app, node, rest)): Path<(String, String, String)>,
    peer: Option<ConnectInfo<SocketAddr>>,
    mut req: Request,
) -> Response {
    let local = req.extensions().get::<LocalPeer>().is_some();
    let identity = match admin(
        &s,
        req.headers(),
        req.extensions().get::<MemberOrigin>(),
        local,
    ) {
        Ok(identity) => identity,
        Err(refused) => return *refused,
    };
    let refuse = |status: StatusCode, detail: String| {
        (status, Json(json!({"error": "refused", "detail": detail}))).into_response()
    };
    if !reaches_member(&rest) {
        return refuse(
            StatusCode::NOT_FOUND,
            format!("only /{MEMBER_ROUTES}… and /{MEMBER_LOGS} reach a member from this page"),
        );
    }
    let Ok(node) = u64::from_str_radix(&node, 16) else {
        return refuse(StatusCode::BAD_REQUEST, format!("{node:?} is not a node"));
    };
    if !s.gateway.hub.has_member(&app, node) {
        return refuse(
            StatusCode::NOT_FOUND,
            format!("no {app} member {node:016x} on this gateway"),
        );
    }
    let target = match req.uri().query() {
        Some(q) => format!("/{rest}?{q}"),
        None => format!("/{rest}"),
    };
    match target.parse::<Uri>() {
        Ok(uri) => *req.uri_mut() = uri,
        Err(e) => return refuse(StatusCode::BAD_REQUEST, format!("{target:?}: {e}")),
    }
    let ctx = Context {
        want_html: false,
        peer: peer.map(|ConnectInfo(a)| a.ip()),
        identity: identity.as_ref(),
        secure: false,
        cache: Cache::default(),
        roles: &s.roles,
        from_member: None,
    };
    forward(&s.gateway, &app, node, &ctx, req).await
}

#[cfg(test)]
mod revoking {
    use std::fs;
    use std::path::Path as FsPath;

    use axum::body::{to_bytes, Body};
    use cluster::gateway::Hub;
    use cluster::handshake::GroupKey;
    use tower::ServiceExt;

    use super::*;
    use crate::auth::cookie;
    use crate::auth::session::{now_secs, sign, Key, Session};
    use crate::config::Auth as AuthConfig;

    const ROLES: &str = "people:\n\
        \x20 - {email: boss@example.com, role: admin}\n\
        \x20 - {email: friend@example.com, role: user}\n";

    fn auth(dir: &FsPath) -> Arc<Auth> {
        let (key, secret) = (dir.join("session.key"), dir.join("client.secret"));
        fs::write(&key, [7u8; 48]).unwrap();
        fs::write(&secret, "s3cret").unwrap();
        let cfg: AuthConfig = serde_yaml::from_str(&format!(
            "cookie_domain: .example.com\nsession_secret_file: '{}'\n\
             google:\n  client_id: c\n  client_secret_file: '{}'\n  \
             redirect_uri: https://example.com/auth/callback\n",
            key.display(),
            secret.display()
        ))
        .unwrap();
        Arc::new(Auth::new(cfg, serde_yaml::from_str(ROLES).unwrap()).unwrap())
    }

    /// The session cookie of `name@example.com`, signed in a minute ago.
    fn cookie_of(name: &str) -> String {
        let identity = Identity {
            provider: "google".into(),
            sub: name.into(),
            email: format!("{name}@example.com"),
            name: String::new(),
            picture: String::new(),
            exp: now_secs() + 600,
        };
        let session = Session::issue(&identity, now_secs() - 60, name.into());
        let token = sign(&Key::new(vec![7u8; 48]).unwrap(), &session);
        format!("{}={token}", cookie::SESSION)
    }

    /// **An admin ends a person's sign-ins, and nobody else ends anyone's**:
    /// the person's session is nobody from then on, the admin's holds, and an
    /// ask that names nobody is refused.
    #[tokio::test]
    async fn an_admin_revokes_a_persons_sign_ins() {
        let dir = tempfile::tempdir().unwrap();
        let auth = auth(dir.path());
        let gateway = Gateway::with_hub(Hub::new(GroupKey::from_bytes([7; 32]), "g"));
        let app = router(
            gateway,
            Some(auth.clone()),
            serde_yaml::from_str(ROLES).unwrap(),
        );
        let ask = |by: Option<&str>, body: &'static str| {
            let mut req = Request::post("/gateway/command/revoke-sign-in")
                .header(header::CONTENT_TYPE, "application/json");
            if let Some(name) = by {
                req = req.header(header::COOKIE, cookie_of(name));
            }
            let sent = app.clone().oneshot(req.body(Body::from(body)).unwrap());
            async move {
                let res = sent.await.unwrap();
                let status = res.status().as_u16();
                let bytes = to_bytes(res.into_body(), 1 << 16).await.unwrap();
                let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                (status, body)
            }
        };
        let signed_in = |name: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(header::COOKIE, cookie_of(name).parse().unwrap());
            auth.identity(&headers).is_some()
        };
        let friend = r#"{"email": "Friend@example.com"}"#;
        assert_eq!(ask(None, friend).await.0, 401);
        assert_eq!(ask(Some("friend"), friend).await.0, 403);
        assert_eq!(ask(Some("boss"), r#"{"email": "friend"}"#).await.0, 400);
        assert!(signed_in("friend"), "nothing refused revoked anything");

        let (status, body) = ask(Some("boss"), friend).await;
        assert_eq!(status, 200);
        assert_eq!(body["revoked"], json!({"email": "friend@example.com"}));
        assert!(!signed_in("friend"));
        assert!(signed_in("boss"));
    }
}
