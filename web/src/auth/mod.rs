//! Sign-in for the whole estate, owned by the gateway.
//!
//! One account reaches `tokera.com`, `code.tokera.com`, `bot.tokera.com` and `zenj.tokera.com`,
//! and the mechanism is deliberately boring: the gateway runs the OIDC dance
//! and issues a session cookie on the **parent domain**, so the browser
//! presents it to each subsite without any of them being involved. No
//! cross-origin handshake, no token in a URL fragment, no second login page.
//!
//! The daemons therefore never authenticate anyone. They read the identity the
//! gateway states, on headers the gateway sets and strips
//! ([`crate::proxy`]) — which is safe exactly as far as the daemons are
//! unreachable except through the gateway. That is the trust boundary, and it
//! is the reason they listen on private addresses. The session itself goes no
//! further than this gateway: whoever holds it is the person, on every site.
//!
//! A sign-in can be ended before it expires ([`revoked`]): signing out ends
//! that browser's session, and an admin's `revoke-sign-in`
//! (`crate::cluster::page`) ends everything a person holds.
//!
//! Routes, mounted ahead of site routing so a site that proxies `/` cannot
//! swallow them:
//!
//! ```text
//! GET  /auth/login?next=…   → the provider
//! GET  /auth/callback       → sets the session cookie, returns to `next`
//! POST /auth/logout         → ends the session and clears it
//! GET  /auth/me             → who the browser is, or that nobody is
//! ```
//!
//! Beside them, the authorization server for `/mcp` ([`mcp`]): its discovery
//! documents, `/oauth/authorize` and `/oauth/token`, signing in through the
//! same session.

use std::sync::Arc;

use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;

pub mod cookie;
pub mod forwarded;
pub mod gateways;
pub mod mcp;
pub mod oidc;
pub mod repo_grants;
pub mod revoked;
pub mod role;
pub mod session;

pub use gateways::Gateways;
pub use repo_grants::{repo_grants, RepoGrants};
pub use role::{Person, Principal, Role, Roles};
pub use session::Identity;

use crate::config::{Auth as AuthConfig, CookieDomain, Site};
use revoked::{Revoked, Who};
use session::{Key, Session};

/// How long a browser has to complete the round trip to the provider.
const PENDING_TTL_SECS: u64 = 15 * 60;

/// Everything the auth routes need, resolved once at startup.
pub struct Auth {
    cfg: AuthConfig,
    key: Key,
    client_secret: String,
    /// Derived from the redirect URI's scheme — see [`cookie::set`].
    secure: bool,
    http: reqwest::Client,
    /// The gateway's roles, so `/auth/me` can say what the caller may do — a
    /// page offers an admin's links only to an admin.
    roles: Roles,
    /// The sites whose `/api` takes a bearer token with scopes
    /// (`sites[].api_scopes`, [`mcp`]).
    api_sites: Vec<ApiSite>,
    /// What was signed and no longer holds, kept beside the session key.
    revoked: Revoked,
}

/// A site whose `/api` takes a bearer token: its hosts, as the site names
/// them, and the scopes a token may be granted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiSite {
    pub hosts: Vec<String>,
    pub scopes: Vec<String>,
}

impl Auth {
    /// Read the secrets off disk and assemble.
    ///
    /// Fails loudly, but only ever reached when a config *has* an `auth:`
    /// block — sign-in is opt-in precisely so that a public site is never held
    /// hostage to a key it does not need. Once opted in, a gateway that starts
    /// with silently broken sign-in is the worse outcome, so this is fatal.
    pub fn new(cfg: AuthConfig, roles: Roles) -> anyhow::Result<Self> {
        let raw = std::fs::read(&cfg.session_secret_file).map_err(|e| {
            anyhow::anyhow!(
                "reading {}: {e}\n\
                 \n\
                 This file signs sign-in sessions. Either create it —\n\
                     32+ random bytes, e.g. `head -c 48 /dev/urandom | base64 > {0}`\n\
                 — or comment out the `auth:` block to run without sign-in; the\n\
                 public pages do not need it.",
                cfg.session_secret_file.display()
            )
        })?;
        let key = Key::new(trim(raw))?;

        let secret = std::fs::read(&cfg.google.client_secret_file).map_err(|e| {
            anyhow::anyhow!(
                "reading {}: {e}\n\
                 \n\
                 This is the OAuth client secret from the Google Cloud console\n\
                 (APIs & Services → Credentials → OAuth 2.0 Client ID). Comment\n\
                 out the `auth:` block to run without sign-in.",
                cfg.google.client_secret_file.display()
            )
        })?;
        let client_secret = String::from_utf8(trim(secret))?;
        if client_secret.is_empty() {
            anyhow::bail!("{} is empty", cfg.google.client_secret_file.display());
        }

        let secure = cfg.google.redirect_uri.starts_with("https://");
        let revoked = Revoked::kept_in(&cfg.session_secret_file.with_file_name(revoked::FILE))?;
        Ok(Self {
            cfg,
            key,
            client_secret,
            secure,
            http: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(15))
                .build()?,
            roles,
            api_sites: Vec::new(),
            revoked,
        })
    }

    /// With the `/api` of each of `sites` that names scopes for one taking
    /// bearer tokens ([`mcp`]).
    pub fn with_api_sites(mut self, sites: &[Site]) -> Self {
        self.api_sites = sites
            .iter()
            .filter(|site| !site.api_scopes.is_empty())
            .map(|site| ApiSite {
                hosts: site.hosts.clone(),
                scopes: site.api_scopes.clone(),
            })
            .collect();
        self
    }

    /// The identity this request carries, if any. Silent on a bad, expired or
    /// ended session: to a caller "not signed in" and "signed in with a stale
    /// session" are the same state, and both mean show the sign-in button.
    pub fn identity(&self, headers: &HeaderMap) -> Option<Identity> {
        let raw = cookie::get(headers, cookie::SESSION)?;
        let session = match session::open(&self.key, raw, session::now_secs()) {
            Ok(session) => session,
            Err(e) => {
                tracing::debug!(error = %e, "ignoring session cookie");
                return None;
            }
        };
        let issued = session.iat;
        let identity = session.identity();
        if self.revoked.session_ended(&session::token_id(raw))
            || self.revoked.voids(&identity, issued)
        {
            tracing::debug!("ignoring a session that was ended");
            return None;
        }
        Some(identity)
    }

    /// End the session `headers` carry, wherever its cookie was copied to.
    /// Blocking.
    fn end_session(&self, headers: &HeaderMap) -> anyhow::Result<()> {
        let now = session::now_secs();
        let Some(raw) = cookie::get(headers, cookie::SESSION) else {
            return Ok(());
        };
        match session::open(&self.key, raw, now) {
            Ok(open) => self
                .revoked
                .end_session(session::token_id(raw), open.exp, now),
            Err(_) => Ok(()),
        }
    }

    /// End everything `who` holds — sessions, and what clients were granted —
    /// issued up to now, which is answered. Blocking.
    pub fn revoke(&self, who: Who) -> anyhow::Result<u64> {
        let now = session::now_secs();
        self.revoked.revoke(who, now)?;
        Ok(now)
    }

    /// A key for another purpose named by `label`, drawn from the session
    /// key ([`session::Key::derive`]): the same on every gateway of the
    /// estate, and changed when the session key is.
    pub fn derived_key(&self, label: &str) -> [u8; 32] {
        self.key.derive(label)
    }

    /// Is this deployment reached over https?
    ///
    /// Read from the provider's `redirect_uri`, which is the one place the
    /// public scheme is written down. It sets the cookie `Secure` flag, and it
    /// is what the proxy reports as `X-Forwarded-Proto` — the two must agree, so
    /// they come from the same field rather than from two guesses.
    pub fn is_secure(&self) -> bool {
        self.secure
    }

    pub fn router(self: Arc<Self>) -> Router {
        Router::new()
            .route("/auth/login", get(login))
            .route("/auth/callback", get(callback))
            .route("/auth/logout", post(logout).get(logout))
            .route("/auth/me", get(me))
            .with_state(self.clone())
            // The MCP authorization server signs in through the same session.
            .merge(self.mcp_router())
    }
}

/// A 303 that sets cookies, appending each one.
///
/// Built by hand because `[(SET_COOKIE, a), (SET_COOKIE, b)]` **replaces**
/// rather than appends — the second cookie silently discards the first, and the
/// callback sets two. The symptom is a sign-in that redirects correctly and
/// leaves the browser with no session.
fn see_other(location: &str, cookies: &[String]) -> Response {
    let mut b = Response::builder()
        .status(StatusCode::SEE_OTHER)
        .header(header::LOCATION, location);
    for c in cookies {
        b = b.header(header::SET_COOKIE, c);
    }
    match b.body(axum::body::Body::empty()) {
        Ok(r) => r,
        // **Never a panic.** `location` reaches here from a query parameter, and
        // `Response::builder` refuses a header value holding a control byte —
        // so an `.expect` here is an unauthenticated `GET /auth/login?next=/%0A`
        // away from killing the connection task, on a service with no
        // catch-panic layer. `safe_next` rejects those bytes before this point;
        // this is the second lock on that door, because the cost of being wrong
        // once is the whole request.
        Err(e) => {
            tracing::error!(error = %e, "refusing to build a redirect");
            problem(
                StatusCode::INTERNAL_SERVER_ERROR,
                "bad_redirect",
                "that destination cannot be turned into a redirect",
            )
        }
    }
}

fn trim(mut bytes: Vec<u8>) -> Vec<u8> {
    // A secret file almost always ends with the newline an editor added, and a
    // key that differs by one byte between two machines is a miserable bug.
    while matches!(bytes.last(), Some(b'\n' | b'\r' | b' ' | b'\t')) {
        bytes.pop();
    }
    bytes
}

#[derive(Deserialize)]
struct LoginQuery {
    #[serde(default)]
    next: Option<String>,
}

/// The estate a request signs in on, by the host it arrived on, and whether
/// its cookies are `Secure` — read from that estate's own callback.
fn estate(auth: &Auth, headers: &HeaderMap) -> (CookieDomain, bool) {
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    let domain = auth.cfg.domain_for(host);
    let secure = domain.redirect_uri.starts_with("https://");
    (domain, secure)
}

async fn login(
    State(auth): State<Arc<Auth>>,
    headers: HeaderMap,
    Query(q): Query<LoginQuery>,
) -> Response {
    let (domain, secure) = estate(&auth, &headers);
    let next = q.next.unwrap_or_else(|| "/".into());
    if !oidc::safe_next(&next, &domain.cookie_domain) {
        return problem(
            StatusCode::BAD_REQUEST,
            "bad_redirect",
            "that `next` is not somewhere this can send you after sign-in",
        );
    }

    let start = oidc::start(
        &auth.cfg.google,
        &domain.redirect_uri,
        &next,
        PENDING_TTL_SECS,
    );
    let sealed = oidc::seal(&auth.key, &start.pending);
    let jar = cookie::set(
        cookie::PENDING,
        &sealed,
        &domain.cookie_domain,
        PENDING_TTL_SECS as i64,
        secure,
    );

    see_other(&start.redirect_to, &[jar])
}

#[derive(Deserialize)]
struct CallbackQuery {
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    state: Option<String>,
    /// The provider says why it refused — usually the user pressed cancel.
    #[serde(default)]
    error: Option<String>,
}

async fn callback(
    State(auth): State<Arc<Auth>>,
    headers: HeaderMap,
    Query(q): Query<CallbackQuery>,
) -> Response {
    let (domain, secure) = estate(&auth, &headers);
    let drop_pending = cookie::clear(cookie::PENDING, &domain.cookie_domain, secure);

    if let Some(err) = q.error {
        // Cancelling is not a failure; put them back where they started.
        tracing::info!(error = %err, "sign-in was declined at the provider");
        return see_other("/", &[drop_pending]);
    }

    let Some(raw) = cookie::get(&headers, cookie::PENDING) else {
        return problem(
            StatusCode::BAD_REQUEST,
            "no_pending_signin",
            "no sign-in is in progress — it may have taken too long. Start again.",
        );
    };
    let pending = match oidc::unseal(&auth.key, raw) {
        Ok(p) => p,
        Err(e) => {
            return problem(
                StatusCode::BAD_REQUEST,
                "bad_pending_signin",
                &e.to_string(),
            )
        }
    };

    // The CSRF check. Without it, an attacker's code can be redeemed into the
    // victim's browser, signing them into the attacker's account.
    if q.state.as_deref() != Some(pending.state.as_str()) {
        return problem(
            StatusCode::BAD_REQUEST,
            "state_mismatch",
            "this sign-in did not start here",
        );
    }
    let Some(code) = q.code else {
        return problem(
            StatusCode::BAD_REQUEST,
            "no_code",
            "the provider returned no authorization code",
        );
    };

    let claims = match oidc::exchange(
        &auth.http,
        &auth.cfg.google,
        &auth.client_secret,
        &code,
        &pending.verifier,
        &pending.redirect_uri,
    )
    .await
    {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(error = %e, "token exchange failed");
            return problem(
                StatusCode::BAD_GATEWAY,
                "exchange_failed",
                "the sign-in provider would not complete the exchange",
            );
        }
    };

    // Replay protection: the id_token must be the one minted for this attempt.
    //
    // Compared unconditionally. Skipping the check when the token carries *no*
    // nonce inverts it — an id_token with the field absent would be the one
    // shape that sails past, which is precisely the shape a replayed or
    // substituted token has. We put a nonce in every authorisation request, so
    // a response without one is never legitimate and there is nothing to be
    // lenient about.
    if claims.nonce != pending.nonce {
        return problem(
            StatusCode::BAD_REQUEST,
            "nonce_mismatch",
            "this sign-in response belongs to a different attempt",
        );
    }

    let ttl = auth.cfg.session_ttl_hours * 3600;
    let identity = Identity {
        // The issuer that minted this subject. Half of the account key — see
        // `Identity::provider`. One provider is configured today, so this is a
        // constant; it is carried rather than assumed so that adding a second
        // is a configuration change and not a collision.
        provider: "google".to_string(),
        sub: claims.sub,
        email: claims.email,
        name: claims.name,
        picture: claims.picture,
        exp: session::now_secs() + ttl,
    };
    let token = session::sign(
        &auth.key,
        &Session::issue(&identity, session::now_secs(), oidc::random_token()),
    );
    let jar = cookie::set(
        cookie::SESSION,
        &token,
        &domain.cookie_domain,
        ttl as i64,
        secure,
    );

    tracing::info!(
        sub = %identity.sub,
        email = %identity.email,
        role = %auth.roles.of(Some(&identity)),
        "signed in"
    );
    see_other(&pending.next, &[jar, drop_pending])
}

async fn logout(
    State(auth): State<Arc<Auth>>,
    headers: HeaderMap,
    Query(q): Query<LoginQuery>,
) -> Response {
    let (domain, secure) = estate(&auth, &headers);
    let ending = auth.clone();
    let ended = tokio::task::spawn_blocking(move || ending.end_session(&headers)).await;
    // The browser forgets the session either way; a copy of it held elsewhere
    // works on until it expires, which is worth an error.
    match ended {
        Ok(Ok(())) => {}
        Ok(Err(e)) => tracing::error!("a session signed out could not be ended: {e:#}"),
        Err(e) => tracing::error!("a session signed out could not be ended: {e}"),
    }
    let jar = cookie::clear(cookie::SESSION, &domain.cookie_domain, secure);
    let next = q
        .next
        .filter(|n| oidc::safe_next(n, &domain.cookie_domain))
        .unwrap_or_else(|| "/".into());
    see_other(&next, &[jar])
}

async fn me(State(auth): State<Arc<Auth>>, headers: HeaderMap) -> Response {
    match auth.identity(&headers) {
        Some(id) => Json(json!({
            "authenticated": true,
            "sub": id.sub,
            "email": id.email,
            "name": id.name,
            "picture": id.picture,
            "expires_at": id.exp,
            "role": auth.roles.of(Some(&id)),
        }))
        .into_response(),
        None => Json(json!({ "authenticated": false })).into_response(),
    }
}

/// Sign-in errors answer in the same shape as every other API error, so a
/// client needs no special case for them.
fn problem(status: StatusCode, code: &str, detail: &str) -> Response {
    (
        status,
        Json(json!({ "error": code, "detail": detail, "field": null })),
    )
        .into_response()
}

/// What `/auth/me` says when no `auth:` block is configured — a distinct state
/// from "not signed in", because the UI should hide the button rather than
/// offer one that cannot work.
pub fn unconfigured_router() -> Router {
    Router::new().route(
        "/auth/me",
        get(|| async { Json(json!({ "authenticated": false, "configured": false })) }),
    )
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use axum::body::to_bytes;
    use axum::http::HeaderValue;
    use serde_json::Value;

    use super::mcp::grants::{self, Grant, Kind};
    use super::*;

    /// An `Auth` over secrets in `dir`, with `roles`.
    fn auth(dir: &Path, roles: &str) -> Auth {
        fs::write(dir.join("session.key"), [7u8; 48]).unwrap();
        fs::write(dir.join("client.secret"), "s3cret\n").unwrap();
        let cfg: AuthConfig = serde_yaml::from_str(&format!(
            "cookie_domain: .tokera.com\n\
             session_secret_file: '{}'\n\
             google:\n  client_id: c\n  client_secret_file: '{}'\n  \
             redirect_uri: https://tokera.com/auth/callback\n",
            dir.join("session.key").display(),
            dir.join("client.secret").display()
        ))
        .unwrap();
        Auth::new(cfg, serde_yaml::from_str(roles).unwrap()).unwrap()
    }

    fn person(email: &str) -> Identity {
        Identity {
            provider: "google".into(),
            sub: format!("sub-{email}"),
            email: email.into(),
            name: "N".into(),
            picture: String::new(),
            exp: session::now_secs() + 600,
        }
    }

    fn cookie_of(token: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::COOKIE,
            HeaderValue::from_str(&format!("{}={token}", cookie::SESSION)).unwrap(),
        );
        headers
    }

    /// **A session signed before sessions said when they were issued is still
    /// a session**: the claims alone, in the bytes such a cookie holds. The
    /// first revocation of its person ends it.
    #[test]
    fn a_session_that_says_no_time_is_read_until_it_is_revoked() {
        let dir = tempfile::tempdir().unwrap();
        let auth = auth(dir.path(), "people: []\n");
        let bare = person("a@x.com");
        let headers = cookie_of(&session::sign(&auth.key, &bare));
        assert_eq!(auth.identity(&headers), Some(bare));
        auth.revoke(Who::Email {
            email: "a@x.com".into(),
        })
        .unwrap();
        assert_eq!(auth.identity(&headers), None);
    }

    /// **Signing out ends that session, not the cookie alone**: a copy of it
    /// is nobody, the person's other browser is still signed in, and both hold
    /// across a restart.
    #[tokio::test]
    async fn signing_out_ends_the_session_and_no_other() {
        let dir = tempfile::tempdir().unwrap();
        let here = Arc::new(auth(dir.path(), "people: []\n"));
        let one = |id: &str| {
            let session = Session::issue(&person("a@x.com"), 1, id.into());
            cookie_of(&session::sign(&here.key, &session))
        };
        let (laptop, phone) = (one("laptop"), one("phone"));
        let out = logout(
            State(here.clone()),
            laptop.clone(),
            Query(LoginQuery { next: None }),
        )
        .await;
        assert_eq!(out.status(), StatusCode::SEE_OTHER);
        let restarted = auth(dir.path(), "people: []\n");
        for auth in [here.as_ref(), &restarted] {
            assert_eq!(auth.identity(&laptop), None);
            assert!(auth.identity(&phone).is_some());
        }
    }

    /// **An admin's revocation ends a person's sessions and their clients'
    /// tokens**, and what they sign in to after it holds.
    #[test]
    fn a_revocation_ends_sessions_and_grants() {
        let dir = tempfile::tempdir().unwrap();
        let auth = auth(dir.path(), "people: []\n");
        let now = session::now_secs();
        let bearing = |iat: u64| {
            let grant = Grant {
                client_id: "https://client.example/doc".into(),
                redirect_uri: "https://client.example/cb".into(),
                resource: "https://code.tokera.com/mcp".into(),
                provider: "google".into(),
                sub: "sub-a@x.com".into(),
                email: "a@x.com".into(),
                name: String::new(),
                scopes: Vec::new(),
            };
            let token = grants::seal(&auth.key, Kind::McpAccess, iat, 3600, &grant);
            let mut headers = HeaderMap::new();
            headers.insert(header::HOST, HeaderValue::from_static("code.tokera.com"));
            headers.insert(
                header::AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
            );
            headers
        };
        let session = |iat: u64| {
            let s = Session::issue(&person("a@x.com"), iat, "s".into());
            cookie_of(&session::sign(&auth.key, &s))
        };
        let held = bearing(now - 5);
        assert!(auth.mcp_identity(&held, "/mcp").is_some());
        assert!(auth.mcp_delegated(&held).is_some());
        let at = auth
            .revoke(Who::Account {
                provider: "google".into(),
                sub: "sub-a@x.com".into(),
            })
            .unwrap();
        assert!(auth.identity(&session(now - 5)).is_none());
        assert!(auth.mcp_identity(&held, "/mcp").is_none());
        assert!(auth.mcp_delegated(&held).is_none());
        assert!(auth.identity(&session(at + 1)).is_some());
        assert!(auth.mcp_identity(&bearing(at + 1), "/mcp").is_some());
    }

    /// `/auth/me` for a browser signed in as `email`.
    async fn me_as(auth: Arc<Auth>, email: &str) -> Value {
        let token = session::sign(&auth.key, &person(email));
        let mut headers = HeaderMap::new();
        headers.insert(
            header::COOKIE,
            HeaderValue::from_str(&format!("{}={token}", cookie::SESSION)).unwrap(),
        );
        let res = me(State(auth), headers).await;
        serde_json::from_slice(&to_bytes(res.into_body(), 1 << 16).await.unwrap()).unwrap()
    }

    /// **A bearer token for a site's API is read on that site's `/api`
    /// alone**, and says the scopes it holds that the site still names. It is
    /// nobody on another path, on another site, or as a `/mcp` token; and a
    /// `/mcp` token is nobody on an API.
    #[test]
    fn an_api_token_is_read_on_its_sites_api_alone() {
        let dir = tempfile::tempdir().unwrap();
        let mut auth = auth(dir.path(), "people:\n  - { email: a@x.com, role: admin }\n");
        auth.api_sites = vec![ApiSite {
            hosts: vec!["battlecities.net".into()],
            scopes: vec!["read".into(), "play".into()],
        }];
        let grant = |resource: &str, scopes: &[&str]| Grant {
            client_id: "https://client.example/doc".into(),
            redirect_uri: "https://client.example/cb".into(),
            resource: resource.into(),
            provider: "google".into(),
            sub: "p1".into(),
            email: "p@x.com".into(),
            name: String::new(),
            scopes: scopes.iter().map(|s| s.to_string()).collect(),
        };
        let asking = |host: &str, grant: &Grant| {
            let now = session::now_secs();
            let token = grants::seal(&auth.key, Kind::McpAccess, now, 600, grant);
            let mut headers = HeaderMap::new();
            headers.insert(header::HOST, HeaderValue::from_str(host).unwrap());
            headers.insert(
                header::AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
            );
            headers
        };
        // `admin` was granted and the site no longer names it: not held.
        let game = grant("https://battlecities.net/api", &["play", "admin", "read"]);
        let on_game = asking("battlecities.net", &game);
        let (who, scope) = auth.api_grant(&on_game, "/api/v1/me").unwrap();
        assert_eq!((who.sub.as_str(), scope.as_str()), ("p1", "play read"));
        assert!(auth.api_grant(&on_game, "/api").is_some());
        assert!(auth.api_grant(&on_game, "/apiary").is_none());
        assert!(auth.api_grant(&on_game, "/").is_none());
        assert!(auth.mcp_identity(&on_game, "/mcp").is_none());
        assert!(auth.mcp_delegated(&on_game).is_none());
        // On a site that names no scopes, the token is nobody.
        let elsewhere = asking("tokera.com", &game);
        assert!(auth.api_grant(&elsewhere, "/api/v1/me").is_none());
        // A `/mcp` token is nobody on the game's API.
        let mcp = grant("https://battlecities.net/mcp", &[]);
        let with_mcp = asking("battlecities.net", &mcp);
        assert!(auth.api_grant(&with_mcp, "/api/v1/me").is_none());
        // The site's document names the resource and its scopes.
        let api = auth.api(&on_game).unwrap();
        assert_eq!(api.resource, "https://battlecities.net/api");
        assert_eq!(api.scopes, ["read", "play"]);
        assert!(auth.api(&elsewhere).is_none());
    }

    /// **`/auth/me` names the caller's role**, so a page offers an admin's
    /// links — the gateway's cluster page — to an admin and to nobody else.
    #[tokio::test]
    async fn me_names_the_role() {
        let dir = tempfile::tempdir().unwrap();
        let auth = Arc::new(auth(
            dir.path(),
            "people:\n\
             \x20 - { email: a@x.com, role: admin }\n\
             \x20 - { email: c@x.com, role: creator }\n\
             \x20 - { email: u@x.com, role: user }\n",
        ));
        assert_eq!(me_as(auth.clone(), "a@x.com").await["role"], "admin");
        assert_eq!(me_as(auth.clone(), "c@x.com").await["role"], "creator");
        assert_eq!(me_as(auth.clone(), "u@x.com").await["role"], "user");
        assert_eq!(me_as(auth.clone(), "g@x.com").await["role"], "guest");
        let anon = me(State(auth), HeaderMap::new()).await;
        let anon: Value =
            serde_json::from_slice(&to_bytes(anon.into_body(), 1 << 16).await.unwrap()).unwrap();
        assert_eq!(anon, json!({ "authenticated": false }));
    }

    /// **Each estate signs in on its own domain**: a login on yenbot.com.au
    /// returns to its own callback and sets its cookie there; one on any other
    /// host is tokera.com's.
    #[tokio::test]
    async fn each_estate_signs_in_on_its_own_domain() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("session.key"), [7u8; 48]).unwrap();
        fs::write(dir.path().join("client.secret"), "s3cret\n").unwrap();
        let cfg: AuthConfig = serde_yaml::from_str(&format!(
            "cookie_domain: .tokera.com\n\
             session_secret_file: '{}'\n\
             google:\n  client_id: c\n  client_secret_file: '{}'\n  \
             redirect_uri: https://tokera.com/auth/callback\n\
             domains:\n  - {{cookie_domain: .yenbot.com.au, redirect_uri: https://yenbot.com.au/auth/callback}}\n",
            dir.path().join("session.key").display(),
            dir.path().join("client.secret").display()
        ))
        .unwrap();
        let auth = Arc::new(Auth::new(cfg, Roles::default()).unwrap());
        let on = |host: &'static str, next: &'static str| {
            let mut headers = HeaderMap::new();
            headers.insert(header::HOST, HeaderValue::from_static(host));
            let q = LoginQuery {
                next: Some(next.into()),
            };
            login(State(auth.clone()), headers, Query(q))
        };

        let yen = on("yenbot.com.au", "https://yenbot.com.au/a/recipes/").await;
        assert_eq!(yen.status(), StatusCode::SEE_OTHER);
        let to = yen.headers()[header::LOCATION].to_str().unwrap();
        assert!(
            to.contains("redirect_uri=https%3A%2F%2Fyenbot.com.au%2Fauth%2Fcallback"),
            "{to}"
        );
        let jar = yen.headers()[header::SET_COOKIE].to_str().unwrap();
        assert!(jar.contains("Domain=.yenbot.com.au"), "{jar}");

        let tokera = on("bot.tokera.com", "/").await;
        let jar = tokera.headers()[header::SET_COOKIE].to_str().unwrap();
        assert!(jar.contains("Domain=.tokera.com"), "{jar}");

        let away = on("yenbot.com.au", "https://tokera.com/").await;
        assert_eq!(
            away.status(),
            StatusCode::BAD_REQUEST,
            "a sign-in stays on the estate it started on"
        );
    }

    #[test]
    fn a_trailing_newline_in_a_secret_file_is_not_part_of_the_secret() {
        assert_eq!(trim(b"abc\n".to_vec()), b"abc");
        assert_eq!(trim(b"abc\r\n".to_vec()), b"abc");
        assert_eq!(trim(b"abc".to_vec()), b"abc");
    }
}
