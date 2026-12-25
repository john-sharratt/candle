//! The OpenID Connect authorization-code exchange, with PKCE.
//!
//! Two notes on what is *not* here.
//!
//! **No JWKS fetch, no RSA verification.** The `id_token` is read from the
//! token endpoint's response over a TLS connection this process opened to the
//! configured host, using a client secret only this process holds. OIDC Core
//! §3.1.3.7 says a token obtained that way may be used without validating its
//! signature, and every alternative means shipping a JWKS cache, a key-rotation
//! story and an RSA implementation to re-derive a fact TLS already established.
//!
//! **No server-side state between the two requests.** The `state`, `nonce` and
//! PKCE verifier live in a short-lived signed cookie, so a redirect that comes
//! back to a different process in a restarted gateway still completes.

use serde::{Deserialize, Serialize};

use super::session::{self, Key};
use crate::config::Provider;

/// What the login redirect stashes for the callback to check.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Pending {
    pub state: String,
    pub nonce: String,
    pub verifier: String,
    /// Where to send the browser afterwards. Validated against the cookie
    /// domain before use — an unchecked `next` is an open redirect.
    pub next: String,
    /// The callback this sign-in asked the provider to return to — the
    /// estate's it started on. The exchange must name the same one.
    pub redirect_uri: String,
    pub exp: u64,
}

/// Claims we read out of the `id_token`. Everything else Google sends is
/// ignored rather than modelled: fields we do not use cannot go stale.
#[derive(Debug, Clone, Deserialize)]
pub struct Claims {
    pub sub: String,
    #[serde(default)]
    pub email: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub picture: String,
    #[serde(default)]
    pub nonce: String,
    /// Whether the provider has verified `email`. Roles are granted by email,
    /// so an address the provider will not vouch for names nobody.
    #[serde(default)]
    pub email_verified: Option<bool>,
    /// Who the token was issued to: a string or a list of them.
    #[serde(default)]
    pub aud: serde_json::Value,
    /// Who issued it.
    #[serde(default)]
    pub iss: String,
    /// When it expires, in unix seconds.
    #[serde(default)]
    pub exp: u64,
}

/// Whether `c`, read at `now`, is a sign-in `p` may give: issued by the
/// provider to this client, still current, and with any email it carries
/// vouched for — said to be verified, not merely not said to be unverified.
pub fn check_claims(c: &Claims, p: &Provider, now: u64) -> anyhow::Result<()> {
    let client_id = p.client_id.as_str();
    let ours = match &c.aud {
        serde_json::Value::String(a) => a == client_id,
        serde_json::Value::Array(list) => list.iter().any(|a| a.as_str() == Some(client_id)),
        _ => false,
    };
    if !ours {
        anyhow::bail!("the id_token was not issued to this client");
    }
    if !p.issuers.contains(&c.iss) {
        anyhow::bail!("the id_token was issued by `{}`", c.iss);
    }
    if now >= c.exp {
        anyhow::bail!("the id_token has expired");
    }
    if !c.email.is_empty() && c.email_verified != Some(true) {
        anyhow::bail!("the provider has not verified this account's email");
    }
    Ok(())
}

pub struct Start {
    pub redirect_to: String,
    pub pending: Pending,
}

/// Build the provider redirect, returning to `redirect_uri`, and the state that
/// has to survive until the callback.
pub fn start(p: &Provider, redirect_uri: &str, next: &str, ttl_secs: u64) -> Start {
    let state = random_token();
    let nonce = random_token();
    let verifier = random_token();
    let challenge = pkce_challenge(&verifier);

    let redirect_to = format!(
        "{}?{}",
        p.auth_endpoint,
        query(&[
            ("client_id", &p.client_id),
            ("redirect_uri", redirect_uri),
            ("response_type", "code"),
            ("scope", "openid email profile"),
            ("state", &state),
            ("nonce", &nonce),
            ("code_challenge", &challenge),
            ("code_challenge_method", "S256"),
            // Without this a returning user is bounced straight back with no
            // way to pick a different account, which reads as a broken button.
            ("prompt", "select_account"),
        ])
    );

    Start {
        redirect_to,
        pending: Pending {
            state,
            nonce,
            verifier,
            next: next.to_string(),
            redirect_uri: redirect_uri.to_string(),
            exp: session::now_secs() + ttl_secs,
        },
    }
}

#[derive(Debug, Deserialize)]
struct TokenResponse {
    id_token: String,
}

/// Exchange the code for an `id_token` and read its claims. `redirect_uri` is
/// the one the sign-in started with ([`Pending::redirect_uri`]).
pub async fn exchange(
    http: &reqwest::Client,
    p: &Provider,
    secret: &str,
    code: &str,
    verifier: &str,
    redirect_uri: &str,
) -> anyhow::Result<Claims> {
    let res = http
        .post(&p.token_endpoint)
        .form(&[
            ("code", code),
            ("client_id", p.client_id.as_str()),
            ("client_secret", secret),
            ("redirect_uri", redirect_uri),
            ("grant_type", "authorization_code"),
            ("code_verifier", verifier),
        ])
        .send()
        .await?;

    let status = res.status();
    let body = res.text().await?;
    if !status.is_success() {
        // The provider's own message is the only useful diagnostic here —
        // `redirect_uri_mismatch` and `invalid_client` are configuration
        // mistakes that are otherwise invisible.
        anyhow::bail!("token endpoint returned {status}: {body}");
    }

    // The body is not repeated in the error: a success that does not parse may
    // still carry the tokens, and the error is logged.
    let token: TokenResponse =
        serde_json::from_str(&body).map_err(|e| anyhow::anyhow!("token response: {e}"))?;
    let claims = claims_of(&token.id_token)?;
    check_claims(&claims, p, session::now_secs())?;
    Ok(claims)
}

/// Decode a JWT's payload. See the module note: the signature is not checked
/// because TLS to the token endpoint already established provenance.
pub fn claims_of(id_token: &str) -> anyhow::Result<Claims> {
    use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
    use base64::Engine;

    let mut parts = id_token.split('.');
    let (_header, payload) = (
        parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("id_token is empty"))?,
        parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("id_token has no payload segment"))?,
    );
    let json = B64.decode(payload)?;
    Ok(serde_json::from_slice(&json)?)
}

/// The PKCE `S256` challenge of `verifier`: `base64url(sha256(verifier))`, no
/// padding (RFC 7636 §4.2).
pub fn pkce_challenge(verifier: &str) -> String {
    use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
    use base64::Engine;
    use sha2::{Digest, Sha256};

    B64.encode(Sha256::digest(verifier.as_bytes()))
}

/// 256 bits from the OS. `state`, `nonce` and the PKCE verifier are all
/// unguessability, so none of them may come from a seeded generator.
pub fn random_token() -> String {
    use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
    use base64::Engine;
    use rand::TryRngCore;

    let mut bytes = [0u8; 32];
    // Straight from the OS, and a hard failure if it will not answer — a
    // predictable `state` or PKCE verifier defeats the whole exchange, so
    // there is no degraded mode worth having here.
    rand::rngs::OsRng
        .try_fill_bytes(&mut bytes)
        .expect("the OS must provide entropy");
    B64.encode(bytes)
}

fn query(pairs: &[(&str, &str)]) -> String {
    pairs
        .iter()
        .map(|(k, v)| format!("{}={}", urlencode(k), urlencode(v)))
        .collect::<Vec<_>>()
        .join("&")
}

/// Percent-encoding for a query value: everything outside the unreserved set,
/// which is stricter than necessary and therefore never wrong.
pub fn urlencode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Is `next` somewhere we are willing to send a browser after sign-in?
///
/// Only this estate. An unchecked `next` turns the login endpoint into an open
/// redirect, which is how a phishing link gets to wear the real domain.
///
/// # What a browser reads is not what a naive split reads
///
/// Every rejection below is a case where the obvious parse and the browser's
/// parse disagree, and the browser's is the one that matters:
///
/// - **Userinfo.** In `https://tokera.com:@evil.com/`, the authority's host is
///   `evil.com` and `tokera.com:` is a username. Taking the text before the last
///   `:` as the host reads it as `tokera.com` and waves it through, while the
///   browser goes to the attacker. `https://a.tokera.com:80@evil.com/` is the
///   same trick wearing a plausible port.
/// - **Backslash.** WHATWG has the URL parser normalise `\` to `/` for special
///   schemes, so `Location: /\evil.com` resolves as `//evil.com` — protocol
///   relative, and off this estate — while `starts_with("//")` never sees it.
/// - **Control bytes.** A `\r` or `\n` is header injection, and `HeaderValue`
///   refuses to hold one, so it is also the reachable panic in [`see_other`].
///
/// So each is refused outright rather than parsed around. `next` is a path or a
/// URL on this estate; none of these appear in either.
///
/// [`see_other`]: crate::auth::see_other
pub fn safe_next(next: &str, cookie_domain: &str) -> bool {
    if next.is_empty() {
        return false;
    }
    // Refused before any structural test, because each one defeats the tests
    // themselves rather than merely being unwanted.
    if next
        .bytes()
        .any(|b| b < 0x20 || b == 0x7f || b == b'\\' || !b.is_ascii())
    {
        return false;
    }

    if next.starts_with('/') && !next.starts_with("//") {
        return true; // same-origin path
    }
    let Some(rest) = next
        .strip_prefix("https://")
        .or_else(|| next.strip_prefix("http://"))
    else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    // Credentials are never something we would send a browser to, and their
    // presence is the whole of the trick above — so this is a refusal, not an
    // instruction to look after the `@`.
    if authority.contains('@') {
        return false;
    }
    // Now the last `:` really is the port separator: nothing else in an
    // authority may carry one, IPv6 literals excepted, and those are bracketed
    // and cannot match the domain suffix below anyway.
    let host = authority
        .rsplit_once(':')
        .map(|(h, _)| h)
        .unwrap_or(authority)
        .to_ascii_lowercase();
    if host.is_empty() {
        return false;
    }

    let apex = cookie_domain.trim_start_matches('.').to_ascii_lowercase();
    host == apex || host.ends_with(&format!(".{apex}"))
}

/// What the key that signs a sign-in under way is named, drawn from the
/// session key.
const PENDING_KEY: &str = "oidc pending";

/// The signed cookie value carrying [`Pending`] between the two requests.
pub fn seal(key: &Key, pending: &Pending) -> String {
    session::sign(&key.purposed(PENDING_KEY), pending)
}

pub fn unseal(key: &Key, token: &str) -> anyhow::Result<Pending> {
    let p: Pending =
        session::verify(&key.purposed(PENDING_KEY), token).map_err(|e| anyhow::anyhow!("{e}"))?;
    if session::now_secs() >= p.exp {
        anyhow::bail!("sign-in took too long — start again");
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provider() -> Provider {
        Provider {
            client_id: "cid".into(),
            client_secret_file: "unused".into(),
            redirect_uri: "https://tokera.com/auth/callback".into(),
            auth_endpoint: "https://accounts.google.com/o/oauth2/v2/auth".into(),
            token_endpoint: "https://oauth2.googleapis.com/token".into(),
            issuers: vec![
                "https://accounts.google.com".into(),
                "accounts.google.com".into(),
            ],
        }
    }

    /// **A sign-in under way is signed with a key of its own**: it opens as
    /// one, and the session key does not open it.
    #[test]
    fn a_pending_sign_in_has_its_own_key() {
        let key = Key::new(vec![7u8; 48]).unwrap();
        let pending = start(&provider(), "https://tokera.com/auth/callback", "/", 600).pending;
        let sealed = seal(&key, &pending);
        assert_eq!(unseal(&key, &sealed).unwrap(), pending);
        assert_eq!(
            session::verify::<Pending>(&key, &sealed),
            Err(session::Invalid::BadSignature)
        );
    }

    #[test]
    fn the_redirect_carries_everything_the_provider_needs() {
        let s = start(&provider(), "https://tokera.com/auth/callback", "/", 600);
        for expect in [
            "client_id=cid",
            "response_type=code",
            "code_challenge_method=S256",
            "scope=openid%20email%20profile",
            "redirect_uri=https%3A%2F%2Ftokera.com%2Fauth%2Fcallback",
        ] {
            assert!(
                s.redirect_to.contains(expect),
                "missing {expect} in {}",
                s.redirect_to
            );
        }
        assert!(s
            .redirect_to
            .contains(&format!("state={}", urlencode(&s.pending.state))));
    }

    /// **A sign-in started on another estate returns to that estate's
    /// callback**, and remembers it for the exchange.
    #[test]
    fn a_sign_in_returns_to_the_callback_of_the_estate_it_started_on() {
        let s = start(&provider(), "https://yenbot.com.au/auth/callback", "/", 600);
        assert!(s
            .redirect_to
            .contains("redirect_uri=https%3A%2F%2Fyenbot.com.au%2Fauth%2Fcallback"));
        assert_eq!(
            s.pending.redirect_uri,
            "https://yenbot.com.au/auth/callback"
        );
    }

    #[test]
    fn every_start_is_unguessable_and_different() {
        let cb = "https://tokera.com/auth/callback";
        let a = start(&provider(), cb, "/", 600).pending;
        let b = start(&provider(), cb, "/", 600).pending;
        assert_ne!(a.state, b.state);
        assert_ne!(a.nonce, b.nonce);
        assert_ne!(a.verifier, b.verifier);
        assert!(a.state.len() >= 43, "256 bits base64url is 43 chars");
    }

    #[test]
    fn the_pkce_challenge_is_the_sha256_of_the_verifier() {
        // RFC 7636 A.1's test vector, so this is checked against the spec
        // rather than against itself.
        assert_eq!(
            pkce_challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }

    #[test]
    fn next_is_confined_to_the_estate() {
        let d = ".tokera.com";
        assert!(safe_next("/papers", d));
        assert!(safe_next("https://tokera.com/x", d));
        assert!(safe_next("https://bot.tokera.com/", d));
        assert!(safe_next("https://code.tokera.com:8443/s/1", d));

        // Carrying a fragment, which is what a console whose router lives in the
        // hash actually sends. It must be absolute — the provider returns the
        // browser to one registered host for the whole estate, so a relative
        // `next` would resolve there and land the visitor on a different site
        // than the one they signed in from.
        assert!(safe_next("https://bot.tokera.com/#/welcome", d));
        assert!(safe_next("https://bot.tokera.com#/npc/7/beliefs", d));
        assert!(safe_next("https://bot.tokera.com/?x=1#/worlds", d));
        // And the fragment is no way round the host check.
        assert!(!safe_next("https://evil.com/#/welcome", d));
        assert!(!safe_next("https://evil.com#.tokera.com", d));

        // The ones that matter.
        assert!(!safe_next("https://evil.com/", d));
        assert!(!safe_next("//evil.com/", d));
        assert!(!safe_next("https://tokera.com.evil.com/", d));
        assert!(!safe_next("https://nottokera.com/", d));
        assert!(!safe_next("javascript:alert(1)", d));
    }

    /// The three ways a browser's URL parse disagrees with a naive one.
    ///
    /// Each of these was accepted at some point, and each is a working open
    /// redirect off `/auth/login` — a phishing link that wears this domain all
    /// the way through a real sign-in and lands the user elsewhere.
    #[test]
    fn next_rejects_authorities_the_browser_reads_differently() {
        let d = ".tokera.com";

        // Userinfo: the host is `evil.com`; `tokera.com:` is a username.
        assert!(!safe_next("https://tokera.com:@evil.com/", d));
        assert!(!safe_next("https://a.tokera.com:80@evil.com/", d));
        assert!(!safe_next("https://tokera.com@evil.com/", d));
        // ...including when the bait is in the path, where it reads best.
        assert!(!safe_next("https://tokera.com:@evil.com/auth/login", d));

        // Backslash: normalised to `/`, so this is protocol-relative.
        assert!(!safe_next("/\\evil.com", d));
        assert!(!safe_next("/\\/evil.com", d));
        assert!(!safe_next("https://tokera.com\\@evil.com/", d));

        // Control bytes: header injection, and the panic in `see_other`.
        assert!(!safe_next("/\n", d));
        assert!(!safe_next("/x\r\nLocation: https://evil.com", d));
        assert!(!safe_next("/\0", d));
        assert!(!safe_next("/\ta", d));

        // Degenerate authorities that used to reduce to an empty host.
        assert!(!safe_next("https://", d));
        assert!(!safe_next("https://:8443/", d));
        assert!(!safe_next("", d));
    }

    #[test]
    fn claims_decode_without_needing_the_signature() {
        // {"sub":"42","email":"a@b.c","name":"A"} — a real id_token shape.
        let payload = "eyJzdWIiOiI0MiIsImVtYWlsIjoiYUBiLmMiLCJuYW1lIjoiQSJ9";
        let c = claims_of(&format!("header.{payload}.signature")).unwrap();
        assert_eq!(c.sub, "42");
        assert_eq!(c.email, "a@b.c");
    }

    fn claims(aud: serde_json::Value, verified: Option<bool>) -> Claims {
        Claims {
            sub: "42".into(),
            email: "a@b.c".into(),
            name: String::new(),
            picture: String::new(),
            nonce: String::new(),
            email_verified: verified,
            aud,
            iss: "https://accounts.google.com".into(),
            exp: 1_000,
        }
    }

    /// Why `c` is no sign-in at 999 seconds, or `Ok`.
    fn checked(c: &Claims) -> Result<(), String> {
        check_claims(c, &provider(), 999).map_err(|e| e.to_string())
    }

    /// A token for another client, or an email the provider does not say it
    /// verified, is no sign-in; ours, with one it did or with none, is.
    #[test]
    fn only_our_audience_and_a_vouched_email_sign_in() {
        use serde_json::json;
        assert_eq!(checked(&claims(json!("cid"), Some(true))), Ok(()));
        assert_eq!(checked(&claims(json!(["x", "cid"]), Some(true))), Ok(()));
        let foreign = Err("the id_token was not issued to this client".to_string());
        assert_eq!(checked(&claims(json!("other"), Some(true))), foreign);
        assert_eq!(
            checked(&claims(serde_json::Value::Null, Some(true))),
            foreign
        );
        let unvouched = Err("the provider has not verified this account's email".to_string());
        assert_eq!(checked(&claims(json!("cid"), Some(false))), unvouched);
        assert_eq!(checked(&claims(json!("cid"), None)), unvouched);
        let mut none = claims(json!("cid"), None);
        none.email.clear();
        assert_eq!(checked(&none), Ok(()));
    }

    /// **A token from another issuer, or past its time, is no sign-in**, and
    /// neither is one that names neither.
    #[test]
    fn only_a_current_token_of_the_providers_signs_in() {
        use serde_json::json;
        let good = claims(json!("cid"), Some(true));
        let bare_host = Claims {
            iss: "accounts.google.com".into(),
            ..good.clone()
        };
        assert_eq!(checked(&bare_host), Ok(()));
        let evil = Claims {
            iss: "https://evil.example".into(),
            ..good.clone()
        };
        assert_eq!(
            checked(&evil),
            Err("the id_token was issued by `https://evil.example`".into())
        );
        let late = check_claims(&good, &provider(), 1_000).map_err(|e| e.to_string());
        assert_eq!(late, Err("the id_token has expired".into()));
        let silent = Claims { exp: 0, ..good };
        assert!(checked(&silent).is_err());
    }

    #[test]
    fn a_malformed_id_token_is_an_error() {
        assert!(claims_of("").is_err());
        assert!(claims_of("only-one-part").is_err());
        assert!(claims_of("a.!!!.c").is_err());
    }
}
