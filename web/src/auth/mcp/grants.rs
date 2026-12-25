//! What the authorization server signs: the consent a page posts back, the
//! code it issues, and the access and refresh tokens a client holds
//! (`docs/claude_zend_gateway.md` §12).
//!
//! **Signed, like the session.** Each is a value signed with a key every peered
//! gateway draws from the session key ([`session::sign`]): a client's tokens
//! with the session key itself, a consent and a code each with one of their own
//! ([`signing`]). Each also carries a `kind` the reader requires, so a code is
//! never accepted as a token, a token never as a code, and a session cookie —
//! which has no `kind` — never as either.
//!
//! **A code and a refresh token are each used once.** A code and the refresh
//! tokens that follow it are one family, and each names its turn in it; the
//! exchange takes the turn (`crate::auth::revoked`), and a token whose turn was
//! taken is refused. A code, and a refresh token that names no family, is the
//! first turn of the family its own id names.

use serde::{de::DeserializeOwned, Deserialize, Serialize};

use super::metadata::{API_PATH, SCOPE};
use crate::auth::session::{self, Identity, Key};

/// How long a consent page may wait for an answer.
pub const CONSENT_TTL_SECS: u64 = 600;
/// How long a code may wait for its exchange.
pub const CODE_TTL_SECS: u64 = 300;
/// How long an access token lasts.
pub const ACCESS_TTL_SECS: u64 = 3600;
/// How long a refresh token lasts.
pub const REFRESH_TTL_SECS: u64 = 30 * 24 * 3600;

/// What a client was granted, once the request was checked and the user said
/// yes: who, for which client and redirect, to which resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grant {
    pub client_id: String,
    pub redirect_uri: String,
    pub resource: String,
    pub provider: String,
    pub sub: String,
    #[serde(default)]
    pub email: String,
    #[serde(default)]
    pub name: String,
    /// The scopes granted, for a token to a site's `/api`
    /// (`docs/battlecities_app.md` §6). A token for `/mcp` names none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<String>,
}

impl Grant {
    /// Whether this grant is for a site's `/api`, not for `/mcp`.
    pub fn is_api(&self) -> bool {
        self.resource.ends_with(API_PATH)
    }

    /// The `scope` a token on this grant is answered with: its scopes,
    /// space-separated, or `/mcp`'s one.
    pub fn scope(&self) -> String {
        match self.is_api() {
            true => self.scopes.join(" "),
            false => SCOPE.to_string(),
        }
    }

    /// Whether `identity` is the person this grant is for: a person is their
    /// provider and subject.
    pub fn is_for(&self, identity: &Identity) -> bool {
        self.provider == identity.provider && self.sub == identity.sub
    }

    /// The identity a token on this grant states downstream, valid until
    /// `exp`.
    pub fn identity(&self, exp: u64) -> Identity {
        Identity {
            provider: self.provider.clone(),
            sub: self.sub.clone(),
            email: self.email.clone(),
            name: self.name.clone(),
            picture: String::new(),
            exp,
        }
    }
}

/// A consent the user has been shown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Consent {
    pub grant: Grant,
    pub challenge: String,
    pub state: Option<String>,
    pub client_name: String,
}

/// A code waiting for its exchange.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Code {
    pub grant: Grant,
    pub challenge: String,
}

/// The kinds a signed grant may be.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    McpConsent,
    McpCode,
    McpAccess,
    McpRefresh,
}

#[derive(Serialize, Deserialize)]
struct Signed<T> {
    kind: Kind,
    exp: u64,
    body: T,
    /// When it was issued; a value that says nothing is older than any
    /// revocation.
    #[serde(default)]
    iat: u64,
    /// The family of a refresh token, and its turn in it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    turn: Option<Turn>,
}

/// One turn of a family of grants: a code's, or a refresh token's.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Turn {
    pub family: String,
    pub turn: u32,
}

impl Turn {
    /// The turn after this one.
    pub fn next(&self) -> Turn {
        Turn {
            family: self.family.clone(),
            turn: self.turn.saturating_add(1),
        }
    }
}

/// A grant as it was opened: what it says, when it was issued, and its turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Opened<T> {
    pub body: T,
    pub iat: u64,
    pub turn: Turn,
}

/// The key a `kind` is signed with. What lives for one sign-in has its own;
/// a client's tokens are signed with the session key, as the session is, and
/// neither is ever read as the other: a session names no `kind`, and refuses a
/// value that does ([`session::Session`]).
fn signing(key: &Key, kind: Kind) -> Key {
    match kind {
        Kind::McpConsent => key.purposed("oauth consent"),
        Kind::McpCode => key.purposed("oauth code"),
        Kind::McpAccess | Kind::McpRefresh => key.clone(),
    }
}

/// Sign `body` as `kind`, issued at `now` and valid for `ttl` seconds.
pub fn seal<T: Serialize>(key: &Key, kind: Kind, now: u64, ttl: u64, body: &T) -> String {
    seal_turn(key, kind, now, ttl, None, body)
}

/// [`seal`], as `turn` of its family.
pub fn seal_turn<T: Serialize>(
    key: &Key,
    kind: Kind,
    now: u64,
    ttl: u64,
    turn: Option<Turn>,
    body: &T,
) -> String {
    let signed = Signed {
        kind,
        exp: now + ttl,
        body,
        iat: now,
        turn,
    };
    session::sign(&signing(key, kind), &signed)
}

/// What `token` says, if it is a `kind` this gateway signed and it has not
/// expired at `now`.
pub fn open<T: DeserializeOwned>(
    key: &Key,
    kind: Kind,
    token: &str,
    now: u64,
) -> Option<Opened<T>> {
    let signed: Signed<T> = session::verify(&signing(key, kind), token).ok()?;
    (signed.kind == kind && now < signed.exp).then(|| Opened {
        body: signed.body,
        iat: signed.iat,
        turn: signed.turn.unwrap_or_else(|| Turn {
            family: session::token_id(token),
            turn: 0,
        }),
    })
}

#[cfg(test)]
pub mod testing {
    use super::*;
    use crate::auth::Roles;

    pub fn key() -> Key {
        Key::new(b"0123456789abcdef0123456789abcdef".to_vec()).unwrap()
    }

    pub fn grant() -> Grant {
        Grant {
            client_id: "https://claude.ai/oauth/mcp-oauth-client-metadata".into(),
            redirect_uri: "https://claude.ai/api/mcp/auth_callback".into(),
            resource: "https://code.tokera.com/mcp".into(),
            provider: "google".into(),
            sub: "boss".into(),
            email: "boss@example.com".into(),
            name: "Boss".into(),
            scopes: Vec::new(),
        }
    }

    /// A grant to the game's API, for `read` and `play`.
    pub fn api_grant() -> Grant {
        Grant {
            resource: "https://battlecities.net/api".into(),
            scopes: vec!["read".into(), "play".into()],
            ..grant()
        }
    }

    /// A role table naming [`grant`]'s person as a user.
    pub fn listed() -> Roles {
        serde_yaml::from_str(&format!(
            "people:\n  - email: {}\n    role: user\n",
            grant().email
        ))
        .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{grant, key};
    use super::*;

    #[test]
    fn a_grant_opens_as_its_own_kind_until_it_expires() {
        let k = key();
        let t = seal(&k, Kind::McpAccess, 40, 60, &grant());
        let opened = open::<Grant>(&k, Kind::McpAccess, &t, 99).unwrap();
        assert_eq!((opened.body, opened.iat), (grant(), 40));
        assert_eq!(open::<Grant>(&k, Kind::McpAccess, &t, 100), None);
        assert_eq!(open::<Grant>(&k, Kind::McpRefresh, &t, 99), None);
        assert_eq!(open::<Grant>(&k, Kind::McpCode, &t, 99), None);
    }

    #[test]
    fn another_key_and_a_session_cookie_are_never_a_grant() {
        let t = seal(&key(), Kind::McpAccess, 40, 60, &grant());
        let other = Key::new(b"fedcba9876543210fedcba9876543210".to_vec()).unwrap();
        assert_eq!(open::<Grant>(&other, Kind::McpAccess, &t, 41), None);
        let session = session::Session::issue(&grant().identity(100), 1, "s".into());
        let cookie = session::sign(&key(), &session);
        assert_eq!(open::<Grant>(&key(), Kind::McpAccess, &cookie, 1), None);
        // Nor is a grant, or anything else that names a `sub`, a session.
        assert!(session::open(&key(), &t, 41).is_err());
        let other = session::sign(
            &key(),
            &serde_json::json!({"sub": "boss", "exp": 100, "aud": "x"}),
        );
        assert!(session::open(&key(), &other, 1).is_err());
    }

    /// **A consent and a code are signed with keys of their own**: the session
    /// key opens neither, and neither key opens the other's.
    #[test]
    fn a_consent_and_a_code_have_their_own_keys() {
        for kind in [Kind::McpConsent, Kind::McpCode] {
            let t = seal(&key(), kind, 40, 60, &grant());
            assert!(open::<Grant>(&key(), kind, &t, 41).is_some());
            assert!(session::verify::<serde_json::Value>(&key(), &t).is_err());
        }
        let code = seal(&key(), Kind::McpCode, 40, 60, &grant());
        assert!(
            session::verify::<serde_json::Value>(&key().purposed("oauth consent"), &code).is_err()
        );
    }

    /// **A refresh token that names no family opens as the first turn of its
    /// own**, in the bytes one was signed in before families; one that names
    /// its turn opens as it.
    #[test]
    fn a_token_that_names_no_family_is_the_first_turn_of_its_own() {
        let bare = session::sign(
            &key(),
            &serde_json::json!({"kind": "mcp_refresh", "exp": 100, "body": grant()}),
        );
        let opened = open::<Grant>(&key(), Kind::McpRefresh, &bare, 99).unwrap();
        assert_eq!(opened.body, grant());
        assert_eq!(opened.iat, 0);
        assert_eq!(
            opened.turn,
            Turn {
                family: session::token_id(&bare),
                turn: 0
            }
        );
        let next = opened.turn.next();
        let t = seal_turn(
            &key(),
            Kind::McpRefresh,
            1,
            99,
            Some(next.clone()),
            &grant(),
        );
        let opened = open::<Grant>(&key(), Kind::McpRefresh, &t, 99).unwrap();
        assert_eq!((opened.turn.clone(), opened.turn.turn), (next, 1));
    }

    /// **A token for `/mcp` is the bytes it always was**: it names no scopes,
    /// and one sealed before scopes existed still opens. A token for a
    /// site's `/api` carries the scopes granted.
    #[test]
    fn a_grant_carries_scopes_only_for_an_api() {
        let mcp = serde_json::to_string(&grant()).unwrap();
        assert!(!mcp.contains("scopes"), "{mcp}");
        assert_eq!(serde_json::from_str::<Grant>(&mcp).unwrap(), grant());
        assert!(!grant().is_api());
        assert_eq!(grant().scope(), "zend");

        let api = testing::api_grant();
        let sealed = serde_json::to_string(&api).unwrap();
        assert!(sealed.ends_with(r#""scopes":["read","play"]}"#), "{sealed}");
        assert!(api.is_api());
        assert_eq!(api.scope(), "read play");
    }

    #[test]
    fn a_grant_is_for_its_provider_and_subject_only() {
        let g = grant();
        let mut id = g.identity(9);
        assert!(g.is_for(&id));
        id.email = "changed@example.com".into();
        assert!(g.is_for(&id));
        id.sub = "someone".into();
        assert!(!g.is_for(&id));
    }
}
