//! The session token: who you are, signed so it cannot be edited.
//!
//! The token carries the claims and an HMAC over them, so there is no table of
//! sessions to keep: what is kept is the short list of those ended early —
//! signed out, or a person's revoked by an admin ([`super::revoked`]).
//! Signing out everyone at once is one operation: change the key.
//!
//! The session key itself signs what a person holds for days — the session,
//! and a client's access and refresh tokens (`super::mcp::grants`), which name
//! a `kind` a session refuses ([`Session`] takes no field it does not name).
//! Everything signed for the length of one sign-in has a key of its own drawn
//! from it ([`Key::purposed`]).
//!
//! Format: `base64url(json) . base64url(hmac-sha256)`. No JWT header, because
//! there is one algorithm and a field naming it is the part of JWT that has
//! caused the most trouble — `alg: none` is not expressible here.

use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
use base64::Engine;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

type HmacSha256 = Hmac<Sha256>;

/// Who the browser is. The claims a signed session carries.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Identity {
    /// Which identity provider issued [`sub`](Self::sub).
    ///
    /// A subject is unique **per issuer**, not globally — so `sub` alone is not
    /// an account key, it is half of one. With a single provider configured the
    /// distinction never shows; the day a second is added, two issuers could
    /// emit the same subject string and land on one account. Carrying the
    /// issuer means that day is a configuration change rather than a silent
    /// merge of two people.
    ///
    /// `#[serde(default)]` so a session cookie signed before this field existed
    /// still deserialises. Such a cookie yields an empty provider, which
    /// `identify` refuses — see `npcd::identity`.
    #[serde(default)]
    pub provider: String,
    /// The provider's stable subject id. Unique within [`provider`](Self::provider)
    /// and never reused there. The only field safe to key on: an email address
    /// can be reassigned, a name is not unique.
    pub sub: String,
    #[serde(default)]
    pub email: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub picture: String,
    /// Unix seconds. Absolute rather than a duration so a clock that moves
    /// cannot extend a session.
    pub exp: u64,
}

impl Identity {
    pub fn expired(&self, now_secs: u64) -> bool {
        now_secs >= self.exp
    }
}

/// A session token's claims: who, and when and as what the token was issued.
///
/// It names every field a session may carry and refuses any other, so a value
/// signed for another purpose is never read as a session, whatever fields the
/// two share.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Session {
    #[serde(default)]
    pub provider: String,
    pub sub: String,
    #[serde(default)]
    pub email: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub picture: String,
    pub exp: u64,
    /// When it was issued, in unix seconds. A session that names none is older
    /// than any revocation, so it reads as `0` and the first one ends it.
    #[serde(default)]
    pub iat: u64,
    /// Random, so two sessions one person opens in the same second are two
    /// tokens, and ending one leaves the other.
    #[serde(default)]
    pub id: String,
}

impl Session {
    /// `identity`'s session, issued at `iat` as `id`.
    pub fn issue(identity: &Identity, iat: u64, id: String) -> Self {
        Self {
            provider: identity.provider.clone(),
            sub: identity.sub.clone(),
            email: identity.email.clone(),
            name: identity.name.clone(),
            picture: identity.picture.clone(),
            exp: identity.exp,
            iat,
            id,
        }
    }

    /// Who the session is.
    pub fn identity(self) -> Identity {
        Identity {
            provider: self.provider,
            sub: self.sub,
            email: self.email,
            name: self.name,
            picture: self.picture,
            exp: self.exp,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Invalid {
    Malformed,
    BadSignature,
    Expired,
}

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Invalid::Malformed => "malformed session",
            Invalid::BadSignature => "bad session signature",
            Invalid::Expired => "session expired",
        })
    }
}

/// The HMAC key. Wrapped so it cannot be printed into a log by accident.
#[derive(Clone)]
pub struct Key(Vec<u8>);

impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Key({} bytes)", self.0.len())
    }
}

impl Key {
    /// Reject a key short enough to be guessable rather than quietly signing
    /// with it — this is the one input where a weak value looks like it works.
    pub fn new(bytes: Vec<u8>) -> anyhow::Result<Self> {
        if bytes.len() < 32 {
            anyhow::bail!(
                "session key is {} bytes; at least 32 are required (try `head -c 48 /dev/urandom | base64`)",
                bytes.len()
            );
        }
        Ok(Key(bytes))
    }

    fn mac(&self, msg: &[u8]) -> Vec<u8> {
        let mut m = HmacSha256::new_from_slice(&self.0).expect("hmac takes a key of any length");
        m.update(msg);
        m.finalize().into_bytes().to_vec()
    }

    /// A key for another purpose, named by `label`: the HMAC of the label, so
    /// it says nothing of this key, and every gateway holding this key draws
    /// the same one. `label` holds a byte outside base64url — a space — so it
    /// is never a session's payload, and the key drawn is never a session's
    /// signature.
    pub fn derive(&self, label: &str) -> [u8; 32] {
        assert!(label.contains(' '), "a derived key's label is no payload");
        let mut out = [0u8; 32];
        out.copy_from_slice(&self.mac(label.as_bytes()));
        out
    }

    /// The key that signs what `label` names and nothing else
    /// ([`Self::derive`]).
    pub fn purposed(&self, label: &str) -> Key {
        Key(self.derive(label).to_vec())
    }
}

/// The name a signed token is kept under when it is ended: the SHA-256, in
/// hex, of its payload — the text the signature covers — so what is kept
/// cannot be presented as the token.
pub fn token_id(token: &str) -> String {
    let payload = token.split_once('.').map_or(token, |(p, _)| p);
    Sha256::digest(payload.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub fn sign<T: Serialize>(key: &Key, claims: &T) -> String {
    let json = serde_json::to_vec(claims).expect("claims serialise");
    let payload = B64.encode(&json);
    let sig = B64.encode(key.mac(payload.as_bytes()));
    format!("{payload}.{sig}")
}

/// Verify and decode. Does **not** check expiry — [`open`] does, because not
/// every signed value this is used for has an `exp`.
pub fn verify<T: for<'de> Deserialize<'de>>(key: &Key, token: &str) -> Result<T, Invalid> {
    let (payload, sig) = token.split_once('.').ok_or(Invalid::Malformed)?;
    let want = key.mac(payload.as_bytes());
    let got = B64.decode(sig).map_err(|_| Invalid::Malformed)?;
    // Constant-time: a byte-by-byte early return leaks how much of a forged
    // signature was right, which is enough to construct one.
    if !constant_time_eq(&want, &got) {
        return Err(Invalid::BadSignature);
    }
    let json = B64.decode(payload).map_err(|_| Invalid::Malformed)?;
    serde_json::from_slice(&json).map_err(|_| Invalid::Malformed)
}

/// Verify, decode, and reject an expired session.
pub fn open(key: &Key, token: &str, now_secs: u64) -> Result<Session, Invalid> {
    let session: Session = verify(key, token)?;
    if now_secs >= session.exp {
        return Err(Invalid::Expired);
    }
    Ok(session)
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> Key {
        Key::new(b"0123456789abcdef0123456789abcdef".to_vec()).unwrap()
    }

    /// **A derived key is the HMAC of its label**: the same from the same
    /// key, another for another label, and never from a label that could be
    /// a session's payload.
    #[test]
    fn a_derived_key_is_the_hmac_of_its_label() {
        let k = key();
        assert_eq!(
            k.derive("guard deception").to_vec(),
            k.mac(b"guard deception")
        );
        assert_ne!(k.derive("guard deception"), k.derive("guard other"));
        assert!(std::panic::catch_unwind(|| key().derive("eyJhIjoxfQ")).is_err());
    }

    fn ident(exp: u64) -> Identity {
        Identity {
            provider: "google".into(),
            sub: "1234".into(),
            email: "a@b.c".into(),
            name: "A B".into(),
            picture: String::new(),
            exp,
        }
    }

    #[test]
    fn a_signed_session_round_trips() {
        let k = key();
        let token = sign(&k, &ident(9_000));
        assert_eq!(open(&k, &token, 100).unwrap().identity(), ident(9_000));
        let session = Session::issue(&ident(9_000), 50, "s1".into());
        let token = sign(&k, &session);
        assert_eq!(open(&k, &token, 100).unwrap(), session);
        assert_eq!(session.identity(), ident(9_000));
    }

    /// A token is kept, once ended, under the SHA-256 of its payload —
    /// `sha256sum`'s digest of `abc` — whatever signature follows it.
    #[test]
    fn a_tokens_id_is_the_hash_of_its_payload() {
        let want = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(token_id("abc.sig"), want);
        assert_eq!(token_id("abc.other"), want);
    }

    #[test]
    fn editing_the_claims_invalidates_it() {
        // The whole point: the browser holds this and must not be able to
        // promote itself by editing the payload.
        let k = key();
        let token = sign(&k, &ident(9_000));
        let (payload, sig) = token.split_once('.').unwrap();
        let mut claims: Identity = serde_json::from_slice(&B64.decode(payload).unwrap()).unwrap();
        claims.email = "admin@tokera.com".into();
        let forged = format!("{}.{sig}", B64.encode(serde_json::to_vec(&claims).unwrap()));
        assert_eq!(open(&k, &forged, 100), Err(Invalid::BadSignature));
    }

    #[test]
    fn another_key_cannot_open_it() {
        let token = sign(&key(), &ident(9_000));
        let other = Key::new(b"ffffffffffffffffffffffffffffffff".to_vec()).unwrap();
        assert_eq!(open(&other, &token, 100), Err(Invalid::BadSignature));
    }

    #[test]
    fn expiry_is_enforced_on_open() {
        let k = key();
        let token = sign(&k, &ident(1_000));
        assert!(open(&k, &token, 999).is_ok());
        assert_eq!(open(&k, &token, 1_000), Err(Invalid::Expired));
    }

    #[test]
    fn rubbish_is_malformed_not_a_panic() {
        let k = key();
        for t in ["", ".", "no-dot", "a.b", "!!!.???"] {
            assert!(matches!(
                open(&k, t, 0),
                Err(Invalid::Malformed) | Err(Invalid::BadSignature)
            ));
        }
    }

    #[test]
    fn a_short_key_is_refused_rather_than_accepted_quietly() {
        assert!(Key::new(b"short".to_vec()).is_err());
        assert!(Key::new(vec![0u8; 32]).is_ok());
    }

    #[test]
    fn the_key_does_not_print_itself() {
        let dbg = format!("{:?}", key());
        assert!(!dbg.contains("0123"), "{dbg}");
        assert_eq!(dbg, "Key(32 bytes)");
    }
}
