//! What was signed and no longer holds: the sessions signed out, the people an
//! admin revoked, and the grants already used.
//!
//! A token proves itself by its signature, so ending one early means
//! remembering that it ended. Three short lists do, kept in one file beside
//! the session key and read at start:
//!
//! - **a session signed out**, by its token's id, until it would have expired;
//! - **a person revoked**: everything of theirs issued up to that second is
//!   void — sessions, codes, access and refresh tokens. They sign in again to
//!   get new ones; taking them off the role table is what keeps them out;
//! - **a grant's turn**: a code and the refresh tokens that follow it are one
//!   family, each token its next turn. Using a turn moves the family on, so
//!   each is used once and a spent one is refused. One line a family, however
//!   often it is refreshed, kept until its newest token expires.
//!
//! **A change is on disk before it is in force**, and one that could not be
//! written is no change: the caller is told and says so. Readers never wait on
//! the write.
//!
//! The file is this gateway's own. A family this file does not know — its
//! first use, or a file that was lost — is taken at the turn it presents, so
//! losing the file signs nobody out.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use super::session::Identity;
use crate::acme::store::write_atomic;

/// The file's name, beside the session key's.
pub const FILE: &str = "revoked.json";

/// Whom a revocation names: a person by their email, or by the account their
/// provider issued.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Who {
    Account { provider: String, sub: String },
    Email { email: String },
}

impl Who {
    /// `self` as it is kept and matched — an email trimmed and lowercased — or
    /// why it names nobody.
    pub fn checked(self) -> std::result::Result<Who, String> {
        match self {
            Who::Email { email } => {
                let email = email.trim().to_ascii_lowercase();
                if !email.contains('@') {
                    return Err(format!("`{email}` is not an email address"));
                }
                Ok(Who::Email { email })
            }
            Who::Account { provider, sub } if provider.is_empty() || sub.is_empty() => {
                Err("an account is its `provider` and its `sub`".into())
            }
            account => Ok(account),
        }
    }

    fn names(&self, id: &Identity) -> bool {
        match self {
            Who::Account { provider, sub } => *provider == id.provider && *sub == id.sub,
            Who::Email { email } => id.email.trim().eq_ignore_ascii_case(email),
        }
    }
}

/// One person's revocation: what they were issued at or before `before` is
/// void.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Cut {
    who: Who,
    before: u64,
}

/// A family of grants: the turn that may be used next, and when its newest
/// token expires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct Family {
    next: u32,
    exp: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Lists {
    /// Sessions signed out: token id to its expiry.
    sessions: BTreeMap<String, u64>,
    people: Vec<Cut>,
    families: BTreeMap<String, Family>,
}

/// The three lists, and the file they are kept in.
#[derive(Debug, Default)]
pub struct Revoked {
    file: Option<PathBuf>,
    /// Held across a change and its write, so two uses of one turn cannot both
    /// find it unused.
    changing: Mutex<()>,
    lists: RwLock<Arc<Lists>>,
}

impl Revoked {
    /// The lists kept in `file`: empty when there is none yet. A file that
    /// does not read is an error, not an empty list — it would put back in
    /// force everything it ended.
    pub fn kept_in(file: &Path) -> Result<Revoked> {
        let lists = match fs::read(file) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .with_context(|| format!("parsing {}", file.display()))?,
            Err(e) if e.kind() == ErrorKind::NotFound => Lists::default(),
            Err(e) => return Err(e).with_context(|| format!("reading {}", file.display())),
        };
        Ok(Revoked {
            file: Some(file.to_path_buf()),
            changing: Mutex::default(),
            lists: RwLock::new(Arc::new(lists)),
        })
    }

    fn lists(&self) -> Arc<Lists> {
        Arc::clone(&self.lists.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Apply `change` at `now` to the lists, write them, and put them in
    /// force; `change` answering `false` changes nothing. Blocking.
    fn change(&self, now: u64, change: impl FnOnce(&mut Lists) -> bool) -> Result<bool> {
        let _changing = self.changing.lock().unwrap_or_else(PoisonError::into_inner);
        let mut lists = (*self.lists()).clone();
        lists.sessions.retain(|_, exp| *exp > now);
        lists.families.retain(|_, f| f.exp > now);
        if !change(&mut lists) {
            return Ok(false);
        }
        if let Some(file) = &self.file {
            write_atomic(file, &serde_json::to_vec(&lists)?)?;
        }
        *self.lists.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(lists);
        Ok(true)
    }

    /// End the session whose token is `id` and expires at `exp`. Blocking.
    pub fn end_session(&self, id: String, exp: u64, now: u64) -> Result<()> {
        self.change(now, |l| {
            l.sessions.insert(id, exp);
            true
        })
        .map(|_| ())
    }

    /// Void everything `who` was issued up to `now`. Blocking.
    pub fn revoke(&self, who: Who, now: u64) -> Result<()> {
        self.change(now, |l| {
            l.people.retain(|cut| cut.who != who);
            l.people.push(Cut { who, before: now });
            true
        })
        .map(|_| ())
    }

    /// Use turn `turn` of `family`, whose next token expires at `exp`:
    /// `false` when it was used before. Blocking.
    pub fn take_turn(&self, family: &str, turn: u32, exp: u64, now: u64) -> Result<bool> {
        self.change(now, |l| {
            if l.families.get(family).is_some_and(|f| f.next != turn) {
                return false;
            }
            let next = turn.saturating_add(1);
            l.families.insert(family.to_string(), Family { next, exp });
            true
        })
    }

    /// Whether the session whose token is `id` was signed out.
    pub fn session_ended(&self, id: &str) -> bool {
        self.lists().sessions.contains_key(id)
    }

    /// Whether what `who` was issued at `iat` was revoked since.
    pub fn voids(&self, who: &Identity, iat: u64) -> bool {
        self.lists()
            .people
            .iter()
            .any(|cut| iat <= cut.before && cut.who.names(who))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(sub: &str, email: &str) -> Identity {
        Identity {
            provider: "google".into(),
            sub: sub.into(),
            email: email.into(),
            name: String::new(),
            picture: String::new(),
            exp: 0,
        }
    }

    fn email(e: &str) -> Who {
        Who::Email { email: e.into() }.checked().unwrap()
    }

    /// **What was ended stays ended across a restart**, in exactly these
    /// bytes, and what has expired is let go at the next change.
    #[test]
    fn what_was_ended_is_kept_in_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(FILE);
        let r = Revoked::kept_in(&file).unwrap();
        r.end_session("aa".into(), 500, 100).unwrap();
        r.revoke(email(" A@X.com "), 100).unwrap();
        assert!(r.take_turn("f1", 0, 900, 100).unwrap());
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            r#"{"sessions":{"aa":500},"people":[{"who":{"email":"a@x.com"},"before":100}],"families":{"f1":{"next":1,"exp":900}}}"#
        );

        let again = Revoked::kept_in(&file).unwrap();
        assert!(again.session_ended("aa"));
        assert!(!again.session_ended("bb"));
        assert!(!again.take_turn("f1", 0, 900, 101).unwrap());
        again.end_session("cc".into(), 700, 600).unwrap();
        assert!(!again.session_ended("aa"), "it expired at 500");
        assert!(again.session_ended("cc"));
    }

    /// **A person's revocation voids what they held and nothing after it**,
    /// nor anything of anyone else's; a token that says no time is older than
    /// any revocation.
    #[test]
    fn a_revocation_voids_what_a_person_held() {
        let r = Revoked::default();
        let (a, b) = (id("1", "A@x.com"), id("2", "b@x.com"));
        assert!(!r.voids(&a, 0));
        r.revoke(email("a@x.com"), 100).unwrap();
        assert!(r.voids(&a, 0) && r.voids(&a, 100));
        assert!(!r.voids(&a, 101));
        assert!(!r.voids(&b, 0));
        let account = Who::Account {
            provider: "google".into(),
            sub: "2".into(),
        };
        r.revoke(account, 200).unwrap();
        assert!(r.voids(&b, 200));
        assert!(!r.voids(&id("3", ""), 0), "an identity with no email");
    }

    /// **Each turn is used once**, and only in order.
    #[test]
    fn a_turn_is_used_once() {
        let r = Revoked::default();
        assert!(r.take_turn("f", 0, 900, 1).unwrap());
        assert!(!r.take_turn("f", 0, 900, 2).unwrap());
        assert!(r.take_turn("f", 1, 900, 3).unwrap());
        assert!(!r.take_turn("f", 1, 900, 4).unwrap());
        assert!(!r.take_turn("f", 0, 900, 5).unwrap());
        assert!(r.take_turn("other", 7, 900, 6).unwrap(), "first seen here");
    }

    /// **A change that cannot be written is not in force**, and a file that
    /// does not read is refused rather than taken for an empty one.
    #[test]
    fn a_change_that_is_not_kept_is_no_change() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a-folder");
        let r = Revoked::kept_in(&file).unwrap();
        fs::create_dir(&file).unwrap();
        fs::write(file.join("held"), "x").unwrap();
        assert!(r.take_turn("f", 0, 900, 1).is_err());
        assert!(r.end_session("aa".into(), 500, 1).is_err());
        assert!(!r.session_ended("aa"));

        let broken = dir.path().join("broken.json");
        fs::write(&broken, "{").unwrap();
        assert!(Revoked::kept_in(&broken).is_err());
    }

    #[test]
    fn a_revocation_names_an_email_or_an_account() {
        let read = |json: &str| serde_json::from_str::<Who>(json);
        assert_eq!(read(r#"{"email":"a@x.com"}"#).unwrap(), email("a@x.com"));
        assert!(read(r#"{"provider":"google","sub":"1"}"#).is_ok());
        assert!(read(r#"{"name":"a"}"#).is_err());
        assert!(Who::Email { email: " ".into() }.checked().is_err());
    }
}
