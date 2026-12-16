//! Clues only a reader follows (`docs/gateway_deception.md` §5): a remark in a
//! fake — never a link — naming a path minted for the client it was served to.
//! A crawler following links never finds one; a request for one means the page
//! was read and understood. Each one issued is remembered, so the request that
//! follows it names who it was given to.

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::{Mutex, MutexGuard};

/// The most clues remembered; past it the oldest are forgotten.
const REMEMBERED: usize = 100_000;

/// The kinds of clue, each a path a fake mentions in passing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A legacy admin panel, moved "until the migration".
    OldAdmin,
    /// Old credentials, archived.
    Archive,
    /// A newer API than the one the scanner found.
    ApiV2,
}

impl Kind {
    /// The path a clue of this kind names, with its minted `id`.
    pub fn path(self, id: &str) -> String {
        match self {
            Kind::OldAdmin => format!("/old-admin-{id}/"),
            Kind::Archive => format!("/archive-{id}/"),
            Kind::ApiV2 => format!("/api/v2-{id}/"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::OldAdmin => "old-admin",
            Kind::Archive => "archive",
            Kind::ApiV2 => "api-v2",
        }
    }
}

/// Who a clue was given to, in what.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Given {
    pub client: IpAddr,
    pub kind: Kind,
    /// The path of the fake it was in.
    pub served_at: String,
}

#[derive(Default)]
struct Book {
    given: HashMap<String, Given>,
    order: VecDeque<String>,
}

/// The clues given.
#[derive(Default)]
pub struct Clues {
    book: Mutex<Book>,
}

/// Six hex characters: enough to tell clues apart, short enough to read as a
/// deploy's suffix.
fn minted_id() -> String {
    let n: u32 = rand::random();
    format!("{:06x}", n & 0x00ff_ffff)
}

impl Clues {
    fn lock(&self) -> MutexGuard<'_, Book> {
        self.book.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A clue of `kind` for `client`, in the fake served at `served_at`: the
    /// path it names, remembered.
    pub fn give(&self, client: IpAddr, kind: Kind, served_at: &str) -> String {
        let path = kind.path(&minted_id());
        let mut book = self.lock();
        book.given.insert(
            path.clone(),
            Given {
                client,
                kind,
                served_at: served_at.to_string(),
            },
        );
        book.order.push_back(path.clone());
        while book.order.len() > REMEMBERED {
            if let Some(old) = book.order.pop_front() {
                book.given.remove(&old);
            }
        }
        path
    }

    /// The clue a request for `path` — read as the honeypot reads it — follows,
    /// if it follows one: the path's first segment, as given.
    pub fn followed(&self, path: &str) -> Option<(String, Given)> {
        let book = self.lock();
        let first = path.split('/').nth(1)?;
        // `/api/v2-…/` has two segments: try one, then two.
        let one = format!("/{first}/");
        if let Some(g) = book.given.get(&one) {
            return Some((one, g.clone()));
        }
        let second = path.split('/').nth(2)?;
        let two = format!("/{first}/{second}/");
        book.given.get(&two).map(|g| (two, g.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    /// **A clue given is a path of its kind, its own each time**, and a request
    /// at or under it follows it, naming who it was given to.
    #[test]
    fn a_followed_clue_names_who_it_was_given_to() {
        let clues = Clues::default();
        let who = ip("203.0.113.9");
        let a = clues.give(who, Kind::OldAdmin, "/wp-login.php");
        let b = clues.give(who, Kind::OldAdmin, "/wp-login.php");
        assert_ne!(a, b);
        assert!(
            a.starts_with("/old-admin-") && a.ends_with('/') && a.len() == 18,
            "{a}"
        );
        let (path, given) = clues.followed(&format!("{a}login.php")).unwrap();
        assert_eq!(path, a);
        assert_eq!(
            given,
            Given {
                client: who,
                kind: Kind::OldAdmin,
                served_at: "/wp-login.php".into()
            }
        );
        let api = clues.give(who, Kind::ApiV2, "/.env");
        assert_eq!(api.matches('/').count(), 3);
        assert_eq!(
            clues.followed(&format!("{api}users")).unwrap().1.kind,
            Kind::ApiV2
        );
    }

    /// A path no clue named, or a lookalike, follows none.
    #[test]
    fn a_path_no_clue_named_follows_none() {
        let clues = Clues::default();
        clues.give(ip("203.0.113.9"), Kind::Archive, "/x");
        assert_eq!(clues.followed("/archive-000000/"), None);
        assert_eq!(clues.followed("/old-admin/"), None);
        assert_eq!(clues.followed("/"), None);
        assert_eq!(clues.followed(""), None);
    }
}
