//! Sessions carried in their ids, as [`SealedStore`]'s are, with what a tool
//! holds on one kept in this process's memory — for a server whose every
//! member reads any session, and whose tools that hold something are each
//! answered by one member: a world's are sent to the member that runs it.
//!
//! What is held is the session's own, never the world's: it lasts while the
//! session is used, goes with it when it ends or falls idle, and a restart
//! forgets it, as it forgets the client's connection.
//!
//! [`SealedStore`]: crate::SealedStore

use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::client::Client;
use crate::sealed_store::{seal, unseal};
use crate::session::{Session, Store, SESSION_IDLE_MS};

/// What one session holds, and when it was last held to.
#[derive(Debug, Default, Clone)]
struct Kept {
    held: BTreeMap<String, String>,
    used_ms: u64,
}

/// Sessions that live in their ids, and what each holds, by id.
#[derive(Debug, Default)]
pub struct HeldStore {
    kept: Mutex<BTreeMap<String, Kept>>,
}

impl HeldStore {
    /// `session` with what this process holds for `id` on it.
    fn with_held(&self, id: &str, mut session: Session) -> Session {
        let kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = kept.get(id) {
            session.held = k.held.clone();
        }
        session
    }
}

impl Store for HeldStore {
    fn open(
        &self,
        owner: &str,
        client: Client,
        protocol: &str,
        now: u64,
    ) -> anyhow::Result<String> {
        seal(&Session::new(owner, client, protocol, now))
    }

    fn get(&self, id: &str, _now: u64) -> Option<Session> {
        unseal(id).map(|s| self.with_held(id, s))
    }

    fn ensure(
        &self,
        id: &str,
        owner: &str,
        client: Client,
        protocol: &str,
        now: u64,
    ) -> anyhow::Result<Session> {
        Ok(self.with_held(id, Session::new(owner, client, protocol, now)))
    }

    /// Hold `value` under `key` for `id`, the sessions idle past
    /// [`SESSION_IDLE_MS`] let go first. An empty `value` lets `key` go.
    fn hold(
        &self,
        id: &str,
        _session: &Session,
        key: &str,
        value: &str,
        now: u64,
    ) -> anyhow::Result<()> {
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        kept.retain(|_, k| now.saturating_sub(k.used_ms) <= SESSION_IDLE_MS);
        let k = kept.entry(id.to_string()).or_default();
        match value.is_empty() {
            true => k.held.remove(key),
            false => k.held.insert(key.to_string(), value.to_string()),
        };
        k.used_ms = now;
        if k.held.is_empty() {
            kept.remove(id);
        }
        Ok(())
    }

    fn close(&self, id: &str) -> anyhow::Result<()> {
        self.kept
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A sealed session is read back by any store, and what it holds by the
    /// store that kept it**; another session holds nothing of it.
    #[test]
    fn a_session_holds_what_it_was_given_where_it_was_given() {
        let store = HeldStore::default();
        let id = store
            .open("o", Client::ClaudeCode, "2025-11-25", 10)
            .unwrap();
        let s = store.get(&id, 11).unwrap();
        assert_eq!(s.held("home_terminal:moon"), None);
        store
            .hold(&id, &s, "home_terminal:moon", "the lights", 12)
            .unwrap();
        assert_eq!(
            store.get(&id, 13).unwrap().held("home_terminal:moon"),
            Some("the lights")
        );
        let other = HeldStore::default().get(&id, 13).unwrap();
        assert_eq!(other.owner, "o", "any store reads the session");
        assert_eq!(other.held("home_terminal:moon"), None);
        let second = store
            .open("o", Client::ClaudeCode, "2025-11-25", 14)
            .unwrap();
        assert_eq!(
            store.get(&second, 15).unwrap().held("home_terminal:moon"),
            None
        );
    }

    /// **A stateless client's session holds by its key**, across calls.
    #[test]
    fn a_stateless_session_holds_by_its_key() {
        let store = HeldStore::default();
        let id = "who:o:claude-code:agg-1";
        let s = store
            .ensure(id, "o", Client::ClaudeCode, "2026-07-28", 10)
            .unwrap();
        store
            .hold(id, &s, "home_terminal:moon", "SonosZP", 11)
            .unwrap();
        let again = store
            .ensure(id, "o", Client::ClaudeCode, "2026-07-28", 12)
            .unwrap();
        assert_eq!(again.held("home_terminal:moon"), Some("SonosZP"));
    }

    /// **An empty value lets a key go; closing or falling idle lets the
    /// session's all go.**
    #[test]
    fn what_is_held_goes_with_its_session() {
        let store = HeldStore::default();
        let s = Session::new("o", Client::Other, "2026-07-28", 0);
        store.hold("a", &s, "k", "v", 1).unwrap();
        store.hold("a", &s, "k", "", 2).unwrap();
        assert!(store
            .ensure("a", "o", Client::Other, "2026-07-28", 3)
            .unwrap()
            .held
            .is_empty());

        store.hold("b", &s, "k", "v", 4).unwrap();
        store.close("b").unwrap();
        assert!(store
            .ensure("b", "o", Client::Other, "2026-07-28", 5)
            .unwrap()
            .held
            .is_empty());

        store.hold("c", &s, "k", "v", 6).unwrap();
        store.hold("d", &s, "k", "v", 7 + SESSION_IDLE_MS).unwrap();
        assert!(
            store
                .ensure("c", "o", Client::Other, "2026-07-28", 8 + SESSION_IDLE_MS)
                .unwrap()
                .held
                .is_empty(),
            "idle past its time"
        );
        assert_eq!(
            store
                .ensure("d", "o", Client::Other, "2026-07-28", 9 + SESSION_IDLE_MS)
                .unwrap()
                .held("k"),
            Some("v")
        );
    }
}
