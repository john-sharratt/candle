//! Actors (`docs/gateway_deception.md` §8a): the operators behind the
//! attacking clients. Every client with a visit belongs to one, and every line
//! of its visits names it, so a scanner that rotates addresses is one actor
//! however many it uses.
//!
//! A client joins an actor when it opens a visit resembling another's
//! ([`rules::resembles`]), when its visit closes having walked the same list
//! as another on its network ([`rules::same_list`]), or — certainly — when it
//! brings back a canary minted for another client, or follows a clue given to
//! one. Two actors found to be one merge into the older.
//!
//! Bounded: a client is remembered [`REMEMBERED`] after it was last seen, at
//! most [`MOST_MEMBERS`] of them, each with at most [`PATHS_KEPT`] paths.
//!
//! **Cheap under the visits' lock.** Every comparison is between clients of
//! one network — an autonomous system, or the several one operator announces
//! ([`rules::network`]) — so clients are indexed by it and a new
//! client is compared with its network's alone, not with all of them; the
//! clients unseen for a day are forgotten by the minute's sweep ([`forget`]),
//! not on every visit; and at the cap the longest unseen eighth goes at once,
//! so a flood of new clients does not scan the whole table for each one.
//!
//! [`forget`]: Actors::forget

pub mod rules;

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use rand::Rng;

use crate::guard::bans::Key;
use rules::{network, resembles, same_list, Signature};

/// A client is forgotten this long after it was last seen.
pub const REMEMBERED: Duration = Duration::from_secs(24 * 3_600);
/// The most clients remembered; past it the longest unseen goes.
pub const MOST_MEMBERS: usize = 5_000;
/// The most paths a client's list holds.
pub const PATHS_KEPT: usize = 200;

struct Member {
    actor: String,
    sig: Signature,
    paths: HashSet<String>,
    seen: Instant,
}

/// Two clients found to be one operator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Linked {
    /// The actor they are now.
    pub actor: String,
    /// The actor merged into it, when both had one.
    pub merged: Option<String>,
    pub clients: [String; 2],
    pub why: String,
}

#[derive(Default)]
pub struct Actors {
    members: HashMap<Key, Member>,
    /// The clients of each network — an autonomous system, or one operator's
    /// ([`rules::network`]): the only ones a client of it is compared with.
    /// Unknown (0) is never indexed, as it is never compared.
    by_asn: HashMap<u32, HashSet<Key>>,
    /// When each actor was first seen: a merge keeps the older.
    first: HashMap<String, Instant>,
}

fn fresh() -> String {
    format!("actor-{:08x}", rand::rng().random::<u32>())
}

impl Actors {
    /// The actor `key` belongs to, if remembered.
    pub fn actor_of(&self, key: Key) -> Option<&str> {
        self.members.get(&key).map(|m| m.actor.as_str())
    }

    /// Every client of `key`'s actor, `key` among them — `key` alone when it
    /// belongs to none. A walk of at most [`MOST_MEMBERS`] clients.
    pub fn fellows(&self, key: Key) -> Vec<Key> {
        let Some(actor) = self.actor_of(key) else {
            return vec![key];
        };
        self.members
            .iter()
            .filter(|(_, m)| m.actor == actor)
            .map(|(k, _)| *k)
            .collect()
    }

    /// The clients on the network of autonomous system `asn` but `key`, with
    /// what is remembered of each.
    fn neighbours(&self, asn: u32, key: Key) -> impl Iterator<Item = (Key, &Member)> {
        self.by_asn
            .get(&network(asn))
            .into_iter()
            .flatten()
            .filter(move |k| **k != key)
            .filter_map(|k| self.members.get(k).map(|m| (*k, m)))
    }

    fn index(&mut self, asn: u32, key: Key) {
        if asn != 0 {
            self.by_asn.entry(network(asn)).or_default().insert(key);
        }
    }

    fn unindex(&mut self, asn: u32, key: Key) {
        let net = network(asn);
        if let Some(keys) = self.by_asn.get_mut(&net) {
            keys.remove(&key);
            if keys.is_empty() {
                self.by_asn.remove(&net);
            }
        }
    }

    fn remove(&mut self, key: Key) {
        if let Some(m) = self.members.remove(&key) {
            self.unindex(m.sig.asn, key);
        }
    }

    /// Forget every client unseen for [`REMEMBERED`] at `now`, and the actors
    /// left with none. The minute's sweep calls it.
    pub fn forget(&mut self, now: Instant) {
        let stale: Vec<Key> = self
            .members
            .iter()
            .filter(|(_, m)| now.duration_since(m.seen) >= REMEMBERED)
            .map(|(k, _)| *k)
            .collect();
        for k in stale {
            self.remove(k);
        }
        let live: HashSet<&str> = self.members.values().map(|m| m.actor.as_str()).collect();
        self.first.retain(|a, _| live.contains(a.as_str()));
    }

    /// Room for one more client: at the cap, the longest unseen eighth goes.
    fn make_room(&mut self) {
        if self.members.len() < MOST_MEMBERS {
            return;
        }
        let mut seen: Vec<(Instant, Key)> =
            self.members.iter().map(|(k, m)| (m.seen, *k)).collect();
        let going = MOST_MEMBERS / 8;
        seen.select_nth_unstable_by_key(going - 1, |(at, _)| *at);
        for (_, k) in seen.into_iter().take(going) {
            self.remove(k);
        }
    }

    fn add(&mut self, key: Key, actor: String, sig: Signature, now: Instant) {
        self.make_room();
        self.first.entry(actor.clone()).or_insert(now);
        self.index(sig.asn, key);
        self.members.insert(
            key,
            Member {
                actor,
                sig,
                paths: HashSet::new(),
                seen: now,
            },
        );
    }

    /// The actor of `key`, opening a visit as `sig` at `now`: the one it
    /// belongs to, or the one it resembles — with the link — or a new one.
    pub fn join(&mut self, key: Key, sig: Signature, now: Instant) -> (String, Option<Linked>) {
        if let Some(m) = self.members.get_mut(&key) {
            let (was, is) = (m.sig.asn, sig.asn);
            m.seen = now;
            m.sig = sig;
            let actor = m.actor.clone();
            if was != is {
                self.unindex(was, key);
                self.index(is, key);
            }
            return (actor, None);
        }
        let like = self
            .neighbours(sig.asn, key)
            .filter_map(|(k, m)| resembles(&sig, &m.sig).map(|why| (k, m, why)))
            .max_by_key(|(_, m, _)| m.seen)
            .map(|(k, m, why)| (k, m.actor.clone(), why));
        match like {
            Some((other, actor, why)) => {
                self.add(key, actor.clone(), sig, now);
                let linked = Linked {
                    actor: actor.clone(),
                    merged: None,
                    clients: [key.spelled(), other.spelled()],
                    why: why.to_string(),
                };
                (actor, Some(linked))
            }
            None => {
                let actor = fresh();
                self.add(key, actor.clone(), sig, now);
                (actor, None)
            }
        }
    }

    /// Note that `key` asked for `path`.
    pub fn note_path(&mut self, key: Key, path: &str) {
        if let Some(m) = self.members.get_mut(&key) {
            if m.paths.len() < PATHS_KEPT {
                m.paths.insert(path.to_string());
            }
        }
    }

    /// Whether `key` walked the same list as a client of another actor on its
    /// network — the closest — merging the two.
    pub fn compare_lists(&mut self, key: Key) -> Option<Linked> {
        let me = self.members.get(&key)?;
        let (other, share, theirs) = self
            .neighbours(me.sig.asn, key)
            .filter(|(_, m)| m.actor != me.actor)
            .filter_map(|(k, m)| {
                same_list(&me.sig, &me.paths, &m.sig, &m.paths).map(|s| (k, s, m.actor.clone()))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        let mine = me.actor.clone();
        Some(self.merge(
            mine,
            theirs,
            [key.spelled(), other.spelled()],
            format!("same path list ({share:.2} shared)"),
        ))
    }

    /// `a` and `b` are certainly one operator, by `why`, at `now`: one actor
    /// from now on. `None` when they already were.
    pub fn link(&mut self, a: Key, b: Key, why: &str, now: Instant) -> Option<Linked> {
        if a == b {
            return None;
        }
        for k in [a, b] {
            match self.members.get_mut(&k) {
                Some(m) => m.seen = now,
                None => self.add(k, fresh(), Signature::default(), now),
            }
        }
        let (x, y) = (
            self.members[&a].actor.clone(),
            self.members[&b].actor.clone(),
        );
        (x != y).then(|| self.merge(x, y, [a.spelled(), b.spelled()], why.to_string()))
    }

    /// Actors `x` and `y` are one: the older is kept — `y`, the one being
    /// joined, when neither is — and the other's clients moved into it.
    fn merge(&mut self, x: String, y: String, clients: [String; 2], why: String) -> Linked {
        let older = |a: &String| self.first.get(a).copied();
        let (kept, gone) = match (older(&x), older(&y)) {
            (Some(tx), Some(ty)) if tx < ty => (x, y),
            _ => (y, x),
        };
        self.rename(&gone, &kept);
        Linked {
            actor: kept,
            merged: Some(gone),
            clients,
            why,
        }
    }

    /// Every client of `gone` is `kept`'s.
    pub fn rename(&mut self, gone: &str, kept: &str) {
        for m in self.members.values_mut() {
            if m.actor == gone {
                m.actor = kept.to_string();
            }
        }
        if let Some(t) = self.first.remove(gone) {
            let e = self.first.entry(kept.to_string()).or_insert(t);
            *e = (*e).min(t);
        }
    }

    /// Remember `key` as `actor`'s, as the log says it was at `seen` — how a
    /// start takes up the actors the last run knew. The log is read oldest
    /// first and a client opens many visits a day, so a later seed of a client
    /// already remembered takes its place: the client is remembered a day
    /// after its *last* visit, as the run that wrote the log remembered it,
    /// with the actor and signature that visit had. A client remembered since
    /// a later moment — one the start already saw live — is kept as it is.
    pub fn seed(&mut self, key: Key, actor: &str, sig: Signature, seen: Instant) {
        if let Some(m) = self.members.get_mut(&key) {
            if seen < m.seen {
                return;
            }
            let (was, is) = (m.sig.asn, sig.asn);
            m.actor = actor.to_string();
            m.sig = sig;
            m.seen = seen;
            if was != is {
                self.unindex(was, key);
                self.index(is, key);
            }
        } else {
            self.add(key, actor.to_string(), sig, seen);
        }
        let first = self.first.entry(actor.to_string()).or_insert(seen);
        *first = (*first).min(seen);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(block: &str, asn: u32) -> Signature {
        Signature {
            block: block.into(),
            asn,
            ja4h: String::new(),
            agent: String::new(),
        }
    }

    /// **A client resembling another joins its actor**, the link saying why;
    /// one resembling none is a new actor; one remembered keeps its own.
    #[test]
    fn a_resembling_client_joins_the_actor() {
        let mut a = Actors::default();
        let t = Instant::now();
        let (first, none) = a.join(Key::V4(1), sig("85.11.167.0/24", 197170), t);
        assert!(first.starts_with("actor-") && none.is_none());
        let (same, linked) = a.join(Key::V4(2), sig("85.11.167.0/24", 197170), t);
        assert_eq!(same, first);
        let linked = linked.unwrap();
        assert_eq!(linked.why, "same block");
        assert_eq!(linked.merged, None);
        let (other, _) = a.join(Key::V4(3), sig("35.195.10.0/24", 396982), t);
        assert_ne!(other, first);
        assert_eq!(a.join(Key::V4(1), sig("9.9.9.0/24", 1), t), (first, None));
    }

    /// **A canary or a clue from another client is certain**: the two actors
    /// merge into the older, every client of the newer moved.
    #[test]
    fn a_certain_link_merges_into_the_older_actor() {
        let mut a = Actors::default();
        let t = Instant::now();
        let (old, _) = a.join(Key::V4(1), sig("1.1.1.0/24", 1), t);
        let (new, _) = a.join(Key::V4(2), sig("2.2.2.0/24", 2), t + Duration::from_secs(5));
        a.join(Key::V4(3), sig("2.2.2.0/24", 2), t + Duration::from_secs(6));
        let linked = a
            .link(Key::V4(3), Key::V4(1), "canary", t + Duration::from_secs(9))
            .unwrap();
        assert_eq!(linked.actor, old);
        assert_eq!(linked.merged.as_deref(), Some(new.as_str()));
        assert_eq!(linked.why, "canary");
        for k in [1, 2, 3] {
            assert_eq!(a.actor_of(Key::V4(k)), Some(old.as_str()));
        }
        assert!(
            a.link(Key::V4(2), Key::V4(1), "clue", t).is_none(),
            "already one"
        );
        // A client never seen is taken in by a certain link.
        assert!(a.link(Key::V4(9), Key::V4(1), "canary", t).is_some());
        assert_eq!(a.actor_of(Key::V4(9)), Some(old.as_str()));
    }

    /// **An actor's fellows are its clients**, a merge's included; a client
    /// of none is its own alone.
    #[test]
    fn an_actors_fellows_are_its_clients() {
        let mut a = Actors::default();
        let t = Instant::now();
        a.join(Key::V4(1), sig("1.1.1.0/24", 1), t);
        a.join(Key::V4(2), sig("1.1.1.0/24", 1), t);
        a.join(Key::V4(3), sig("3.3.3.0/24", 3), t);
        let sorted = |mut v: Vec<Key>| {
            v.sort_by_key(|k| k.spelled());
            v
        };
        assert_eq!(sorted(a.fellows(Key::V4(1))), [Key::V4(1), Key::V4(2)]);
        assert_eq!(a.fellows(Key::V4(3)), [Key::V4(3)]);
        assert_eq!(a.fellows(Key::V4(9)), [Key::V4(9)], "of no actor");
        a.link(Key::V4(3), Key::V4(2), "canary", t);
        assert_eq!(
            sorted(a.fellows(Key::V4(3))),
            [Key::V4(1), Key::V4(2), Key::V4(3)]
        );
    }

    /// **A client seeded twice is remembered from its last visit**: on
    /// 2026-12-19 the DMZHost actor's 45.148.10.16 opened visits at 12-18
    /// 17:30Z and 12-19 10:51Z; the 13:45Z start kept the first seed, so the
    /// address was forgotten at 17:30Z with the 65 tokens it had taken, and at
    /// 19:40Z the actor's 93.123.109.14 found 63 left and took them. A later
    /// seed takes the place of an earlier one, actor and signature too; one
    /// older than what the start already saw live does not.
    #[test]
    fn a_client_seeded_twice_is_remembered_from_its_last_visit() {
        let mut a = Actors::default();
        let t = Instant::now();
        let dmz = Key::V4(0x2d94_0a10);
        let later = Key::V4(0x5d7b_6d0e);
        let at = |mins: u64| t + Duration::from_secs(mins * 60);
        a.seed(dmz, "actor-old", sig("45.148.10.0/24", 1), t);
        a.seed(
            dmz,
            "actor-2725ded0",
            sig("45.148.10.0/24", 48090),
            at(17 * 60 + 21),
        );
        a.seed(
            later,
            "actor-2725ded0",
            sig("93.123.109.0/24", 48090),
            at(2 * 60 + 37),
        );
        a.forget(at(26 * 60 + 10));
        assert_eq!(a.actor_of(dmz), Some("actor-2725ded0"));
        let mut fellows = a.fellows(later);
        fellows.sort_by_key(|k| k.spelled());
        assert_eq!(fellows, [dmz, later]);
        assert!(!a.by_asn.contains_key(&1), "reindexed by its last network");
        assert_eq!(a.by_asn[&48090].len(), 2);
        let live = Key::V4(9);
        a.join(live, sig("9.9.9.0/24", 9), at(27 * 60));
        a.seed(live, "actor-seeded", sig("9.9.9.0/24", 9), at(26 * 60));
        assert_ne!(a.actor_of(live), Some("actor-seeded"), "seen live since");
        assert_eq!(a.members[&live].seen, at(27 * 60));
    }

    /// **The same list from one network merges at close.**
    #[test]
    fn the_same_list_merges_at_close() {
        let mut a = Actors::default();
        let t = Instant::now();
        a.join(Key::V4(1), sig("1.2.3.0/24", 7), t);
        a.join(Key::V4(2), sig("1.2.9.0/24", 7), t);
        for p in ["/.env", "/.git", "/wp-login.php", "/info.php", "/bak"] {
            a.note_path(Key::V4(1), p);
            a.note_path(Key::V4(2), p);
        }
        let linked = a.compare_lists(Key::V4(2)).unwrap();
        assert_eq!(linked.why, "same path list (1.00 shared)");
        assert_eq!(a.actor_of(Key::V4(1)), a.actor_of(Key::V4(2)));
        assert!(a.compare_lists(Key::V4(2)).is_none());
    }

    /// **Memory is bounded**: a client unseen for a day is forgotten, at most
    /// [`MOST_MEMBERS`] are held, and a list holds at most [`PATHS_KEPT`].
    #[test]
    fn the_clients_remembered_are_bounded() {
        let mut a = Actors::default();
        let t = Instant::now();
        a.join(Key::V4(1), sig("1.1.1.0/24", 1), t);
        for i in 0..PATHS_KEPT + 10 {
            a.note_path(Key::V4(1), &format!("/p{i}"));
        }
        assert_eq!(a.members[&Key::V4(1)].paths.len(), PATHS_KEPT);
        a.join(Key::V4(2), sig("2.2.2.0/24", 2), t + REMEMBERED);
        a.forget(t + REMEMBERED);
        assert!(a.actor_of(Key::V4(1)).is_none(), "a day unseen");
        assert_eq!(a.first.len(), 1);
        assert!(
            !a.by_asn.contains_key(&1),
            "its network's index went with it"
        );
        for i in 0..MOST_MEMBERS as u32 + 5 {
            let at = t + REMEMBERED + Duration::from_millis(u64::from(i));
            a.join(Key::V4(1_000 + i), sig(&format!("{i}"), 3), at);
        }
        // Client 2 and 4,999 of these filled it; at the cap the longest unseen
        // eighth went at once, and six came after.
        assert_eq!(a.members.len(), MOST_MEMBERS - MOST_MEMBERS / 8 + 6);
        assert!(a.actor_of(Key::V4(2)).is_none(), "the longest unseen went");
        assert!(a
            .actor_of(Key::V4(1_000 + MOST_MEMBERS as u32 + 4))
            .is_some());
        let indexed: usize = a.by_asn.values().map(HashSet::len).sum();
        assert_eq!(indexed, a.members.len(), "the index holds every client");
    }

    /// **A client is compared with its own network's alone**: one of another
    /// network, in the same block, is never its actor.
    #[test]
    fn a_client_is_compared_with_its_network_alone() {
        let mut a = Actors::default();
        let t = Instant::now();
        let (one, _) = a.join(Key::V4(1), sig("5.6.7.0/24", 10), t);
        let (other, linked) = a.join(Key::V4(2), sig("5.6.7.0/24", 11), t);
        assert_ne!(one, other);
        assert!(linked.is_none());
        // A client that moves network is compared with its new one.
        a.join(Key::V4(2), sig("5.6.7.0/24", 10), t);
        let (third, linked) = a.join(Key::V4(3), sig("5.6.7.0/24", 10), t);
        assert!(linked.is_some());
        assert!(third == one || third == other);
        assert_eq!(a.by_asn[&10].len(), 3);
        assert!(!a.by_asn.contains_key(&11));
    }

    /// **One operator's autonomous systems are indexed as one network**: on
    /// 2026-12-20 the Google Cloud sweeper's 35.214.30.83 (AS15169) opened 82 s
    /// after 34.4.31.135 (AS43515) on one fingerprint and agent, and now joins
    /// its actor; a client moving between the operator's numbers stays in the
    /// one index, and leaves it when forgotten.
    #[test]
    fn one_operators_networks_share_an_index() {
        const CHROME: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
            (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36";
        const H18: &str = "ge20nr18enus_f3086f80a700_000000000000_000000000000";
        let google = |block: &str, asn: u32| Signature {
            block: block.into(),
            asn,
            ja4h: H18.into(),
            agent: CHROME.into(),
        };
        let mut a = Actors::default();
        let t = Instant::now();
        let first = Key::V4(0x2204_1f87);
        let next = Key::V4(0x23d6_1e53);
        let (actor, _) = a.join(first, google("34.4.31.0/24", 43515), t);
        let (joined, linked) = a.join(
            next,
            google("35.214.30.0/24", 15169),
            t + Duration::from_secs(82),
        );
        assert_eq!(joined, actor);
        assert_eq!(linked.unwrap().why, "same network, request shape and agent");
        assert_eq!(a.by_asn.len(), 1);
        assert_eq!(a.by_asn[&15169].len(), 2);
        a.join(next, google("35.213.15.0/24", 19527), t + REMEMBERED);
        assert_eq!(a.by_asn[&15169].len(), 2, "moved within the operator");
        a.forget(t + REMEMBERED);
        assert_eq!(a.by_asn[&15169].len(), 1, "the forgotten one left it");
    }
}
