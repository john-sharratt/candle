//! What was made for the turns of late, by what it was made for: a cache that holds no
//! more than so many.
//!
//! A turn's grammar depends on who stands beside the character and which of its jobs run,
//! and the names of those are new all day, so what is not asked for any more has to go.
//!
//! **Two generations.** What is made or asked for stands in the young one. Once that is
//! full it becomes the old one, and the old one before it is dropped: what was asked for
//! since then has moved to the young one, so only what nobody asked for goes.

use std::collections::HashMap;
use std::hash::Hash;
use std::mem;
use std::sync::{Mutex, MutexGuard};

/// The most a generation holds, and half of the most the cache does.
const GENERATION: usize = 128;

/// See the module's own words.
pub(super) struct Lately<K, V> {
    of: Mutex<Generations<K, V>>,
}

struct Generations<K, V> {
    young: HashMap<K, V>,
    old: HashMap<K, V>,
}

impl<K: Eq + Hash, V: Clone> Lately<K, V> {
    pub(super) fn new() -> Self {
        let (young, old) = (HashMap::new(), HashMap::new());
        Self {
            of: Mutex::new(Generations { young, old }),
        }
    }

    /// What was made for `key`, if it is still held.
    pub(super) fn get(&self, key: &K) -> Option<V> {
        let mut of = self.held();
        if let Some(had) = of.young.get(key) {
            return Some(had.clone());
        }
        let (key, had) = of.old.remove_entry(key)?;
        of.put(key, had.clone());
        Some(had)
    }

    /// Hold `made` for `key`, in the place of what was held for it.
    pub(super) fn insert(&self, key: K, made: V) {
        let mut of = self.held();
        of.old.remove(&key);
        of.put(key, made);
    }

    fn held(&self) -> MutexGuard<'_, Generations<K, V>> {
        self.of.lock().expect("grammar cache lock")
    }
}

impl<K: Eq + Hash, V> Generations<K, V> {
    fn put(&mut self, key: K, made: V) {
        if self.young.len() >= GENERATION && !self.young.contains_key(&key) {
            self.old = mem::take(&mut self.young);
        }
        self.young.insert(key, made);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **However many are made, no more than two generations are held**, and one that is
    /// asked for now and then is never made twice.
    #[test]
    fn what_nobody_asks_for_goes() {
        let cache = Lately::new();
        cache.insert(0, "used".to_string());
        for n in 1..=GENERATION * 10 {
            cache.insert(n, n.to_string());
            if n % (GENERATION / 2) == 0 {
                assert_eq!(cache.get(&0).as_deref(), Some("used"), "after {n}");
            }
            let of = cache.held();
            assert!(of.young.len() <= GENERATION && of.old.len() <= GENERATION);
        }
        assert_eq!(cache.get(&1), None);
        let last = GENERATION * 10;
        assert_eq!(cache.get(&last), Some(last.to_string()));
    }

    /// What is made again takes the place of what was held, in either generation.
    #[test]
    fn the_newest_is_held() {
        let cache = Lately::new();
        cache.insert(0, 'a');
        for n in 1..=GENERATION {
            cache.insert(n, 'x');
        }
        assert!(cache.held().old.contains_key(&0));
        cache.insert(0, 'b');
        assert_eq!(cache.get(&0), Some('b'));
        cache.insert(0, 'c');
        assert_eq!(cache.get(&0), Some('c'));
        assert!(!cache.held().old.contains_key(&0));
    }
}
