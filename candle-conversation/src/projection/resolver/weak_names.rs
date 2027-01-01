//! What the scheduler holds, named on the substrate's handle without being kept
//! alive: another thread finds it there by its key for as long as the scheduler
//! holds it, and what the scheduler lets go of is gone from here with it.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, Weak};

/// See the module documentation.
pub(super) struct WeakNames<K, V>(Mutex<Names<K, V>>);

struct Names<K, V> {
    held: HashMap<K, Weak<V>>,
    /// The size at which the names of what has gone are dropped next: twice
    /// what stood after the last time, so naming costs the same however many
    /// there are.
    sweep_at: usize,
}

/// The fewest names worth sweeping.
const SWEEP_FROM: usize = 64;

impl<K, V> Default for WeakNames<K, V> {
    fn default() -> Self {
        Self(Mutex::new(Names {
            held: HashMap::new(),
            sweep_at: SWEEP_FROM,
        }))
    }
}

impl<K: Hash + Eq, V> WeakNames<K, V> {
    /// `key` names `value` from now on, for as long as somebody holds it.
    pub(super) fn name(&self, key: K, value: &Arc<V>) {
        self.0.lock().unwrap().insert(key, value);
    }

    /// What `key` names while it is held, and otherwise a new default value,
    /// named from now on: two who ask at once are given the same.
    pub(super) fn get_or_name(&self, key: K) -> Arc<V>
    where
        V: Default,
    {
        let mut names = self.0.lock().unwrap();
        if let Some(held) = names.held.get(&key).and_then(Weak::upgrade) {
            return held;
        }
        let value = Arc::default();
        names.insert(key, &value);
        value
    }

    /// What `key` names, while it is held.
    pub(super) fn get(&self, key: &K) -> Option<Arc<V>> {
        self.0.lock().unwrap().held.get(key)?.upgrade()
    }
}

impl<K: Hash + Eq, V> Names<K, V> {
    fn insert(&mut self, key: K, value: &Arc<V>) {
        if self.held.len() >= self.sweep_at {
            self.held.retain(|_, v| v.strong_count() > 0);
            self.sweep_at = SWEEP_FROM.max(self.held.len() * 2);
        }
        self.held.insert(key, Arc::downgrade(value));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A name finds its value while it is held, and nothing once it is not.
    #[test]
    fn a_name_lasts_as_long_as_what_it_names() {
        let names = WeakNames::default();
        let value = Arc::new(7);
        names.name("a", &value);
        assert_eq!(names.get(&"a").as_deref(), Some(&7));
        assert!(names.get(&"b").is_none());
        drop(value);
        assert!(names.get(&"a").is_none());
    }

    /// Everyone who asks for a name is given one value while it is held, and a
    /// new one after.
    #[test]
    fn a_name_is_made_once_while_it_is_held() {
        let names: WeakNames<_, Mutex<u32>> = WeakNames::default();
        let first = names.get_or_name("a");
        *first.lock().unwrap() = 5;
        let again = names.get_or_name("a");
        assert!(Arc::ptr_eq(&first, &again));
        drop((first, again));
        assert_eq!(*names.get_or_name("a").lock().unwrap(), 0);
    }

    /// Names of what has gone do not pile up, and those still held stay.
    #[test]
    fn the_gone_are_swept_and_the_held_stay() {
        let names = WeakNames::default();
        let kept = Arc::new(0);
        names.name(0, &kept);
        for i in 1..1_000 {
            names.name(i, &Arc::new(i));
        }
        assert!(names.0.lock().unwrap().held.len() <= SWEEP_FROM);
        assert_eq!(names.get(&0).as_deref(), Some(&0));
    }
}
