//! How many deceived responses may be held open (`docs/gateway_deception.md`
//! §4): a few per client and a few hundred in all, so a scanner opening
//! thousands costs the machine nothing past them.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::guard::bans::Key;

/// Deceived responses in flight per client.
pub const PER_CLIENT: u32 = 4;
/// Deceived responses in flight in all.
pub const IN_ALL: u32 = 256;

#[derive(Default)]
struct Counts {
    all: u32,
    per: HashMap<Key, u32>,
}

/// The responses in flight.
#[derive(Clone, Default)]
pub struct Caps {
    counts: Arc<Mutex<Counts>>,
}

impl Caps {
    fn lock(&self) -> MutexGuard<'_, Counts> {
        self.counts.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A place for one more of `key`'s responses, held until dropped; `None`
    /// past either cap.
    pub fn take(&self, key: Key) -> Option<Held> {
        let mut c = self.lock();
        let mine = c.per.get(&key).copied().unwrap_or(0);
        if c.all >= IN_ALL || mine >= PER_CLIENT {
            return None;
        }
        c.all += 1;
        c.per.insert(key, mine + 1);
        Some(Held {
            caps: self.clone(),
            key,
        })
    }

    /// Responses in flight in all.
    #[cfg(test)]
    pub fn in_flight(&self) -> u32 {
        self.lock().all
    }
}

/// One deceived response's place, given back when it ends.
pub struct Held {
    caps: Caps,
    key: Key,
}

impl Drop for Held {
    fn drop(&mut self) {
        let mut c = self.caps.lock();
        c.all = c.all.saturating_sub(1);
        match c.per.get(&self.key).copied() {
            Some(n) if n > 1 => {
                c.per.insert(self.key, n - 1);
            }
            _ => {
                c.per.remove(&self.key);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Four a client, given back as each ends.**
    #[test]
    fn a_client_holds_at_most_four_at_once() {
        let caps = Caps::default();
        let a = Key::V4(7);
        let held: Vec<Held> = (0..PER_CLIENT).map(|_| caps.take(a).unwrap()).collect();
        assert!(caps.take(a).is_none());
        assert!(caps.take(Key::V4(8)).is_some(), "another client is apart");
        drop(held);
        assert_eq!(caps.in_flight(), 0);
        assert!(caps.take(a).is_some());
    }

    /// **Never more than the cap in all**, however many clients.
    #[test]
    fn no_more_than_the_cap_are_held_in_all() {
        let caps = Caps::default();
        let held: Vec<Held> = (0..IN_ALL)
            .map(|i| caps.take(Key::V4(i)).unwrap())
            .collect();
        assert!(caps.take(Key::V4(IN_ALL + 1)).is_none());
        drop(held);
        assert!(caps.take(Key::V4(IN_ALL + 1)).is_some());
    }
}
