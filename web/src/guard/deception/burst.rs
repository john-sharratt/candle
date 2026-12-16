//! A client past its held answers (`caps`) is still answered — at once, its
//! fake whole, no connection held (`docs/gateway_deception.md` §4) — so a
//! scanner that fires its whole list together still takes canaries and the
//! trail away. Those answers are bounded too: [`PER_SECOND`] a client.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use crate::guard::bans::Key;

/// Instant answers a client gets in one second; past them, a plain refusal.
pub const PER_SECOND: u32 = 20;
/// Clients counted before the counts of past seconds are let go.
const PRUNE_AT: usize = 10_000;

#[derive(Default)]
pub struct Burst {
    counts: Mutex<HashMap<Key, (u64, u32)>>,
}

impl Burst {
    fn lock(&self) -> MutexGuard<'_, HashMap<Key, (u64, u32)>> {
        self.counts.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether `key` may have one more instant answer in second `second`.
    pub fn take(&self, key: Key, second: u64) -> bool {
        let mut counts = self.lock();
        if counts.len() >= PRUNE_AT {
            counts.retain(|_, (s, _)| *s == second);
        }
        let c = counts.entry(key).or_insert((second, 0));
        if c.0 != second {
            *c = (second, 0);
        }
        if c.1 >= PER_SECOND {
            return false;
        }
        c.1 += 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Twenty a second a client**, counted afresh each second; another
    /// client is apart.
    #[test]
    fn twenty_a_second_a_client() {
        let b = Burst::default();
        let a = Key::V4(1);
        for _ in 0..PER_SECOND {
            assert!(b.take(a, 7));
        }
        assert!(!b.take(a, 7));
        assert!(b.take(Key::V4(2), 7));
        assert!(b.take(a, 8));
    }

    /// The counts kept are bounded: past seconds are let go.
    #[test]
    fn the_counts_kept_are_bounded() {
        let b = Burst::default();
        for i in 0..PRUNE_AT as u32 {
            b.take(Key::V4(i), 1);
        }
        b.take(Key::V4(u32::MAX), 2);
        assert_eq!(b.lock().len(), 1);
    }
}
