//! Each client's conversation with the assistant, kept by the gateway: its
//! variant and how many turns it has had. A conversation is at most
//! [`MOST_TURNS`] turns, and is forgotten after [`FORGOTTEN_AFTER`] quiet; at
//! most [`MOST_TALKS`] are kept.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::script::Variant;
use crate::guard::bans::Key;

/// The most turns in a conversation.
pub const MOST_TURNS: usize = 12;
/// A conversation with no message for this long is forgotten.
pub const FORGOTTEN_AFTER: Duration = Duration::from_secs(30 * 60);
/// The most conversations kept; past it the quietest goes.
pub const MOST_TALKS: usize = 1_000;

struct Talk {
    variant: Variant,
    turns: usize,
    last: Instant,
}

/// A turn of a conversation: its variant, and which turn it is, from 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Turn {
    pub variant: Variant,
    pub turn: usize,
}

#[derive(Default)]
pub struct Talks {
    open: Mutex<HashMap<Key, Talk>>,
}

impl Talks {
    fn lock(&self) -> MutexGuard<'_, HashMap<Key, Talk>> {
        self.open.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `key`'s next turn at `now`, opening its conversation — its variant from
    /// `fresh` — when it has none; `None` once it has had its
    /// [`MOST_TURNS`].
    pub fn next(&self, key: Key, now: Instant, fresh: impl FnOnce() -> Variant) -> Option<Turn> {
        let mut open = self.lock();
        if !open.contains_key(&key) && open.len() >= MOST_TALKS {
            if let Some(quietest) = open.iter().min_by_key(|(_, t)| t.last).map(|(k, _)| *k) {
                open.remove(&quietest);
            }
        }
        let talk = open.entry(key).or_insert_with(|| Talk {
            variant: fresh(),
            turns: 0,
            last: now,
        });
        talk.last = now;
        if talk.turns >= MOST_TURNS {
            return None;
        }
        talk.turns += 1;
        Some(Turn {
            variant: talk.variant,
            turn: talk.turns,
        })
    }

    /// Forget every conversation quiet for [`FORGOTTEN_AFTER`] at `now`.
    pub fn sweep(&self, now: Instant) {
        self.lock()
            .retain(|_, t| now.duration_since(t.last) < FORGOTTEN_AFTER);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A conversation counts its turns and keeps the variant it opened
    /// with**; after twelve it has ended.
    #[test]
    fn a_conversation_counts_its_turns_and_ends() {
        let t = Talks::default();
        let key = Key::V4(9);
        let now = Instant::now();
        assert_eq!(
            t.next(key, now, || Variant::Open),
            Some(Turn {
                variant: Variant::Open,
                turn: 1
            })
        );
        let second = t.next(key, now, || Variant::Cover).unwrap();
        assert_eq!(
            (second.variant, second.turn),
            (Variant::Open, 2),
            "the variant is the conversation's"
        );
        for _ in 2..MOST_TURNS {
            assert!(t.next(key, now, || Variant::Open).is_some());
        }
        assert_eq!(t.next(key, now, || Variant::Open), None);
    }

    /// **A quiet conversation is forgotten**, and begins again.
    #[test]
    fn a_quiet_conversation_is_forgotten() {
        let t = Talks::default();
        let key = Key::V4(1);
        let now = Instant::now();
        t.next(key, now, || Variant::Open);
        t.sweep(now + FORGOTTEN_AFTER);
        assert_eq!(t.next(key, now, || Variant::Open).unwrap().turn, 1);
    }
}
