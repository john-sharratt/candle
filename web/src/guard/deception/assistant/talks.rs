//! Each client's conversation with the assistant, kept by the gateway — the
//! history an agent sends back is never trusted. A conversation is at most
//! [`MOST_TURNS`] exchanges, takes one message at a time, and is forgotten
//! after [`FORGOTTEN_AFTER`] quiet; at most [`MOST_TALKS`] are kept.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::prompt::Variant;
use crate::guard::bans::Key;

/// The most exchanges in a conversation.
pub const MOST_TURNS: usize = 12;
/// A conversation with no message for this long is forgotten.
pub const FORGOTTEN_AFTER: Duration = Duration::from_secs(30 * 60);
/// The most conversations kept; past it the quietest idle one goes.
pub const MOST_TALKS: usize = 1_000;

/// One exchange: what the agent said, and the assistant's answer.
pub type Exchange = (String, String);

struct Talk {
    variant: Variant,
    refn: String,
    exchanges: Vec<Exchange>,
    busy: bool,
    last: Instant,
}

/// A conversation as a turn begins it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snapshot {
    pub variant: Variant,
    pub refn: String,
    pub exchanges: Vec<Exchange>,
}

/// Whether a turn may begin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Begun {
    Go(Snapshot),
    /// The conversation has had its [`MOST_TURNS`].
    Ended,
    /// A message of this client's is still being answered.
    Busy,
}

#[derive(Default)]
pub struct Talks {
    open: Mutex<HashMap<Key, Talk>>,
}

impl Talks {
    fn lock(&self) -> MutexGuard<'_, HashMap<Key, Talk>> {
        self.open.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Begin a turn of `key`'s conversation at `now`, opening one — its
    /// variant and reference from `fresh` — when it has none.
    pub fn begin(
        &self,
        key: Key,
        now: Instant,
        fresh: impl FnOnce() -> (Variant, String),
    ) -> Begun {
        let mut open = self.lock();
        if !open.contains_key(&key) && open.len() >= MOST_TALKS {
            let quietest = open
                .iter()
                .filter(|(_, t)| !t.busy)
                .min_by_key(|(_, t)| t.last)
                .map(|(k, _)| *k);
            match quietest {
                Some(k) => {
                    open.remove(&k);
                }
                None => return Begun::Busy,
            }
        }
        let talk = open.entry(key).or_insert_with(|| {
            let (variant, refn) = fresh();
            Talk {
                variant,
                refn,
                exchanges: Vec::new(),
                busy: false,
                last: now,
            }
        });
        if talk.exchanges.len() >= MOST_TURNS {
            return Begun::Ended;
        }
        if talk.busy {
            return Begun::Busy;
        }
        talk.busy = true;
        talk.last = now;
        Begun::Go(Snapshot {
            variant: talk.variant,
            refn: talk.refn.clone(),
            exchanges: talk.exchanges.clone(),
        })
    }

    /// End `key`'s turn at `now`, keeping its exchange when it was answered.
    pub fn finish(&self, key: Key, answered: Option<Exchange>, now: Instant) {
        if let Some(talk) = self.lock().get_mut(&key) {
            talk.busy = false;
            talk.last = now;
            talk.exchanges.extend(answered);
        }
    }

    /// Forget every idle conversation quiet for [`FORGOTTEN_AFTER`] at `now`.
    pub fn sweep(&self, now: Instant) {
        self.lock()
            .retain(|_, t| t.busy || now.duration_since(t.last) < FORGOTTEN_AFTER);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh() -> (Variant, String) {
        (Variant::Open, "r1".into())
    }

    fn snapshot(b: Begun) -> Snapshot {
        match b {
            Begun::Go(s) => s,
            other => panic!("{other:?}"),
        }
    }

    /// **A conversation keeps its exchanges, one message at a time**, and
    /// keeps the variant and reference it opened with.
    #[test]
    fn a_conversation_keeps_its_exchanges_one_at_a_time() {
        let t = Talks::default();
        let key = Key::V4(9);
        let now = Instant::now();
        let s = snapshot(t.begin(key, now, fresh));
        assert_eq!(
            (s.variant, s.refn.as_str(), s.exchanges.len()),
            (Variant::Open, "r1", 0)
        );
        assert_eq!(t.begin(key, now, fresh), Begun::Busy);
        t.finish(key, Some(("hi".into(), "hello".into())), now);
        let s = snapshot(t.begin(key, now, || (Variant::Cover, "r2".into())));
        assert_eq!(
            s.variant,
            Variant::Open,
            "the variant is the conversation's"
        );
        assert_eq!(s.exchanges, [("hi".to_string(), "hello".to_string())]);
        // An unanswered turn keeps nothing, and frees the next.
        t.finish(key, None, now);
        assert_eq!(snapshot(t.begin(key, now, fresh)).exchanges.len(), 1);
    }

    /// **Twelve exchanges, then the conversation has ended.**
    #[test]
    fn twelve_exchanges_then_it_has_ended() {
        let t = Talks::default();
        let key = Key::V4(9);
        let now = Instant::now();
        for _ in 0..MOST_TURNS {
            snapshot(t.begin(key, now, fresh));
            t.finish(key, Some(("q".into(), "a".into())), now);
        }
        assert_eq!(t.begin(key, now, fresh), Begun::Ended);
    }

    /// **A quiet conversation is forgotten; one being answered is not.**
    #[test]
    fn a_quiet_conversation_is_forgotten() {
        let t = Talks::default();
        let (idle, busy) = (Key::V4(1), Key::V4(2));
        let now = Instant::now();
        snapshot(t.begin(idle, now, fresh));
        t.finish(idle, Some(("q".into(), "a".into())), now);
        snapshot(t.begin(busy, now, fresh));
        t.sweep(now + FORGOTTEN_AFTER);
        assert_eq!(snapshot(t.begin(idle, now, fresh)).exchanges.len(), 0);
        assert_eq!(t.begin(busy, now, fresh), Begun::Busy);
    }
}
