//! Every request being worked on this member, by thread
//! (`docs/fork_and_merge.md` §3): what has arrived on each, and whether a fork
//! is working it.
//!
//! **One fork a thread.** What arrives on a thread gathers over its burst
//! window ([`BURST_MS`], at most [`BURST_MAX_MS`]) and then begins a fork. A
//! line that arrives while that fork works is delivered into it as its next
//! line — the same conversation, one fork, one merge — and one that arrives as
//! it ends begins the next. A fork that fails before it has written anything
//! puts its lines back, and they begin another once [`retry_delay`] has passed.

use std::collections::{BTreeSet, HashMap};
use std::mem;
use std::sync::Mutex;

use tokio::task::AbortHandle;

use crate::engine::event::TalkLine;
use crate::engine::talk::clock::{retry_delay, BURST_MAX_MS, BURST_MS};

/// A thread, as the registry keys it: the character and the thread's id.
pub type Key = (u64, String);

/// What has arrived on a thread, ready for a fork to begin on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Begun {
    pub npc: u64,
    pub thread: String,
    /// Who it is with: a body id, or an account handle.
    pub member: String,
    pub lines: Vec<TalkLine>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum Phase {
    /// Nothing waiting, and no fork.
    #[default]
    Idle,
    /// Lines wait; a fork begins at `due_ms`.
    Gathering { first_ms: u64, due_ms: u64 },
    /// A fork is working the thread.
    Working,
}

#[derive(Default)]
struct Thread {
    member: String,
    phase: Phase,
    waiting: Vec<TalkLine>,
    /// Every line taken in, by seq: one arriving twice is taken once.
    seen: BTreeSet<u64>,
    /// Forks in a row that could not begin.
    failed: u32,
}

/// Every thread with a request on this member.
#[derive(Default)]
pub struct Forks {
    threads: Mutex<HashMap<Key, Thread>>,
    /// Each running fork, so a character put down cancels its forks before it
    /// is released.
    running: Mutex<HashMap<Key, AbortHandle>>,
}

impl Forks {
    pub fn new() -> Forks {
        Forks::default()
    }

    fn with<T>(&self, f: impl FnOnce(&mut HashMap<Key, Thread>) -> T) -> T {
        f(&mut self.threads.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Lines from `member` on `thread` arrived for `npc` at `now_ms`.
    pub fn arrive(&self, npc: u64, member: &str, thread: &str, lines: Vec<TalkLine>, now_ms: u64) {
        self.with(|threads| {
            let t = threads.entry((npc, thread.to_string())).or_default();
            t.member = member.to_string();
            let fresh: Vec<TalkLine> = lines.into_iter().filter(|l| t.seen.insert(l.seq)).collect();
            if fresh.is_empty() {
                return;
            }
            t.waiting.extend(fresh);
            t.waiting.sort_by_key(|l| l.seq);
            t.phase = match t.phase {
                Phase::Idle => Phase::Gathering {
                    first_ms: now_ms,
                    due_ms: now_ms + BURST_MS,
                },
                Phase::Gathering { first_ms, due_ms } => Phase::Gathering {
                    first_ms,
                    due_ms: due_ms.max((now_ms + BURST_MS).min(first_ms + BURST_MAX_MS)),
                },
                Phase::Working => Phase::Working,
            };
        });
    }

    /// The threads whose fork begins at `now_ms`, each now working — those of
    /// a character `held` holds wait.
    pub fn due(&self, now_ms: u64, held: impl Fn(u64) -> bool) -> Vec<Begun> {
        self.with(|threads| {
            let mut begun: Vec<Begun> = threads
                .iter_mut()
                .filter(|((npc, _), t)| {
                    matches!(t.phase, Phase::Gathering { due_ms, .. } if due_ms <= now_ms)
                        && !held(*npc)
                })
                .map(|((npc, thread), t)| {
                    t.phase = Phase::Working;
                    Begun {
                        npc: *npc,
                        thread: thread.clone(),
                        member: t.member.clone(),
                        lines: mem::take(&mut t.waiting),
                    }
                })
                .collect();
            begun.sort_by(|a, b| (a.npc, &a.thread).cmp(&(b.npc, &b.thread)));
            begun
        })
    }

    /// What arrived on `key`'s thread since its fork last looked: the fork's
    /// next line.
    pub fn take(&self, key: &Key) -> Vec<TalkLine> {
        self.with(|threads| {
            threads
                .get_mut(key)
                .map(|t| mem::take(&mut t.waiting))
                .unwrap_or_default()
        })
    }

    /// `key`'s fork has ended at `now_ms`: what arrived as it ended begins the
    /// next at once.
    pub fn end(&self, key: &Key, now_ms: u64) {
        self.with(|threads| {
            if let Some(t) = threads.get_mut(key) {
                t.failed = 0;
                t.phase = match t.waiting.is_empty() {
                    true => Phase::Idle,
                    false => Phase::Gathering {
                        first_ms: now_ms,
                        due_ms: now_ms,
                    },
                };
            }
        });
    }

    /// `key`'s fork could not begin: its `lines` go back ahead of what arrived
    /// since, and begin another once [`retry_delay`] has passed from `now_ms` —
    /// longer for each fork in a row that could not begin. Returns that wait.
    pub fn put_back(&self, key: &Key, mut lines: Vec<TalkLine>, now_ms: u64) -> u64 {
        self.with(|threads| {
            let t = threads.entry(key.clone()).or_default();
            lines.append(&mut t.waiting);
            lines.sort_by_key(|l| l.seq);
            lines.dedup_by_key(|l| l.seq);
            t.waiting = lines;
            let wait = retry_delay(t.failed);
            t.failed = t.failed.saturating_add(1);
            t.phase = Phase::Gathering {
                first_ms: now_ms,
                due_ms: now_ms + wait,
            };
            wait
        })
    }

    /// Whether any of `npc`'s threads has a fork working it.
    pub fn working(&self, npc: u64) -> bool {
        self.with(|threads| {
            threads
                .iter()
                .any(|((n, _), t)| *n == npc && t.phase == Phase::Working)
        })
    }

    /// `key`'s fork is running as `fork`.
    pub fn running(&self, key: Key, fork: AbortHandle) {
        self.running
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, fork);
    }

    /// `key`'s fork is over.
    pub fn ran(&self, key: &Key) {
        self.running
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key);
    }

    /// Put `npc`'s requests down: its running forks are cancelled, the
    /// character leaves this member, and whoever holds it next rescans what
    /// waits for it.
    pub fn forget(&self, npc: u64) {
        let mut running = self.running.lock().unwrap_or_else(|e| e.into_inner());
        running.retain(|(n, _), fork| {
            if *n == npc {
                fork.abort();
            }
            *n != npc
        });
        drop(running);
        self.with(|threads| threads.retain(|(n, _), _| *n != npc));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::talk::clock::RETRY_FIRST_MS;

    const DM: &str = "dm:npc-1:u_john";

    fn line(seq: u64, text: &str) -> TalkLine {
        TalkLine {
            seq,
            from: "u_john".into(),
            name: "John".into(),
            text: text.into(),
            account: Some("u_john".into()),
            at_ms: 0,
        }
    }

    fn key() -> Key {
        (1, DM.to_string())
    }

    fn seqs(lines: &[TalkLine]) -> Vec<u64> {
        lines.iter().map(|l| l.seq).collect()
    }

    fn free(_: u64) -> bool {
        false
    }

    /// **A burst begins one fork**, with every line of it.
    #[test]
    fn a_burst_begins_one_fork_with_every_line() {
        let f = Forks::new();
        f.arrive(1, "u_john", DM, vec![line(1, "hi")], 0);
        f.arrive(1, "u_john", DM, vec![line(2, "lights?")], 1_000);
        assert!(f.due(1_000 + BURST_MS - 1, free).is_empty());
        let begun = f.due(1_000 + BURST_MS, free);
        assert_eq!(begun.len(), 1);
        assert_eq!(seqs(&begun[0].lines), [1, 2]);
        assert_eq!(begun[0].member, "u_john");
        assert!(f.working(1));
        assert!(f.due(u64::MAX, free).is_empty(), "one fork a thread");
    }

    /// **A line arriving while the fork works is that fork's next line**, and
    /// one already taken is not taken again.
    #[test]
    fn what_arrives_while_a_fork_works_is_delivered_into_it() {
        let f = Forks::new();
        f.arrive(1, "u_john", DM, vec![line(1, "hi")], 0);
        f.due(BURST_MS, free);
        f.arrive(
            1,
            "u_john",
            DM,
            vec![line(1, "hi"), line(2, "and the kitchen")],
            5_000,
        );
        assert!(f.due(u64::MAX, free).is_empty());
        assert_eq!(seqs(&f.take(&key())), [2]);
        assert!(f.take(&key()).is_empty());
        f.end(&key(), 9_000);
        assert!(!f.working(1));
        assert!(f.due(u64::MAX, free).is_empty(), "nothing waits");
    }

    /// A line that arrives as the fork ends begins the next at once.
    #[test]
    fn a_line_left_when_a_fork_ends_begins_the_next() {
        let f = Forks::new();
        f.arrive(1, "u_john", DM, vec![line(1, "hi")], 0);
        f.due(BURST_MS, free);
        f.arrive(1, "u_john", DM, vec![line(2, "one more thing")], 5_000);
        f.end(&key(), 6_000);
        let next = f.due(6_000, free);
        assert_eq!(seqs(&next[0].lines), [2]);
    }

    /// **A held character's requests wait**; nothing is lost while it is.
    #[test]
    fn a_held_characters_requests_wait() {
        let f = Forks::new();
        f.arrive(1, "u_john", DM, vec![line(1, "hi")], 0);
        assert!(f.due(BURST_MS, |npc| npc == 1).is_empty());
        assert_eq!(seqs(&f.due(BURST_MS, free)[0].lines), [1]);
    }

    /// **A line is never lost to a fork that could not begin**, and each such
    /// fork in a row waits longer.
    #[test]
    fn a_fork_that_could_not_begin_puts_its_lines_back() {
        let f = Forks::new();
        f.arrive(1, "u_john", DM, vec![line(1, "hi")], 0);
        let begun = f.due(BURST_MS, free).remove(0);
        f.arrive(1, "u_john", DM, vec![line(2, "hello?")], 100);
        let wait = f.put_back(&key(), begun.lines, 5_000);
        assert_eq!(wait, RETRY_FIRST_MS);
        assert!(f.due(5_000 + wait - 1, free).is_empty());
        let again = f.due(5_000 + wait, free).remove(0);
        assert_eq!(seqs(&again.lines), [1, 2]);
        assert_eq!(f.put_back(&key(), again.lines, 20_000), 2 * RETRY_FIRST_MS);
    }

    #[test]
    fn a_character_put_down_forgets_its_requests() {
        let f = Forks::new();
        f.arrive(1, "u_john", DM, vec![line(1, "x")], 0);
        f.arrive(2, "u_john", "dm:npc-2:u_john", vec![line(1, "y")], 0);
        f.forget(1);
        let due = f.due(BURST_MS, free);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].npc, 2);
    }
}
