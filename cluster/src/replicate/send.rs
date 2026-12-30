//! This member's own events going out (§6.3, §6.4).
//!
//! The log is the source of truth: the outbox holds `oseq`s only, and an event
//! is read from the store when it is sent. Each event is unsent, queued on a
//! socket, in flight on it, or received once that socket's gateway receipts
//! it; a socket that drops sends everything not receipted back to unsent.
//!
//! **Which socket.** A request served off a socket flushes before its
//! response ends ([`Replicator::flush`]): every event still unsent goes on the
//! request's own socket, ahead of the response's last bytes, and an event
//! that already left on another socket is waited for until that gateway has
//! receipted it. Every other event is dealt round robin across the admitted
//! sockets, one whole event at a time, once it has waited [`GRACE`] for a
//! request to take it.

use std::pin::pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::time::{sleep, timeout_at};

use super::replicator::{Phase, Replicator};
use crate::delivery::SocketId;
use crate::session::SessionHandle;

/// An own event taken for a socket: its `oseq`, the session, and the session's
/// writer.
type Pick = (u64, SocketId, SessionHandle);

/// How long a fresh event waits for the request that wrote it to take it
/// onto its own socket before the round robin sends it.
pub const GRACE: Duration = Duration::from_millis(100);

/// The most events read and sent in one pass.
const BATCH: usize = 1024;

/// How long a request's flush takes at most, once its records are written: for
/// sending what is unsent, and for the receipts of what left on other sockets.
/// Past it the response ends, and the round robin sends the rest.
pub const FLUSH_WAIT: Duration = Duration::from_secs(2);

impl Replicator {
    /// The tap: own record `oseq` is written and may be sent.
    pub(super) fn tapped(&self, oseq: u64) {
        {
            let mut s = self.state();
            s.outbox.written(oseq);
            s.fresh.insert(oseq, Instant::now());
            s.ack_dirty = true;
        }
        self.send_wake.notify_one();
    }

    /// The round-robin sender: on every tap, and every [`GRACE`].
    pub(super) async fn sender(self: Arc<Self>) {
        loop {
            tokio::select! {
                _ = self.send_wake.notified() => {}
                _ = sleep(GRACE) => {}
            }
            while self.send_unsent(None).await == BATCH {}
        }
    }

    /// Send unsent events: with `on = Some((c, through))`, every one through
    /// `through` on socket `c`; otherwise every one past its grace, round
    /// robin. Returns how many were taken.
    async fn send_unsent(self: &Arc<Self>, on: Option<(usize, u64)>) -> usize {
        let picks = {
            let mut s = self.state();
            if matches!(s.phase, Phase::Rejoining | Phase::Reloading) && on.is_none() {
                return 0;
            }
            let sockets = s.admitted();
            if sockets.is_empty() {
                return 0;
            }
            let now = Instant::now();
            let due: Vec<u64> = s
                .outbox
                .unsent()
                .filter(|o| match on {
                    Some((_, through)) => *o <= through,
                    None => s.fresh.get(o).is_none_or(|at| now >= *at + GRACE),
                })
                .take(BATCH)
                .collect();
            let mut picks = Vec::with_capacity(due.len());
            for oseq in due {
                let (c, handle) = match on {
                    Some((c, _)) => match s.sockets[c].clone() {
                        Some(h) => (c, h),
                        None => return 0,
                    },
                    None => {
                        s.rr = (s.rr + 1) % sockets.len();
                        sockets[s.rr].clone()
                    }
                };
                // The session's own id: a write that completes after it
                // dropped names it, and leaves the event owed.
                let id = s.socket_ids[c];
                s.outbox.queue(oseq, id);
                // Not fresh: owed again after a socket dropped or the process
                // restarted.
                if s.fresh.remove(&oseq).is_none() {
                    s.stats.resent += 1;
                }
                picks.push((oseq, id, handle));
            }
            picks
        };
        let taken = picks.len();
        if taken == 0 {
            return 0;
        }
        // A task of its own: the caller may be a response whose client hangs
        // up, dropped at this wait, and events queued but never handed over
        // would stay so for as long as the session lives.
        let _ = tokio::spawn(self.clone().hand_over(picks)).await;
        taken
    }

    /// Everything queued or in flight on `socket`, handed to its writer
    /// `handle` once more: what a stall of its receipts does first
    /// (`receipt_watch`). A receiver skips the ones it already holds.
    pub(super) fn send_again(self: &Arc<Self>, socket: SocketId, handle: SessionHandle) {
        let picks: Vec<Pick> = {
            let mut s = self.state();
            let on = s.outbox.on_socket(socket);
            s.stats.resent += on.len() as u64;
            on.into_iter()
                .map(|oseq| (oseq, socket, handle.clone()))
                .collect()
        };
        tokio::spawn(self.clone().hand_over(picks));
    }

    /// Read `picks`' events from the store and hand each to its socket's
    /// writer.
    async fn hand_over(self: Arc<Self>, picks: Vec<Pick>) {
        let queued: Vec<(u64, SocketId)> = picks.iter().map(|(o, id, _)| (*o, *id)).collect();
        let store = self.store.clone();
        let node = self.node;
        // All in one read: one record a turn on the log waited each time behind
        // whatever held it, and a member sent slower than it wrote.
        let read = tokio::task::spawn_blocking(move || {
            let oseqs: Vec<u64> = picks.iter().map(|(oseq, ..)| *oseq).collect();
            let events = store.read_many(node, &oseqs);
            picks
                .into_iter()
                .zip(events)
                .map(|((oseq, id, h), bytes)| (oseq, id, h, bytes))
                .collect::<Vec<_>>()
        })
        .await;
        let read = match read {
            Ok(read) => read,
            Err(e) => {
                tracing::error!(
                    events = queued.len(),
                    "reading own events to send failed: they are owed again: {e}"
                );
                let mut s = self.state();
                for (oseq, id) in queued {
                    s.outbox.unqueue(oseq, id);
                }
                return;
            }
        };
        for (oseq, id, handle, bytes) in read {
            let Some(bytes) = bytes else {
                // Maintenance dropped it as superseded: what superseded it is
                // sent instead, and a catch-up records this one as gone.
                self.state().outbox.forget(oseq);
                continue;
            };
            match handle.event(node, oseq, &bytes, None, false) {
                Ok(written) => {
                    let me = self.clone();
                    tokio::spawn(async move {
                        let written = written.await;
                        let received = match written {
                            Ok(frame) => me.state().outbox.sent(oseq, id, frame),
                            Err(_) => {
                                me.state().outbox.unqueue(oseq, id);
                                false
                            }
                        };
                        // Its receipt came first and woke nobody for it.
                        if received {
                            me.receipts.notify_waiters();
                        }
                    });
                }
                Err(_) => self.state().outbox.unqueue(oseq, id),
            }
        }
    }

    /// Before the response to a request served off socket `c` ends: every
    /// record the store had queued is written, every own event still unsent
    /// goes on `c`, and every one that left on another socket is receipted
    /// there — or [`FLUSH_WAIT`] passes (§6.4).
    pub async fn flush(self: &Arc<Self>, c: usize) {
        let store = self.store.clone();
        let Ok(through) = tokio::task::spawn_blocking(move || {
            store.wait_written(store.ticket());
            store.own_through()
        })
        .await
        else {
            return;
        };
        // One deadline for the sending and the receipts: a member behind on its
        // outbox (a sweep's re-emitted records, a re-read repository) would
        // otherwise hold every response until all of it had gone.
        let deadline = tokio::time::Instant::now() + FLUSH_WAIT;
        let sending = async { while self.send_unsent(Some((c, through))).await == BATCH {} };
        if timeout_at(deadline, sending).await.is_err() {
            return;
        }
        loop {
            // Registered before the look, so a receipt between the two still
            // wakes it.
            let receipted = self.receipts.notified();
            let mut receipted = pin!(receipted);
            receipted.as_mut().enable();
            let owed = {
                let s = self.state();
                s.outbox.owed_elsewhere(through, s.socket_ids[c])
            };
            if !owed {
                return;
            }
            if timeout_at(deadline, receipted).await.is_err() {
                return;
            }
        }
    }
}
