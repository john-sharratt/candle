//! The forward queue (`docs/static_placement.md` §3.4): a unit that fits on no
//! eligible card waits here, before it is forwarded to any member, most urgent
//! first and then oldest first, until a card has room — released whenever a
//! card's count falls or a `CAPACITY` arrives. A client's conversation turn and
//! a client's draw wait as long as their client does; any other unit until
//! [`HOLD`] has passed.

use std::time::Duration;

use tokio::sync::oneshot;
// The runtime's clock, which the hold's timeout keeps too: a unit's wait is
// measured on the clock its hold runs out on.
use tokio::time::Instant;

use super::load::Picked;
use super::registry::LATENCY_APP;
use crate::dispatch::Dispatch;

/// How long a unit that is neither a client's conversation turn nor a client's
/// draw waits for room in the forward queue before it is answered `503`: the
/// queue's capacity wait.
pub const HOLD: Duration = Duration::from_secs(30);

/// How long a draw waiting for its card's turns to end holds that card
/// (`docs/static_placement.md` §4). A conversation whose claim the card holds
/// still lands there between its tool rounds (rule 1), so the turns there may
/// never all end; past this the draw takes its card as it stands.
pub const RESERVE_FOR: Duration = Duration::from_secs(60);

/// How urgent a waiting unit is, most urgent first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Urgency {
    /// A person is waiting on it as it runs: every zend request — a live chat,
    /// a passthrough or MCP conversation — and a member's ask for a peer (a
    /// draw's content check).
    Latency,
    /// Every other request.
    Deadline,
}

impl Urgency {
    pub fn of(app: &str, sender: Option<u64>) -> Urgency {
        if app == LATENCY_APP || sender.is_some() {
            Urgency::Latency
        } else {
            Urgency::Deadline
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Urgency::Latency => "latency",
            Urgency::Deadline => "deadline",
        }
    }
}

/// The header a request names the machine it would rather run on in, by its host
/// name in any case (`docs/static_placement.md` §3.2). A preference and not an
/// address: a machine without room, or gone, is passed over.
pub const PREFER_HOST_HEADER: &str = "x-tokera-prefer-host";

/// What a unit asks to be placed by: the same as [`super::Hub::pick_from`]'s
/// arguments, kept so the unit can be placed again as it waits.
#[derive(Debug, Clone)]
pub struct Placing {
    /// The gateway's id for the request, which every placement line names
    /// (`docs/cooperative_admission.md` §4.6).
    pub req: u64,
    pub app: String,
    pub dispatch: Dispatch,
    pub draw: Option<u64>,
    pub key: Option<String>,
    pub pinned: Option<u64>,
    /// The member that sent it up asking for a peer.
    pub sender: Option<u64>,
    /// The route it matched, which an `Any` request goes only to a member
    /// declaring ([`super::registry::Registry::declaring`]).
    pub route: Option<RouteAt>,
    /// The machine it would rather run on ([`PREFER_HOST_HEADER`]).
    pub prefer_host: Option<String>,
}

/// A request's method and path, as a member's table is matched with them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteAt {
    pub method: String,
    pub path: String,
}

/// One waiting unit.
pub(super) struct Waiter {
    pub seq: u64,
    pub urgency: Urgency,
    pub since: Instant,
    pub ask: Placing,
    pub tx: oneshot::Sender<Picked>,
}

/// The units waiting at this gateway.
#[derive(Default)]
pub(super) struct Queue {
    waiters: Vec<Waiter>,
    next: u64,
}

impl Queue {
    /// Queue `ask`; its sequence number names it to [`Self::forget`].
    pub fn push(&mut self, ask: Placing, now: Instant, tx: oneshot::Sender<Picked>) -> u64 {
        self.next += 1;
        let seq = self.next;
        self.waiters.push(Waiter {
            seq,
            urgency: Urgency::of(&ask.app, ask.sender),
            since: now,
            ask,
            tx,
        });
        seq
    }

    /// Drop unit `seq`; whether it was still waiting.
    pub fn forget(&mut self, seq: u64) -> bool {
        let before = self.waiters.len();
        self.waiters.retain(|w| w.seq != seq);
        self.waiters.len() != before
    }

    /// The sequence numbers of every waiting unit whose client still waits,
    /// most urgent first and then oldest first; those whose client went away
    /// are dropped. The caller [`take`](Self::take)s each in turn, so that the
    /// units still waiting go on holding what they hold while it is placed, and
    /// puts back with [`Self::keep`] each one it could not place.
    pub fn order(&mut self) -> Vec<u64> {
        self.waiters.retain(|w| !w.tx.is_closed());
        let mut order: Vec<(Urgency, u64)> =
            self.waiters.iter().map(|w| (w.urgency, w.seq)).collect();
        order.sort();
        order.into_iter().map(|(_, seq)| seq).collect()
    }

    /// Take unit `seq` out of the queue, to place it.
    pub fn take(&mut self, seq: u64) -> Option<Waiter> {
        let at = self.waiters.iter().position(|w| w.seq == seq)?;
        Some(self.waiters.remove(at))
    }

    /// Put `waiter` back, still waiting.
    pub fn keep(&mut self, waiter: Waiter) {
        self.waiters.push(waiter);
    }

    /// What each unit still waiting asks, its client still there.
    pub fn waiting(&self) -> impl Iterator<Item = &Placing> {
        self.waiters
            .iter()
            .filter(|w| !w.tx.is_closed())
            .map(|w| &w.ask)
    }

    pub fn len(&self) -> usize {
        self.waiters.len()
    }
}

/// The route that starts a conversation's turn: zend's chat completions, which
/// streams the turn for as long as it decodes. Every other route under a
/// conversation — its journal, its uploads, a diag run — is not a turn.
pub const TURN_ROUTE: (&str, &str) = ("POST", "/v1/chat/completions");

impl Placing {
    /// Whether this unit waits as long as its client does
    /// (`docs/static_placement.md` §3.4): a client's conversation turn — the
    /// turn route ([`TURN_ROUTE`]) of zend — or a client's draw. A member's own
    /// ask for a peer, an MCP tool call, a read under a conversation or any
    /// other request has no person waiting on a turn behind it, and is held
    /// [`HOLD`] at most.
    pub fn waits_for_its_client(&self) -> bool {
        let turn = self.app == LATENCY_APP
            && self
                .route
                .as_ref()
                .is_some_and(|at| (at.method.as_str(), at.path.as_str()) == TURN_ROUTE);
        self.sender.is_none() && (self.draw.is_some() || turn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(app: &str, sender: Option<u64>) -> Placing {
        Placing {
            req: 0,
            app: app.into(),
            dispatch: Dispatch::Best,
            draw: None,
            key: None,
            pinned: None,
            sender,
            route: None,
            prefer_host: None,
        }
    }

    /// **Latency first, then arrival**: a zend request and a member's ask for a
    /// peer go ahead of an npcd request queued before them; within a class,
    /// the older first. A client that went away is dropped, and a unit
    /// forgotten is gone.
    #[test]
    fn latency_first_then_oldest_first() {
        let mut q = Queue::default();
        let now = Instant::now();
        let (tx1, _rx1) = oneshot::channel();
        let (tx2, _rx2) = oneshot::channel();
        let (tx3, _rx3) = oneshot::channel();
        let (tx4, rx4) = oneshot::channel();
        let (tx5, _rx5) = oneshot::channel();
        let npcd = q.push(ask("npcd", None), now, tx1);
        let chat = q.push(ask("zend", None), now, tx2);
        let check = q.push(ask("npcd", Some(9)), now, tx3);
        let gone = q.push(ask("zend", None), now, tx4);
        let late = q.push(ask("npcd", None), now, tx5);
        drop(rx4);
        assert!(q.forget(late));
        assert!(!q.forget(late), "already gone");
        let order = q.order();
        assert_eq!(order, vec![chat, check, npcd]);
        assert!(!order.contains(&gone), "its client went away");
        assert_eq!(q.len(), 3, "ordered, not taken");
        assert_eq!(q.waiting().count(), 3);
        let first = q.take(chat).unwrap();
        assert_eq!(first.urgency, Urgency::Latency);
        assert_eq!(q.len(), 2, "taken");
        assert!(q.take(chat).is_none(), "already taken");
        q.keep(first);
        assert_eq!(q.len(), 3, "kept");
    }
}
