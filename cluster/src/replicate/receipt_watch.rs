//! Whether a member's own events stopped being receipted (§6.3). Looked at
//! once a second, the watch follows **one event**: the oldest queued or in
//! flight. Each time that one is receipted, or its socket drops, it takes the
//! oldest then. An event it has followed for [`STALL`] is stuck, whatever goes
//! out and is receipted around it: how many are in flight says nothing, since
//! a few stuck ones stand under a count that rises and falls with the traffic.
//!
//! **A stall sends the socket's events again, on the socket they are on.** The
//! session carries every reply streaming over it as well, and closing it ends
//! them all — thirty-two at once on BlackWorld (2026-12-29), over events that
//! had only been lost between being taken for the socket and being written to
//! it. Sent again they are receipted within a round trip.
//!
//! **Stuck a [`STALL`] longer, the session is closed.** A socket whose gateway
//! stops taking events in can stay alive — its pings answered, its other
//! frames carried — so nothing on either end ever drops it: an internet outage
//! left 53 events so for as long as the member ran, and every reading waiting
//! on them with them. Closed, its events go back to unsent and the dial loop
//! admits a fresh session that sends them.

use std::time::{Duration, Instant};

use crate::delivery::{EventState, Outbox, SocketId};

/// How long one event may go without a receipt before it is stuck, and how
/// long after each step taken for it before the next.
pub const STALL: Duration = Duration::from_secs(60);

/// What a stall asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Remedy {
    /// Send everything on the socket again.
    SendAgain,
    /// That was done, and the event is stuck still: close the session.
    Close,
}

/// The event a stall is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stuck {
    pub oseq: u64,
    pub socket: SocketId,
    pub secs: u64,
}

/// What one look says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seen {
    /// Nothing worth a line.
    Quiet,
    Stalled(Stuck, Remedy),
    /// An event that was stuck was receipted, or its socket dropped.
    Resumed(Stuck),
}

#[derive(Debug, Clone, Copy)]
struct Followed {
    oseq: u64,
    socket: SocketId,
    since: Instant,
    /// How many steps were taken for it.
    steps: u32,
}

impl Followed {
    fn stuck(&self, now: Instant) -> Stuck {
        Stuck {
            oseq: self.oseq,
            socket: self.socket,
            secs: now.duration_since(self.since).as_secs(),
        }
    }
}

#[derive(Debug, Default)]
pub struct ReceiptWatch {
    followed: Option<Followed>,
}

impl ReceiptWatch {
    /// `outbox` as it stands at `now`.
    pub fn observe(&mut self, outbox: &Outbox, now: Instant) -> Seen {
        let Some(f) = self.followed.as_mut() else {
            self.follow_oldest(outbox, now);
            return Seen::Quiet;
        };
        let stands = match outbox.state(f.oseq) {
            EventState::Queued { socket } | EventState::InFlight { socket, .. } => {
                socket == f.socket
            }
            EventState::Unsent | EventState::Received => false,
        };
        if stands {
            if now.duration_since(f.since) < STALL * (f.steps + 1) {
                return Seen::Quiet;
            }
            f.steps += 1;
            let remedy = if f.steps == 1 {
                Remedy::SendAgain
            } else {
                Remedy::Close
            };
            return Seen::Stalled(f.stuck(now), remedy);
        }
        let seen = if f.steps > 0 {
            Seen::Resumed(f.stuck(now))
        } else {
            Seen::Quiet
        };
        self.follow_oldest(outbox, now);
        seen
    }

    fn follow_oldest(&mut self, outbox: &Outbox, now: Instant) {
        self.followed = outbox.oldest_in_flight().map(|(oseq, socket)| Followed {
            oseq,
            socket,
            since: now,
            steps: 0,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn on_socket(oseqs: &[u64], socket: SocketId) -> Outbox {
        let mut o = Outbox::new();
        o.opened(socket);
        for &oseq in oseqs {
            o.written(oseq);
            o.queue(oseq, socket);
        }
        o
    }

    fn stuck(oseq: u64, secs: u64) -> Stuck {
        Stuck {
            oseq,
            socket: 7,
            secs,
        }
    }

    /// **A stuck event is sent again at a minute and its session closed at
    /// two**, though others go out and are receipted all the while; its end is
    /// told once the socket drops.
    #[test]
    fn a_stuck_event_is_sent_again_and_then_its_session_closed() {
        let t0 = Instant::now();
        let mut o = on_socket(&[5], 7);
        let mut w = ReceiptWatch::default();
        for i in 0..=130u64 {
            let oseq = 100 + i;
            o.written(oseq);
            o.queue(oseq, 7);
            o.sent(oseq, 7, i + 1);
            let expected = match i {
                60 => Seen::Stalled(stuck(5, 60), Remedy::SendAgain),
                120 => Seen::Stalled(stuck(5, 120), Remedy::Close),
                _ => Seen::Quiet,
            };
            assert_eq!(
                w.observe(&o, t0 + Duration::from_secs(i)),
                expected,
                "at {i} s"
            );
            o.receipt(7, i + 1);
        }
        o.dropped(7);
        assert_eq!(
            w.observe(&o, t0 + Duration::from_secs(131)),
            Seen::Resumed(stuck(5, 131))
        );
    }

    /// Sent again and receipted, the stall is over: the session stays, and the
    /// next event has a minute of its own.
    #[test]
    fn an_event_receipted_once_sent_again_keeps_its_session() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let mut o = on_socket(&[5, 6], 7);
        let mut w = ReceiptWatch::default();
        assert_eq!(w.observe(&o, at(0)), Seen::Quiet);
        assert_eq!(
            w.observe(&o, at(60)),
            Seen::Stalled(stuck(5, 60), Remedy::SendAgain)
        );
        o.sent(5, 7, 1);
        o.receipt(7, 1);
        assert_eq!(w.observe(&o, at(61)), Seen::Resumed(stuck(5, 61)));
        assert_eq!(w.observe(&o, at(120)), Seen::Quiet, "event 6, 59 s");
        assert_eq!(
            w.observe(&o, at(121)),
            Seen::Stalled(stuck(6, 60), Remedy::SendAgain)
        );
    }

    /// **Events that wait their turn are no stall**, however many stand in
    /// flight and however long the backlog lasts: the count never falls here.
    #[test]
    fn a_growing_backlog_that_is_receipted_is_no_stall() {
        let t0 = Instant::now();
        let mut o = on_socket(&[1, 2, 3], 7);
        let mut w = ReceiptWatch::default();
        for i in 0..200u64 {
            assert_eq!(
                w.observe(&o, t0 + Duration::from_secs(i)),
                Seen::Quiet,
                "at {i} s"
            );
            o.sent(i + 1, 7, i + 1);
            o.receipt(7, i + 1);
            for oseq in [4 + 2 * i, 5 + 2 * i] {
                o.written(oseq);
                o.queue(oseq, 7);
            }
        }
    }
}
