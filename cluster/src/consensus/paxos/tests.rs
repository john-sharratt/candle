//! The engine among a few members on an in-memory network.

use std::collections::VecDeque;
use std::time::Duration;

use super::*;
use crate::consensus::votes::MemoryVotes;

/// The wall clock when the network's virtual time starts: 2026-10-26.
const T0: u64 = 1_793_000_000_000;

/// Members, the frames in flight, and virtual time — on every member's
/// monotonic clock, and `T0` later on the wall clock.
struct Net {
    members: Vec<Paxos<MemoryVotes>>,
    stores: Vec<MemoryVotes>,
    /// Frames waiting, by recipient index.
    queue: VecDeque<(usize, Frame)>,
    now: Millis,
    /// Members whose frames are dropped, both ways.
    cut: Vec<bool>,
    /// Every frame is delivered twice, as through two clusters.
    doubled: bool,
    events: Vec<(usize, Out)>,
}

impl Net {
    fn new(n: usize, quorum: usize) -> Net {
        let stores: Vec<MemoryVotes> = (0..n).map(|_| MemoryVotes::new()).collect();
        let members = (0..n)
            .map(|i| {
                let mut p = Paxos::open(
                    Config::new(i as u64 + 1),
                    stores[i].clone(),
                    Millis(0),
                    WallMillis(T0),
                    i as u64,
                )
                .unwrap();
                p.set_quorum(quorum);
                p
            })
            .collect();
        Net {
            members,
            stores,
            queue: VecDeque::new(),
            now: Millis(0),
            cut: vec![false; n],
            doubled: false,
            events: Vec::new(),
        }
    }

    fn index(&self, node: u64) -> usize {
        node as usize - 1
    }

    /// The wall clock now.
    fn wall(&self) -> WallMillis {
        WallMillis(T0 + self.now.0)
    }

    /// Member `i` restarts now: a new engine on its vote store.
    fn restart(&mut self, i: usize) {
        let mut p = Paxos::open(
            Config::new(i as u64 + 1),
            self.stores[i].clone(),
            self.now,
            self.wall(),
            99,
        )
        .unwrap();
        p.set_quorum(self.members[i].quorum);
        self.members[i] = p;
    }

    fn route(&mut self, from: usize, outs: Vec<Out>) {
        for out in outs {
            match out {
                Out::Broadcast(frame) => {
                    for to in 0..self.members.len() {
                        if to != from {
                            self.send(from, to, frame.clone());
                        }
                    }
                }
                Out::Reply { to, frame } => {
                    let to = self.index(to);
                    self.send(from, to, frame);
                }
                other => self.events.push((from, other)),
            }
        }
    }

    fn send(&mut self, from: usize, to: usize, frame: Frame) {
        if self.cut[from] || self.cut[to] {
            return;
        }
        if self.doubled {
            self.queue.push_back((to, frame.clone()));
        }
        self.queue.push_back((to, frame));
    }

    /// Deliver until nothing is in flight.
    fn settle(&mut self) {
        while let Some((to, frame)) = self.queue.pop_front() {
            let (now, wall) = (self.now, self.wall());
            let outs = self.members[to].handle(&frame, now, wall).unwrap();
            self.route(to, outs);
        }
    }

    /// Advance time in 100 ms steps, ticking everyone and settling.
    fn run_for(&mut self, d: Duration) {
        let end = self.now + d;
        while self.now < end {
            self.now = self.now + Duration::from_millis(100);
            for i in 0..self.members.len() {
                let (now, wall) = (self.now, self.wall());
                let outs = self.members[i].tick(now, wall).unwrap();
                self.route(i, outs);
            }
            self.settle();
        }
    }

    fn act(
        &mut self,
        i: usize,
        f: impl FnOnce(&mut Paxos<MemoryVotes>, Millis, WallMillis) -> io::Result<Vec<Out>>,
    ) {
        let (now, wall) = (self.now, self.wall());
        let outs = f(&mut self.members[i], now, wall).unwrap();
        self.route(i, outs);
    }

    fn decided(&self, key: &[u8]) -> Vec<(usize, Vec<u8>)> {
        self.events
            .iter()
            .filter_map(|(i, e)| match e {
                Out::Decided { key: k, value } if k == key => Some((*i, value.clone())),
                _ => None,
            })
            .collect()
    }

    fn take_events(&mut self) -> Vec<(usize, Out)> {
        std::mem::take(&mut self.events)
    }
}

#[test]
fn a_lone_proposer_decides_its_value() {
    let mut net = Net::new(3, 2);
    net.act(0, |p, now, wall| {
        p.decide(b"gen/1", b"v1".to_vec(), now, wall)
    });
    net.settle();
    assert_eq!(net.decided(b"gen/1"), vec![(0, b"v1".to_vec())]);
}

/// Two proposers out-ballot each other, back off, and end with one decision.
#[test]
fn duelling_proposers_end_with_one_decision() {
    for seed in 0..20u64 {
        let mut net = Net::new(3, 2);
        for (i, m) in net.members.iter_mut().enumerate() {
            m.rng = StdRng::seed_from_u64(seed * 7 + i as u64);
        }
        net.act(0, |p, now, wall| p.decide(b"k", b"a".to_vec(), now, wall));
        net.act(1, |p, now, wall| p.decide(b"k", b"b".to_vec(), now, wall));
        net.settle();
        net.run_for(Duration::from_secs(20));
        let decided = net.decided(b"k");
        assert!(!decided.is_empty(), "seed {seed}: nothing decided");
        let first = &decided[0].1;
        assert!(
            decided.iter().all(|(_, v)| v == first),
            "seed {seed}: {decided:?}"
        );
    }
}

/// **Two members asking for a long lease together settle it in seconds.** The
/// backoff after a duel was drawn over the lease's whole term, so two members
/// asking for `upgrade/<app>` — a term of minutes — could both sit out for
/// minutes, and no member installed. The window is a decision's at most.
#[test]
fn a_duel_over_a_long_lease_settles_within_seconds() {
    let term = Duration::from_secs(10 * 60);
    for seed in 0..20u64 {
        let mut net = Net::new(3, 2);
        for (i, m) in net.members.iter_mut().enumerate() {
            m.rng = StdRng::seed_from_u64(seed * 7 + i as u64);
        }
        net.act(0, |p, now, wall| {
            p.acquire(b"upgrade/zend", term, now, wall)
        });
        net.act(1, |p, now, wall| {
            p.acquire(b"upgrade/zend", term, now, wall)
        });
        net.settle();
        net.run_for(Duration::from_secs(10));
        let held: Vec<usize> = net
            .events
            .iter()
            .filter_map(|(i, e)| matches!(e, Out::LeaseHeld { .. }).then_some(*i))
            .collect();
        assert!(!held.is_empty(), "seed {seed}: nobody holds the lease");
        assert!(
            held.iter().all(|i| *i == held[0]),
            "seed {seed}: two holders {held:?}"
        );
    }
}

/// A proposer proposes the highest-ballot accepted value it is shown.
#[test]
fn a_proposer_adopts_the_highest_accepted_value() {
    let mut net = Net::new(3, 2);
    // Member 1's proposal reaches only member 2 before member 1 is cut off.
    net.act(0, |p, now, wall| {
        p.decide(b"k", b"first".to_vec(), now, wall)
    });
    // Deliver the PREPAREs and their replies, then only the PROPOSE to member 2.
    let mut held = VecDeque::new();
    while let Some((to, frame)) = net.queue.pop_front() {
        if matches!(frame, Frame::Propose(_)) && to == 2 {
            held.push_back((to, frame));
            continue;
        }
        let wall = net.wall();
        let outs = net.members[to].handle(&frame, net.now, wall).unwrap();
        net.route(to, outs);
    }
    net.cut[0] = true;
    net.queue.clear();
    // Member 2 accepted "first"; member 3 never saw the proposal.
    assert!(net.members[1]
        .acceptor
        .vote(b"k")
        .unwrap()
        .accepted
        .is_some());
    net.take_events();
    net.act(2, |p, now, wall| {
        p.decide(b"k", b"second".to_vec(), now, wall)
    });
    net.settle();
    assert_eq!(net.decided(b"k"), vec![(2, b"first".to_vec())]);
    drop(held);
}

/// A reply delivered twice — through two clusters — is one vote.
#[test]
fn a_doubled_reply_counts_once() {
    let mut net = Net::new(5, 3);
    net.doubled = true;
    net.cut[3] = true;
    net.cut[4] = true;
    net.act(0, |p, now, wall| p.decide(b"k", b"v".to_vec(), now, wall));
    net.settle();
    // Members 1 and 2 answer, twice each: with member 1 itself that is three
    // distinct acceptors, a quorum.
    assert_eq!(net.decided(b"k").len(), 1);

    let mut net = Net::new(5, 3);
    net.doubled = true;
    net.cut[2] = true;
    net.cut[3] = true;
    net.cut[4] = true;
    net.act(0, |p, now, wall| p.decide(b"k", b"v".to_vec(), now, wall));
    net.settle();
    assert!(
        net.decided(b"k").is_empty(),
        "two acceptors, each heard twice, are not three"
    );
}

/// The status page sees which members promised the round in progress and,
/// when an acceptor refused it, the ballot that beat it.
#[test]
fn a_rounds_voters_and_the_ballot_that_beat_it_are_reported() {
    let mut net = Net::new(3, 3);
    net.cut[1] = true;
    net.cut[2] = true;
    net.act(0, |p, now, wall| p.decide(b"k", b"v".to_vec(), now, wall));
    net.settle();
    let s = net.members[0].status(b"k", net.now);
    assert_eq!(s.round.map(|(_, phase)| phase), Some("preparing"));
    assert_eq!(s.voters, [1], "its own acceptor's promise");
    assert_eq!(s.beaten_by, None);

    // Above the round member 1 opened at, the wall clock's `T0`.
    let higher = Ballot {
        round: T0 + 9,
        node: 2,
    };
    let nack = Frame::Nack(Nack {
        key: b"k".to_vec(),
        promised: higher,
        from: 2,
        reply_to: 1,
        tiebreak: false,
    });
    let now = net.now;
    let wall = net.wall();
    net.members[0].handle(&nack, now, wall).unwrap();
    let s = net.members[0].status(b"k", net.now);
    assert_eq!(s.round.map(|(_, phase)| phase), Some("waiting"));
    assert_eq!(s.beaten_by, Some(higher));
}

/// One member of a group of two decides once the gateway has promised and
/// accepted. The same promise does not complete a quorum of three, and it
/// does not count at all unless the group is two.
#[test]
fn one_member_of_two_decides_with_the_gateway_tiebreak() {
    let mut net = Net::new(2, 2);
    for member in &mut net.members {
        member.allow_tiebreak(true);
    }
    net.cut[1] = true;
    net.act(0, |p, now, wall| {
        p.decide(b"gen/1", b"v".to_vec(), now, wall)
    });
    net.settle();
    assert!(
        net.decided(b"gen/1").is_empty(),
        "one member is not a quorum"
    );

    let ballot = net.members[0].status(b"gen/1", net.now).round.unwrap().0;
    let now = net.now;
    let promise = Frame::Promise(Promise {
        key: b"gen/1".to_vec(),
        ballot,
        accepted: None,
        from: 99,
        reply_to: 1,
        tiebreak: true,
    });
    let wall = net.wall();
    let outs = net.members[0].handle(&promise, now, wall).unwrap();
    assert!(
        outs.iter()
            .any(|o| matches!(o, Out::Broadcast(Frame::Propose(_)))),
        "the gateway's promise is the second vote: {outs:?}"
    );
    let accepted = Frame::Accepted(Accepted {
        key: b"gen/1".to_vec(),
        ballot,
        from: 99,
        reply_to: 1,
        tiebreak: true,
    });
    let outs = net.members[0].handle(&accepted, now, wall).unwrap();
    assert!(
        outs.iter().any(|o| matches!(
            o,
            Out::Decided { value, .. } if value == b"v"
        )),
        "the gateway's acceptance decides: {outs:?}"
    );

    // A group of three ignores the same vote: quorum two there is two members.
    let mut net = Net::new(1, 3);
    net.members[0].allow_tiebreak(true);
    net.act(0, |p, now, wall| {
        p.decide(b"gen/1", b"v".to_vec(), now, wall)
    });
    net.settle();
    let ballot = net.members[0].status(b"gen/1", net.now).round.unwrap().0;
    let (now, wall) = (net.now, net.wall());
    let outs = net.members[0]
        .handle(
            &Frame::Promise(Promise {
                key: b"gen/1".to_vec(),
                ballot,
                accepted: None,
                from: 99,
                reply_to: 1,
                tiebreak: true,
            }),
            now,
            wall,
        )
        .unwrap();
    assert!(
        outs.is_empty(),
        "a tie-break does not shrink a larger quorum: {outs:?}"
    );
}

#[test]
fn a_member_alone_in_a_group_of_three_never_holds_a_lease() {
    let mut net = Net::new(3, 2);
    net.cut[1] = true;
    net.cut[2] = true;
    net.act(0, |p, now, wall| {
        p.acquire(b"world/w", Duration::from_secs(10), now, wall)
    });
    net.run_for(Duration::from_secs(60));
    assert!(!net
        .events
        .iter()
        .any(|(_, e)| matches!(e, Out::LeaseHeld { .. })));
    assert!(net.members[0].proposing(b"world/w"), "it keeps trying");
}

/// **Asking again while a round runs starts nothing.** The round keeps its
/// ballot: a caller asking every second no longer replaces its own round with
/// a higher one before it can finish.
#[test]
fn asking_again_while_a_round_runs_starts_no_new_round() {
    let mut net = Net::new(3, 2);
    net.cut[1] = true;
    net.cut[2] = true;
    let key = b"git/candle";
    let ttl = Duration::from_secs(120);
    net.act(0, |p, now, wall| p.acquire(key, ttl, now, wall));
    let ballot = net.members[0].status(key, net.now).round.unwrap().0;
    for _ in 0..5 {
        let (now, wall) = (net.now, net.wall());
        let outs = net.members[0].acquire(key, ttl, now, wall).unwrap();
        assert!(outs.is_empty(), "a round is already running: {outs:?}");
    }
    assert_eq!(net.members[0].status(key, net.now).round.unwrap().0, ballot);
    assert!(net.members[0].proposing(key));
}

/// Once its round has resolved, asking again is renewal: a new round starts.
#[test]
fn a_held_lease_asked_for_again_is_renewed() {
    let mut net = Net::new(1, 1);
    let key = b"git/candle";
    let ttl = Duration::from_secs(120);
    net.act(0, |p, now, wall| p.acquire(key, ttl, now, wall));
    net.settle();
    assert!(net.members[0].holds(key, net.now));
    assert!(!net.members[0].proposing(key));
    let (now, wall) = (net.now, net.wall());
    let outs = net.members[0].acquire(key, ttl, now, wall).unwrap();
    assert!(
        outs.iter()
            .any(|o| matches!(o, Out::Broadcast(Frame::Prepare(_)))),
        "renewal prepares: {outs:?}"
    );
}

fn held(m: usize, until: u64) -> (usize, Out) {
    let key = b"w".to_vec();
    let until = Millis(until);
    (m, Out::LeaseHeld { key, until })
}

fn busy(m: usize, holder: u64) -> (usize, Out) {
    let key = b"w".to_vec();
    (m, Out::LeaseBusy { key, holder })
}

/// Another member's unexpired lease stops a proposer, which learns the
/// holder; the holder renews; once the term lapses another takes it.
#[test]
fn leases_are_held_renewed_refused_and_taken_over() {
    let ttl = Duration::from_secs(10);
    let mut net = Net::new(3, 2);
    net.act(0, |p, now, wall| p.acquire(b"w", ttl, now, wall));
    net.settle();
    assert_eq!(net.take_events(), vec![held(0, 8_000)]);

    net.act(1, |p, now, wall| p.acquire(b"w", ttl, now, wall));
    net.settle();
    assert_eq!(net.take_events(), vec![busy(1, 1)]);

    // Renewal at 5 s: the holder's own lease does not stop it.
    net.run_for(Duration::from_secs(5));
    net.act(0, |p, now, wall| p.acquire(b"w", ttl, now, wall));
    net.settle();
    assert_eq!(net.take_events(), vec![held(0, 13_000)]);

    // The holder's term ends 2 s before its acceptors': at 14 s it has let go,
    // and the acceptors still refuse another proposer.
    net.run_for(Duration::from_secs(9));
    assert!(!net.members[0].holds(b"w", net.now));
    let lost = (0, Out::LeaseLost { key: b"w".to_vec() });
    assert!(net.take_events().contains(&lost));
    net.act(1, |p, now, wall| p.acquire(b"w", ttl, now, wall));
    net.settle();
    assert_eq!(net.take_events(), vec![busy(1, 1)]);

    // At 15 s every acceptor's term has run out.
    net.run_for(Duration::from_secs(1));
    net.act(1, |p, now, wall| p.acquire(b"w", ttl, now, wall));
    net.settle();
    assert!(net.members[1].holds(b"w", net.now));
}

#[test]
fn a_released_lease_is_free_at_once() {
    let ttl = Duration::from_secs(30);
    let mut net = Net::new(3, 2);
    net.act(0, |p, now, wall| p.acquire(b"w", ttl, now, wall));
    net.settle();
    net.act(0, |p, now, _| p.release(b"w", 42, now));
    net.settle();
    assert!(!net.members[0].holds(b"w", net.now));
    net.take_events();
    net.act(1, |p, now, wall| p.acquire(b"w", ttl, now, wall));
    net.settle();
    assert!(net.members[1].holds(b"w", net.now));
}

/// **A restarted member takes a lease again in one round.** Member 1 holds
/// `ingest/k`, reads its unit and hands it back; both acceptors free the
/// key's slot once it has stood idle a term past its end. Member 1 restarts
/// and asks for the key again. Its rounds began at 1 in every process, so
/// its first ballot was the round it won before, which the other acceptor's
/// dedup dropped unanswered (BlackWorld, 2026-12-22: ~950 folders a restart
/// left as "another member holds its ingest lease" in a group of one). They
/// begin at the wall clock now, above every round an earlier process sent.
#[test]
fn a_restarted_member_takes_a_lease_again_in_one_round() {
    let ttl = Duration::from_secs(120);
    let key: &[u8] = b"ingest/k";
    let mut net = Net::new(2, 2);
    net.act(0, |p, now, wall| p.acquire(key, ttl, now, wall));
    net.settle();
    assert!(net.members[0].holds(key, net.now), "first taken");
    net.act(0, |p, now, _| p.release(key, 7, now));
    net.settle();
    net.run_for(2 * ttl + Duration::from_secs(5));
    net.restart(0);
    net.take_events();
    net.act(0, |p, now, wall| p.acquire(key, ttl, now, wall));
    net.settle();
    assert!(
        net.members[0].holds(key, net.now),
        "taken again without a timeout: {:?}",
        net.take_events()
    );
}

/// A restarted acceptor keeps its votes, and counts an accepted lease for
/// what is left of it by the wall clock: restarts neither drop it nor extend
/// it past the end recorded at acceptance.
#[test]
fn a_restarted_member_counts_what_is_left_of_a_lease() {
    let ttl = Duration::from_secs(10);
    let mut net = Net::new(3, 2);
    // Member 3 is cut off: only members 1 and 2 accept member 1's lease.
    net.cut[2] = true;
    net.act(0, |p, now, wall| p.acquire(b"w", ttl, now, wall));
    net.settle();
    assert_eq!(net.take_events(), vec![held(0, 8_000)]);
    // Member 2 restarts at 5 s and again at 9 s.
    net.run_for(Duration::from_secs(5));
    net.restart(1);
    net.run_for(Duration::from_secs(4));
    net.restart(1);
    // The holder is cut off now, so a quorum for member 3 needs member 2,
    // which still counts the lease to 10 s.
    net.cut[0] = true;
    net.cut[2] = false;
    net.take_events();
    net.act(2, |p, now, wall| p.acquire(b"w", ttl, now, wall));
    net.settle();
    assert_eq!(net.take_events(), vec![busy(2, 1)]);
    // At 10 s the term has run out on member 2, two restarts or not: a full
    // term from the last restart would have kept it busy to 19 s.
    net.run_for(Duration::from_secs(1));
    net.act(2, |p, now, wall| p.acquire(b"w", ttl, now, wall));
    net.settle();
    assert!(net.members[2].holds(b"w", net.now));
}

/// A learned decision answers every later round with the same value.
#[test]
fn a_learned_decision_is_what_every_later_round_decides() {
    let mut net = Net::new(3, 2);
    net.act(0, |p, now, wall| {
        p.decide(b"gen/7", b"x".to_vec(), now, wall)
    });
    net.settle();
    for m in &mut net.members {
        m.learn(b"gen/7", b"x").unwrap();
    }
    assert!(
        net.stores
            .iter()
            .all(|s| s.clone().load().unwrap().is_empty()),
        "slots freed"
    );
    net.take_events();
    net.act(2, |p, now, wall| {
        p.decide(b"gen/7", b"y".to_vec(), now, wall)
    });
    net.settle();
    assert_eq!(net.decided(b"gen/7"), vec![(2, b"x".to_vec())]);
}
