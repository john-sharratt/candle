//! A member behind on what it applies (§6.4a), judged through the hub's own
//! state: it leaves the routing past 5 s and comes back within 1 s, only while
//! another member serves, and its `COORD` covers what a hole pins its `ACK`
//! below.

use std::net::IpAddr;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::apply_lag::RelayMarks;
use super::hub::{Hub, Socket};
use super::member_fixture::member;
use super::registry::MemberView;
use super::relay::behind_tick;
use crate::coord::{AppliedLine, CoordState};
use crate::delivery::ReceiptPacer;
use crate::frame::{Capacity, MemberState};
use crate::handshake::GroupKey;
use crate::pipe::memory::pair;
use crate::session::{start, Role};

fn ready(node: u64) -> MemberView {
    let mut m = member(node, node);
    m.capacity = Some(Capacity {
        state: MemberState::Ready,
        ..Capacity::default()
    });
    m
}

/// A socket for `node` that has been relayed origin 1's records through
/// `oseq`, marked at `at`.
fn socket(node: u64, oseq: u64, at: Instant) -> Socket {
    let (_member, gateway) = pair(1 << 16);
    let mut relay_marks = RelayMarks::default();
    relay_marks.relayed(1, oseq);
    relay_marks.mark(at);
    Socket {
        session: node,
        handle: start(Role::Gateway, gateway.tx, gateway.rx).handle,
        addr: IpAddr::from([10, 0, 0, node as u8]),
        replaced: Arc::new(AtomicBool::new(false)),
        connected_ms: 0,
        clock_offset_ms: 0,
        coord: None,
        pacer: ReceiptPacer::new(at),
        capacity_at: at,
        skipped: 0,
        dropped: 0,
        pulses_dropped: 0,
        relay_marks,
    }
}

fn hub() -> Arc<Hub> {
    Hub::new(GroupKey::from_bytes([7; 32]), "gw")
}

/// **Behind past 5 s, routed nothing new, and back once it has applied.**
/// Node 2 was relayed origin 1 through 50 at t0 and has applied through 10:
/// at 4 s it still serves, at 6 s it is behind while node 1 serves on, and
/// once its `ACK` reaches 50 it is routed again.
#[tokio::test]
async fn a_member_that_does_not_apply_in_time_leaves_the_routing() {
    let hub = hub();
    let t0 = Instant::now();
    let mut s = hub.state();
    s.registry.join(ready(1));
    s.registry.join(ready(2));
    s.sockets.insert(("zend".into(), 2), socket(2, 50, t0));
    s.registry.applied("zend", 2, vec![(1, 10)]);
    let s4 = t0 + Duration::from_secs(4);
    assert_eq!(behind_tick(&mut s, "zend", 2, s4), None);
    let s6 = t0 + Duration::from_secs(6);
    assert_eq!(
        behind_tick(&mut s, "zend", 2, s6),
        Some((true, Duration::from_secs(6)))
    );
    assert!(!s.registry.member("zend", 2).unwrap().routable());
    assert!(s.registry.member("zend", 1).unwrap().routable());
    assert_eq!(behind_tick(&mut s, "zend", 2, s6), None, "unchanged");
    s.registry.applied("zend", 2, vec![(1, 50)]);
    let s7 = t0 + Duration::from_secs(7);
    assert_eq!(
        behind_tick(&mut s, "zend", 2, s7),
        Some((false, Duration::ZERO))
    );
    assert!(s.registry.member("zend", 2).unwrap().routable());
}

/// **The last member serving is never taken off**: alone, a member however
/// far behind still serves what it can.
#[tokio::test]
async fn the_last_member_serving_stays_routed() {
    let hub = hub();
    let t0 = Instant::now();
    let mut s = hub.state();
    s.registry.join(ready(2));
    s.sockets.insert(("zend".into(), 2), socket(2, 50, t0));
    let late = t0 + Duration::from_secs(60);
    assert_eq!(behind_tick(&mut s, "zend", 2, late), None);
    assert!(s.registry.member("zend", 2).unwrap().routable());
}

/// **What its `COORD` holds counts as applied**: a hole pins the `ACK` of
/// origin 1 at 10, but the member holds through 50 past it, so it is not
/// behind.
#[tokio::test]
async fn a_hole_its_coord_holds_past_is_not_lag() {
    let hub = hub();
    let t0 = Instant::now();
    let mut s = hub.state();
    s.registry.join(ready(1));
    s.registry.join(ready(2));
    let mut x = socket(2, 50, t0);
    x.coord = Some(CoordState {
        applied: vec![AppliedLine {
            origin: format!("{:016x}", 1),
            top: 50,
            missing: 1,
            ..AppliedLine::default()
        }],
        ..CoordState::default()
    });
    s.sockets.insert(("zend".into(), 2), x);
    s.registry.applied("zend", 2, vec![(1, 10)]);
    let s6 = t0 + Duration::from_secs(6);
    assert_eq!(behind_tick(&mut s, "zend", 2, s6), None);
    assert!(s.registry.member("zend", 2).unwrap().routable());
}
