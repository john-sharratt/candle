//! The lights against simulated bulbs (`effector_bridge::proto::wiz_sim`):
//! the planner, the gate, the sender, the health polls and the finder, over
//! real UDP on the loopback, to bulbs that answer late, show late, lose
//! datagrams, go silent and refuse what is not signed with the home's key —
//! as the room's bulbs do. What is asserted is what each bulb showed.

use std::net::{Ipv4Addr, SocketAddrV4};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use effector_bridge::proto::wiz::SigningKey;
use effector_bridge::proto::wiz_discover::ask_at;
use effector_bridge::proto::wiz_sim::{Behaviour, Light, SimBulb};

use super::director::Ask;
use super::find::addresses;
use super::fixtures::tests::PLAN;
use super::fixtures::Fixtures;
use super::health::EVERY;
use super::lead::Leads;
use super::run::{Planner, Sender, Shared, Timeline};
use super::wire::Udp;
use crate::deck::Snapshot;
use crate::events::Events;
use crate::live::Live;

const KEY: &str = "00112233445566778899aabbccddeeff";
/// The house light, as a bulb shows it: warm white at 80%.
const HOUSE_LIGHT: Light = Light {
    on: true,
    rgb: None,
    kelvin: Some(2700),
    scene: None,
    dimming: 80,
};
/// The bulbs of [`PLAN`], by its spots' order: 1, 2, 5, 8.
const MACS: [&str; 4] = [
    "987700000001",
    "987700000002",
    "987700000005",
    "987700000008",
];

fn key() -> SigningKey {
    SigningKey::parse(KEY).unwrap()
}

/// The room of [`PLAN`]: four simulated bulbs, found as the finder finds
/// them, and the lights' planner and sender over a real socket.
struct Room {
    sims: Vec<SimBulb>,
    fixtures: Fixtures,
    shared: Shared,
    planner: Planner,
    sender: Sender,
    wire: Udp,
    events: Events,
}

impl Room {
    /// The room, each bulb behaving as `behave` says for its mac, and the
    /// lights signing with `key`.
    fn new(behave: impl Fn(&str) -> Behaviour, key: SigningKey) -> Room {
        let sims: Vec<SimBulb> = MACS
            .iter()
            .map(|m| SimBulb::start(behave(m)).unwrap())
            .collect();
        let fixtures = Fixtures::parse("room.json", PLAN).unwrap();
        let targets: Vec<SocketAddrV4> = sims.iter().map(SimBulb::addr).collect();
        let found = ask_at(Ipv4Addr::LOCALHOST, &targets, Duration::from_millis(400)).unwrap();
        let addrs = addresses(&fixtures, &found, &vec![None; fixtures.len()]);
        let n = fixtures.len();
        let shared = Shared {
            timeline: Arc::new(ArcSwap::from_pointee(Timeline::default())),
            leads: Arc::new(Mutex::new(Leads::new(n, Duration::from_millis(100)))),
            dead: Arc::new(ArcSwap::from_pointee(Vec::new())),
            health_changed: Arc::new(AtomicU64::new(0)),
            addrs: Arc::new(ArcSwap::from_pointee(addrs)),
        };
        Room {
            sims,
            sender: Sender::new(n, Instant::now(), key),
            fixtures,
            shared,
            planner: Planner::new(),
            wire: Udp::open().unwrap(),
            events: Events::new(),
        }
    }

    /// The simulated bulb in the fixture `i`'s spot.
    fn sim(&self, i: usize) -> &SimBulb {
        let bulb = &self.fixtures.bulbs[i].bulb;
        let at = MACS.iter().position(|m| bulb.ends_with(&m[6..])).unwrap();
        &self.sims[at]
    }

    /// The house lights asked for, with rekordbox open and no beat.
    fn house(&mut self, now: Instant) {
        self.planner.director.ask(Ask::House(true));
        let snap = Snapshot {
            decks: Vec::new(),
            master: None,
            blind: None,
        };
        self.planner.tick(
            now,
            &snap,
            &Live::default(),
            true,
            &self.fixtures,
            &self.shared,
            true,
        );
    }

    /// Tick the sender at `now`, then let the network carry it.
    fn send(&mut self, now: Instant, settle: Duration) {
        self.sender.tick(
            now,
            &mut self.wire,
            &self.fixtures,
            &self.shared,
            &self.events,
        );
        thread::sleep(settle);
        // The answers that came while it settled.
        self.sender.tick(
            now,
            &mut self.wire,
            &self.fixtures,
            &self.shared,
            &self.events,
        );
    }

    fn said(&self) -> Vec<String> {
        self.events
            .since(0, 100)
            .into_iter()
            .map(|e| e.text)
            .collect()
    }
}

/// **Every bulb is found by its hardware address and shows what it was sent,
/// signed, after its own delay.**
#[test]
fn every_bulb_is_found_and_shows_its_signed_change_late() {
    let mut room = Room::new(
        |m| Behaviour {
            key: Some(key()),
            reply: Duration::from_millis(15),
            apply: Duration::from_millis(40),
            ..Behaviour::new(m)
        },
        key(),
    );
    assert!(
        room.shared.addrs.load().iter().all(Option::is_some),
        "all found"
    );
    let t = Instant::now();
    room.house(t);
    room.send(t, Duration::from_millis(150));
    for i in 0..4 {
        let shown = room.sim(i).shown();
        assert_eq!(shown.len(), 1, "spot {} once", room.fixtures.bulbs[i].id);
        assert_eq!(shown[0].light, HOUSE_LIGHT);
        assert!(
            shown[0].at >= t + Duration::from_millis(40),
            "shown after its delay"
        );
        assert!(room.sim(i).refused().is_empty());
    }
}

/// **A change lost on the way is found out by the bulb's next reading and
/// sent again**: the bulb ends showing what it was meant to.
#[test]
fn a_lost_change_is_found_out_and_sent_again() {
    let mut room = Room::new(
        |m| Behaviour {
            key: Some(key()),
            ..Behaviour::new(m)
        },
        key(),
    );
    // The first bulb in the loop's order hears nothing of the first send.
    room.sim(0).set_silent(true);
    let t = Instant::now();
    room.house(t);
    room.send(t, Duration::from_millis(80));
    assert!(room.sim(0).shown().is_empty(), "lost");
    room.sim(0).set_silent(false);
    // The health polls come round to it: a reading, the change found missing,
    // and the change again — each poll a quarter of [`EVERY`] apart.
    let mut now = t;
    for _ in 0..8 {
        now += EVERY / 4;
        room.send(now, Duration::from_millis(60));
        if room.sim(0).light() == HOUSE_LIGHT {
            break;
        }
    }
    assert_eq!(room.sim(0).light(), HOUSE_LIGHT, "sent again and shown");
    assert_eq!(
        room.sim(1).shown().len(),
        1,
        "the others were not sent twice"
    );
}

/// **A bulb gone silent is said to have stopped answering, and to be back
/// when it answers again.**
#[test]
fn a_silent_bulb_dies_and_comes_back() {
    let mut room = Room::new(Behaviour::new, key());
    room.sim(2).set_silent(true);
    let mut now = Instant::now();
    for _ in 0..20 {
        now += EVERY / 4;
        room.send(now, Duration::from_millis(30));
    }
    let id = room.fixtures.bulbs[2].id.clone();
    assert!(room
        .said()
        .contains(&format!("light {id} stopped answering")));
    assert_eq!(**room.shared.dead.load(), [2]);
    room.sim(2).set_silent(false);
    for _ in 0..8 {
        now += EVERY / 4;
        room.send(now, Duration::from_millis(30));
    }
    assert!(room.said().contains(&format!("light {id} is back")));
    assert!(room.shared.dead.load().is_empty());
}

/// **Bulbs given the wrong key refuse every change, and the room is told
/// once.**
#[test]
fn the_wrong_key_is_refused_and_said_once() {
    let other = SigningKey::parse("ffeeddccbbaa99887766554433221100").unwrap();
    let mut room = Room::new(
        |m| Behaviour {
            key: Some(key()),
            ..Behaviour::new(m)
        },
        other,
    );
    let t = Instant::now();
    room.house(t);
    room.send(t, Duration::from_millis(80));
    for i in 0..4 {
        assert_eq!(room.sim(i).refused(), [-32605]);
        assert!(room.sim(i).shown().is_empty());
    }
    let refusals = room.said().iter().filter(|s| s.contains("refuses")).count();
    assert_eq!(refusals, 4, "once a bulb");
}

/// **Each bulb is led by its own measured lag**: the network's share, half
/// its round trip, on top of the bulb's own.
#[test]
fn each_bulb_is_led_by_its_measured_lag() {
    let mut room = Room::new(
        |m| Behaviour {
            reply: Duration::from_millis(60),
            ..Behaviour::new(m)
        },
        key(),
    );
    // Asked in real time, so the round trip measured is the real one.
    let start = Instant::now();
    room.sender.tick(
        start,
        &mut room.wire,
        &room.fixtures,
        &room.shared,
        &room.events,
    );
    thread::sleep(Duration::from_millis(120));
    room.sender.tick(
        Instant::now(),
        &mut room.wire,
        &room.fixtures,
        &room.shared,
        &room.events,
    );
    let lead = room.shared.leads.lock().unwrap().of(0);
    assert!(
        (Duration::from_millis(125)..Duration::from_millis(190)).contains(&lead),
        "100 of its own and about 30 of the network: {lead:?}"
    );
}
