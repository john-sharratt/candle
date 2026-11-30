//! Where each bulb is on the network (`docs/house_lights.md` §3): the plan
//! names a bulb by its hardware address, and its network address is learned
//! by WiZ's broadcast question (`effector_bridge::proto::wiz_discover`) — at
//! the start, every [`EVERY_MISSING`] while any bulb is unfound or not
//! answering, and every [`EVERY_ALL`] otherwise. A bulb that moves to another
//! address is followed there; one not heard this time keeps the address it
//! had. The finder has a thread of its own: the sender never waits on it.

use std::net::{Ipv4Addr, SocketAddrV4};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use effector_bridge::proto::wiz_discover::{ask_at, Found};

use super::fixtures::Fixtures;

/// Every bulb's address, by fixture: `None` for one not yet found.
pub type Addrs = Vec<Option<SocketAddrV4>>;

/// How often it asks while a bulb is unfound or not answering.
pub const EVERY_MISSING: Duration = Duration::from_secs(30);
/// How often it asks while every bulb answers: to follow one that moved.
pub const EVERY_ALL: Duration = Duration::from_secs(300);
/// How long it listens for answers.
pub const LISTEN: Duration = Duration::from_millis(1500);

/// The addresses after `found` was heard: each bulb at the address it
/// answered from, or where it was.
pub fn addresses(fixtures: &Fixtures, found: &Found, was: &Addrs) -> Addrs {
    fixtures
        .bulbs
        .iter()
        .enumerate()
        .map(|(i, f)| {
            found
                .iter()
                .find(|(_, mac)| f.is(mac))
                .map(|(addr, _)| *addr)
                .or(was.get(i).copied().flatten())
        })
        .collect()
}

/// Whether it is time to ask, at `now`.
pub fn due(now: Instant, last: Option<Instant>, wanting: bool) -> bool {
    let every = if wanting { EVERY_MISSING } else { EVERY_ALL };
    last.is_none_or(|l| now.saturating_duration_since(l) >= every)
}

/// Ask `targets` and set `addrs`, until `stop`. `dead` is which bulbs the
/// sender has stopped hearing.
pub fn run(
    fixtures: Fixtures,
    targets: Vec<SocketAddrV4>,
    addrs: Arc<ArcSwap<Addrs>>,
    dead: Arc<ArcSwap<Vec<usize>>>,
    stop: Arc<AtomicBool>,
) {
    let mut last = None;
    while !stop.load(Ordering::Relaxed) {
        let now = Instant::now();
        let was = addrs.load_full();
        let wanting = was.iter().any(Option::is_none) || !dead.load().is_empty();
        if due(now, last, wanting) {
            last = Some(now);
            match ask_at(Ipv4Addr::UNSPECIFIED, &targets, LISTEN) {
                Ok(found) => {
                    let next = addresses(&fixtures, &found, &was);
                    if next != *was {
                        let unfound: Vec<&str> = fixtures
                            .bulbs
                            .iter()
                            .zip(&next)
                            .filter(|(_, a)| a.is_none())
                            .map(|(f, _)| f.id.as_str())
                            .collect();
                        tracing::info!(found = found.len(), ?unfound, "lights: bulbs found");
                        addrs.store(Arc::new(next));
                    }
                }
                Err(e) => tracing::warn!("lights: the bulbs could not be asked: {e}"),
            }
        }
        thread::sleep(Duration::from_millis(200));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lights::fixtures::tests::PLAN;

    fn addr(s: &str) -> SocketAddrV4 {
        s.parse().unwrap()
    }

    /// **Each bulb is where it answered from, or where it was**, matched to
    /// its spot by its hardware address.
    #[test]
    fn each_bulb_is_where_it_answered_from_or_where_it_was() {
        let f = Fixtures::parse("room.json", PLAN).unwrap();
        // Loop order: 1, 2, 8, 5.
        let found = Found::from([
            (addr("192.168.1.54:38899"), "98:77:d5:00:00:01".into()),
            (addr("192.168.1.9:38899"), "98:77:d5:00:00:05".into()),
            (addr("192.168.1.77:38899"), "98:77:d5:ff:ff:ff".into()),
        ]);
        let was = vec![
            None,
            Some(addr("192.168.1.2:38899")),
            None,
            Some(addr("192.168.1.8:38899")),
        ];
        assert_eq!(
            addresses(&f, &found, &was),
            [
                Some(addr("192.168.1.54:38899")),
                Some(addr("192.168.1.2:38899")),
                None,
                Some(addr("192.168.1.9:38899")),
            ],
            "found, kept, unfound, moved"
        );
    }

    #[test]
    fn it_asks_often_while_a_bulb_is_wanting() {
        let t = Instant::now();
        assert!(due(t, None, false), "always at the start");
        assert!(!due(t + Duration::from_secs(60), Some(t), false));
        assert!(due(t + EVERY_ALL, Some(t), false));
        assert!(due(t + EVERY_MISSING, Some(t), true));
        assert!(!due(t + Duration::from_secs(5), Some(t), true));
    }
}
