//! WiZ: the bulbs on the house network, found as WiZ's own app finds them
//! (`effector_bridge::proto::wiz_discover`).
//!
//! A bulb announces nothing over mDNS or UPnP, and one that has said nothing
//! to the member lately is not in its neighbour table — so a survey that only
//! listened would know a bulb only once something else had talked to it. One
//! `getPilot` sent to the subnet's own broadcast address on WiZ's port is
//! answered by every bulb on the subnet with its hardware address. A subnet's
//! broadcast is never forwarded by a router, so the question stays in the
//! house as SSDP's and mDNS's do.

use std::collections::BTreeMap;
use std::io;
use std::net::{Ipv4Addr, SocketAddrV4};
use std::time::Duration;

use effector_bridge::proto::wiz::PORT;
use effector_bridge::proto::wiz_discover::ask_at;

use super::neighbours::Neighbour;
use super::scope::LocalNet;

pub use effector_bridge::proto::wiz_discover::name;

/// What the bulbs that answered said: each one's address, and its hardware
/// address as `aa:bb:cc:dd:ee:ff`.
pub type Bulbs = BTreeMap<Ipv4Addr, String>;

/// The address every host on `net` hears: its broadcast address.
pub fn broadcast(net: &LocalNet) -> Ipv4Addr {
    Ipv4Addr::from(u32::from(net.own) | !u32::from(net.mask))
}

/// `neighbours`, with every bulb that answered and is not among them: a bulb
/// is a device on the network whether or not the member has talked to it.
pub fn with_bulbs(mut neighbours: Vec<Neighbour>, bulbs: &Bulbs) -> Vec<Neighbour> {
    for (ip, hw) in bulbs {
        if !neighbours.iter().any(|n| n.ip == *ip) {
            neighbours.push(Neighbour {
                ip: *ip,
                hardware: hw.clone(),
            });
        }
    }
    neighbours
}

/// Ask every bulb on `net`, from the member's own address on it.
pub fn ask(net: &LocalNet, wait: Duration) -> io::Result<Bulbs> {
    let to = SocketAddrV4::new(broadcast(net), PORT);
    Ok(ask_at(net.own, &[to], wait)?
        .into_iter()
        .map(|(from, hw)| (*from.ip(), hw))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> Ipv4Addr {
        s.parse().unwrap()
    }

    #[test]
    fn the_question_goes_to_the_subnets_broadcast_address() {
        let net = LocalNet {
            own: ip("192.168.1.2"),
            mask: ip("255.255.255.0"),
        };
        assert_eq!(broadcast(&net), ip("192.168.1.255"));
        let wide = LocalNet {
            own: ip("10.20.30.40"),
            mask: ip("255.255.0.0"),
        };
        assert_eq!(broadcast(&wide), ip("10.20.255.255"));
    }

    /// **A bulb that answered is a device whether or not the member had
    /// talked to it**; one already in the table stays as the table has it.
    #[test]
    fn a_bulb_that_answered_joins_the_neighbours() {
        let table = vec![Neighbour {
            ip: ip("192.168.1.126"),
            hardware: "a8:bb:50:b2:d4:04".into(),
        }];
        let bulbs = Bulbs::from([
            (ip("192.168.1.126"), "a8:bb:50:b2:d4:04".to_string()),
            (ip("192.168.1.127"), "a8:bb:50:00:00:01".to_string()),
        ]);
        assert_eq!(
            with_bulbs(table, &bulbs),
            [
                Neighbour {
                    ip: ip("192.168.1.126"),
                    hardware: "a8:bb:50:b2:d4:04".into(),
                },
                Neighbour {
                    ip: ip("192.168.1.127"),
                    hardware: "a8:bb:50:00:00:01".into(),
                },
            ]
        );
    }
}
