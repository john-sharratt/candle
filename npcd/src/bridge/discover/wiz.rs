//! WiZ: the bulbs on the house network, found as WiZ's own app finds them.
//!
//! A bulb announces nothing over mDNS or UPnP, and one that has said nothing
//! to the member lately is not in its neighbour table — so a survey that only
//! listened would know a bulb only once something else had talked to it. One
//! `getPilot` sent to the subnet's own broadcast address on WiZ's port is
//! answered by every bulb on the subnet with its hardware address. A subnet's
//! broadcast is never forwarded by a router, so the question stays in the
//! house as SSDP's and mDNS's do.

use std::collections::BTreeMap;
use std::io::{self, ErrorKind};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::time::{Duration, Instant};

use effector_bridge::proto::wiz::{read, GET_PILOT, PORT};

use super::neighbours::{hardware, Neighbour};
use super::scope::LocalNet;

/// What the bulbs that answered said: each one's address, and its hardware
/// address as `aa:bb:cc:dd:ee:ff`.
pub type Bulbs = BTreeMap<Ipv4Addr, String>;

/// The address every host on `net` hears: its broadcast address.
pub fn broadcast(net: &LocalNet) -> Ipv4Addr {
    Ipv4Addr::from(u32::from(net.own) | !u32::from(net.mask))
}

/// The hardware address in a bulb's answer to `getPilot`, as
/// `aa:bb:cc:dd:ee:ff`; `None` for anything that is not a bulb's reading. A
/// bulb writes it as twelve hex digits.
pub fn answered(bytes: &[u8]) -> Option<String> {
    let mac = read(bytes).ok()?.mac;
    if mac.len() != 12 || !mac.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let octets: Vec<&str> = (0..6).map(|i| &mac[2 * i..2 * i + 2]).collect();
    hardware(&octets.join(":"))
}

/// The name WiZ gives a bulb, which it also gives the router: `wiz_` and the
/// last three octets of its hardware address — `a8:bb:50:b2:d4:04` is
/// `wiz_b2d404`.
pub fn name(hardware: &str) -> String {
    let hex: String = hardware.chars().filter(char::is_ascii_hexdigit).collect();
    format!("wiz_{}", &hex[hex.len().saturating_sub(6)..])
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

/// Send `getPilot` from `own` to `to` and gather every bulb's answer that
/// arrives within `wait`.
pub fn ask_at(own: Ipv4Addr, to: SocketAddrV4, wait: Duration) -> io::Result<Bulbs> {
    let socket = UdpSocket::bind(SocketAddrV4::new(own, 0))?;
    socket.set_broadcast(true)?;
    socket.send_to(GET_PILOT.as_bytes(), to)?;
    let deadline = Instant::now() + wait;
    let mut bulbs = Bulbs::new();
    let mut buf = [0u8; 2048];
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        socket.set_read_timeout(Some(left))?;
        match socket.recv_from(&mut buf) {
            Ok((n, SocketAddr::V4(from))) => {
                if let Some(hw) = answered(&buf[..n]) {
                    bulbs.insert(*from.ip(), hw);
                }
            }
            Ok(_) => {}
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => break,
            // Windows reports a host's refusal of the port on the next
            // receive: that host is no bulb, and the others may still answer.
            Err(e) if e.kind() == ErrorKind::ConnectionReset => {}
            Err(e) => return Err(e),
        }
    }
    Ok(bulbs)
}

/// Ask every bulb on `net`, from the member's own address on it.
pub fn ask(net: &LocalNet, wait: Duration) -> io::Result<Bulbs> {
    ask_at(net.own, SocketAddrV4::new(broadcast(net), PORT), wait)
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    fn ip(s: &str) -> Ipv4Addr {
        s.parse().unwrap()
    }

    const READING: &[u8] = br#"{"method":"getPilot","env":"pro","result":{"mac":"a8bb50b2d404","rssi":-61,"state":true,"sceneId":11,"dimming":100}}"#;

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

    /// **A bulb's answer gives its hardware address**; anything else gives
    /// none.
    #[test]
    fn an_answer_gives_the_bulbs_hardware_address() {
        assert_eq!(answered(READING).as_deref(), Some("a8:bb:50:b2:d4:04"));
        assert_eq!(answered(br#"{"result":{"state":true}}"#), None, "no mac");
        assert_eq!(answered(br#"{"result":{"mac":"a8bb50b2d4"}}"#), None);
        assert_eq!(answered(br#"{"result":{"mac":"a8bb50b2d4zz"}}"#), None);
        assert_eq!(answered(br#"{"result":{"mac":"ffffffffffff"}}"#), None);
        assert_eq!(answered(br#"{"error":{"code":-32600}}"#), None);
        assert_eq!(answered(b"M-SEARCH * HTTP/1.1"), None);
    }

    #[test]
    fn a_bulb_is_named_as_wiz_names_it() {
        assert_eq!(name("a8:bb:50:b2:d4:04"), "wiz_b2d404");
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

    /// **The question is `getPilot`, and every answer is gathered** — here
    /// from a bulb standing on the loopback.
    #[test]
    fn every_answer_to_the_question_is_gathered() {
        let bulb = UdpSocket::bind("127.0.0.1:0").unwrap();
        let SocketAddr::V4(at) = bulb.local_addr().unwrap() else {
            unreachable!("bound on IPv4")
        };
        let answering = thread::spawn(move || {
            let mut buf = [0u8; 512];
            let (n, from) = bulb.recv_from(&mut buf).unwrap();
            bulb.send_to(READING, from).unwrap();
            buf[..n].to_vec()
        });
        let bulbs = ask_at(ip("127.0.0.1"), at, Duration::from_millis(500)).unwrap();
        assert_eq!(answering.join().unwrap(), GET_PILOT.as_bytes());
        assert_eq!(
            bulbs,
            Bulbs::from([(ip("127.0.0.1"), "a8:bb:50:b2:d4:04".to_string())])
        );
    }
}
