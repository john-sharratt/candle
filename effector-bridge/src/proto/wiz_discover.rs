//! Finding WiZ bulbs as WiZ's own app does: one `getPilot` to the house's
//! broadcast address on WiZ's port, answered by every bulb on the subnet with
//! its hardware address. Shared by the house's survey (npcd) and ZenJ's lights,
//! which learn each bulb's network address from its hardware address this way.
//!
//! A bulb announces nothing over mDNS or UPnP, and a subnet's broadcast is
//! never forwarded by a router, so the question stays in the house.

use std::collections::BTreeMap;
use std::io::{self, ErrorKind};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::time::{Duration, Instant};

use super::wiz::{read, GET_PILOT};

/// The bulbs that answered: each one's address, and its hardware address as
/// `aa:bb:cc:dd:ee:ff`.
pub type Found = BTreeMap<SocketAddrV4, String>;

/// A hardware address written as twelve hex digits, as a bulb writes it, as
/// `aa:bb:cc:dd:ee:ff`; `None` for anything that is not six octets of a
/// device — the broadcast and multicast addresses included.
pub fn hardware(mac: &str) -> Option<String> {
    if mac.len() != 12 || !mac.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mac = mac.to_ascii_lowercase();
    let first = u8::from_str_radix(&mac[..2], 16).ok()?;
    if first & 1 == 1 {
        return None;
    }
    let octets: Vec<&str> = (0..6).map(|i| &mac[2 * i..2 * i + 2]).collect();
    Some(octets.join(":"))
}

/// The hardware address in a bulb's answer to `getPilot`, as
/// `aa:bb:cc:dd:ee:ff`; `None` for anything that is not a bulb's reading.
pub fn answered(bytes: &[u8]) -> Option<String> {
    hardware(&read(bytes).ok()?.mac)
}

/// The name WiZ gives a bulb, which it also gives the router: `wiz_` and the
/// last three octets of its hardware address — `a8:bb:50:b2:d4:04` is
/// `wiz_b2d404`.
pub fn name(hardware: &str) -> String {
    let hex: String = hardware.chars().filter(char::is_ascii_hexdigit).collect();
    format!(
        "wiz_{}",
        hex[hex.len().saturating_sub(6)..].to_ascii_lowercase()
    )
}

/// Send `getPilot` from `own` to each of `targets` — a broadcast address in
/// the house — and gather every bulb's answer that arrives within `wait`.
pub fn ask_at(own: Ipv4Addr, targets: &[SocketAddrV4], wait: Duration) -> io::Result<Found> {
    let socket = UdpSocket::bind(SocketAddrV4::new(own, 0))?;
    socket.set_broadcast(true)?;
    for to in targets {
        socket.send_to(GET_PILOT.as_bytes(), to)?;
    }
    let deadline = Instant::now() + wait;
    let mut found = Found::new();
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
                    found.insert(from, hw);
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
    Ok(found)
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    const READING: &[u8] = br#"{"method":"getPilot","env":"pro","result":{"mac":"A8BB50B2D404","rssi":-61,"state":true,"sceneId":11,"dimming":100}}"#;

    /// **A bulb's answer gives its hardware address**, lower case with
    /// colons; anything else gives none.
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
        assert_eq!(name("98:77:D5:D4:22:C8"), "wiz_d422c8");
    }

    /// **The question is `getPilot` to every target, and every answer is
    /// gathered with the address it came from** — here two bulbs standing on
    /// the loopback.
    #[test]
    fn every_answer_to_the_question_is_gathered() {
        let reading = |mac: &str| {
            format!(r#"{{"method":"getPilot","result":{{"mac":"{mac}","state":true}}}}"#)
        };
        let mut at = Vec::new();
        let mut answering = Vec::new();
        for mac in ["a8bb50000001", "a8bb50000002"] {
            let bulb = UdpSocket::bind("127.0.0.1:0").unwrap();
            let SocketAddr::V4(addr) = bulb.local_addr().unwrap() else {
                unreachable!("bound on IPv4")
            };
            at.push(addr);
            let answer = reading(mac);
            answering.push(thread::spawn(move || {
                let mut buf = [0u8; 512];
                let (n, from) = bulb.recv_from(&mut buf).unwrap();
                bulb.send_to(answer.as_bytes(), from).unwrap();
                buf[..n].to_vec()
            }));
        }
        let found = ask_at(Ipv4Addr::LOCALHOST, &at, Duration::from_millis(500)).unwrap();
        for a in answering {
            assert_eq!(a.join().unwrap(), GET_PILOT.as_bytes());
        }
        assert_eq!(
            found,
            Found::from([
                (at[0], "a8:bb:50:00:00:01".to_string()),
                (at[1], "a8:bb:50:00:00:02".to_string()),
            ])
        );
    }
}
