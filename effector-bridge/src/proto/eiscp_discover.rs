//! Finding AV receivers as their makers' apps do: eISCP's discovery
//! question, `!xECNQSTN` to every unit, broadcast on each of the house's
//! subnets on port 60128, answered by every receiver there with its model —
//! `ECNVSX-935/60128/XX/0009B0123456`. So a receiver is found by what it is,
//! wherever the router has put it.
//!
//! The question goes out from the member's own address on each subnet, to
//! that subnet's broadcast address: a broadcast to everyone leaves by one
//! interface only, and a machine with virtual adapters picks the wrong one.

use std::io::{self, ErrorKind};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use tokio::task::spawn_blocking;

use super::eiscp::{frame, parse, PORT};
use super::udp::broadcast_addr;
use crate::scope::nets;

/// A receiver that answered: where it is and its model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    pub address: Ipv4Addr,
    /// The model it names, `VSX-935`.
    pub model: String,
}

/// The question every receiver answers: `ECNQSTN` to any unit.
pub fn question() -> Vec<u8> {
    frame('x', "ECNQSTN")
}

/// The model an answer names: `ECNVSX-935/60128/XX/0009B0123456` →
/// `VSX-935`.
pub fn model_of(message: &str) -> Option<String> {
    let rest = message.strip_prefix("ECN")?;
    let model = rest.split('/').next()?.trim();
    (!model.is_empty()).then(|| model.to_string())
}

/// Ask from `own` at each of `targets` and gather every receiver's answer
/// that arrives within `wait`, one per address.
pub fn ask_at(own: Ipv4Addr, targets: &[SocketAddrV4], wait: Duration) -> io::Result<Vec<Found>> {
    let socket = UdpSocket::bind(SocketAddrV4::new(own, 0))?;
    socket.set_broadcast(true)?;
    for to in targets {
        socket.send_to(&question(), to)?;
    }
    let deadline = Instant::now() + wait;
    let mut found: Vec<Found> = Vec::new();
    let mut buf = [0u8; 1024];
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        socket.set_read_timeout(Some(left))?;
        match socket.recv_from(&mut buf) {
            Ok((n, SocketAddr::V4(from))) => {
                let address = *from.ip();
                let (msgs, _) = parse(&buf[..n]);
                for model in msgs.iter().filter_map(|m| model_of(m)) {
                    if found.iter().all(|f| f.address != address) {
                        found.push(Found { address, model });
                    }
                }
            }
            Ok(_) => {}
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => break,
            // Windows reports a host's refusal of the port on the next
            // receive: that host is no receiver, and the others may still
            // answer.
            Err(e) if e.kind() == ErrorKind::ConnectionReset => {}
            Err(e) => return Err(e),
        }
    }
    Ok(found)
}

/// Every receiver on the house's subnets that answers within `wait`. A
/// subnet the question cannot be asked on is passed over; none to ask on
/// at all is said.
pub async fn discover(wait: Duration) -> Result<Vec<Found>> {
    let asked = spawn_blocking(move || {
        let nets = nets();
        if nets.is_empty() {
            bail!("this member stands on no house network to ask on");
        }
        let mut found: Vec<Found> = Vec::new();
        for net in nets {
            let to = SocketAddrV4::new(broadcast_addr(&net), PORT);
            let Ok(answered) = ask_at(net.own, &[to], wait) else {
                continue;
            };
            for f in answered {
                if found.iter().all(|g| g.address != f.address) {
                    found.push(f);
                }
            }
        }
        Ok(found)
    });
    asked.await?
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    /// The real answer's framing, with `model` in it.
    fn answer(model: &str) -> Vec<u8> {
        let data = format!("!1ECN{model}/60128/XX/0009B0123456\x1a\r\n");
        let mut p = b"ISCP\x00\x00\x00\x10".to_vec();
        p.extend_from_slice(&(data.len() as u32).to_be_bytes());
        p.extend_from_slice(&[1, 0, 0, 0]);
        p.extend_from_slice(data.as_bytes());
        p
    }

    /// **The question asks every unit, and an answer names its model**:
    /// `!xECNQSTN` framed as any packet, the model read off the front of the
    /// answer's `model/port/region/id`.
    #[test]
    fn the_question_asks_every_unit_and_an_answer_names_its_model() {
        assert_eq!(
            question(),
            b"ISCP\x00\x00\x00\x10\x00\x00\x00\x0a\x01\x00\x00\x00!xECNQSTN\r"
        );
        let (msgs, _) = parse(&answer("VSX-935"));
        assert_eq!(msgs, vec!["ECNVSX-935/60128/XX/0009B0123456"]);
        assert_eq!(model_of(&msgs[0]).as_deref(), Some("VSX-935"));
        assert_eq!(model_of("PWR01"), None);
        assert_eq!(model_of("ECN/60128"), None);
    }

    /// **A receiver's answer is gathered with its address, once**: it hears
    /// the question, answers twice, and something that is no answer is
    /// passed over — here a receiver standing on the loopback.
    #[test]
    fn a_receivers_answer_is_gathered_once_with_its_address() {
        let receiver = UdpSocket::bind("127.0.0.1:0").unwrap();
        let SocketAddr::V4(at) = receiver.local_addr().unwrap() else {
            unreachable!("bound on IPv4")
        };
        let answering = thread::spawn(move || {
            let mut buf = [0u8; 512];
            let (n, from) = receiver.recv_from(&mut buf).unwrap();
            receiver.send_to(b"not an answer", from).unwrap();
            receiver.send_to(&answer("VSX-935"), from).unwrap();
            receiver.send_to(&answer("VSX-935"), from).unwrap();
            buf[..n].to_vec()
        });
        let found = ask_at(Ipv4Addr::LOCALHOST, &[at], Duration::from_millis(500)).unwrap();
        assert_eq!(answering.join().unwrap(), question());
        assert_eq!(
            found,
            vec![Found {
                address: Ipv4Addr::LOCALHOST,
                model: "VSX-935".into()
            }]
        );
    }
}
