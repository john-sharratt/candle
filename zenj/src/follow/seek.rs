//! How a follower finds the ZenJ that has the decks, told nothing: it asks
//! aloud on every network of the house it is on, and the one with the decks
//! answers. Only a machine of the house is answered or believed.
//!
//! The follower asks and the master listens, so a follower's firewall need
//! let nothing in: an answer to what it sent is let through.

use std::net::{Ipv4Addr, SocketAddr};
use std::time::Duration;

use effector_bridge::scope::{nets, LocalNet};
use futures_util::stream::{FuturesUnordered, StreamExt};
use tokio::net::UdpSocket;
use tokio::time::timeout;

use super::pulse::of_the_house;

/// Where a master listens, by datagram for who asks and by TCP for who
/// follows.
pub const PORT: u16 = 8099;

const ASK: &[u8] = b"zenj: who has the decks?";
const ANSWER: &[u8] = b"zenj: I have the decks";

/// How long an answer is waited for.
const WAIT: Duration = Duration::from_secs(1);

/// Answer whoever asks on `socket`, for ever.
pub async fn answer(socket: UdpSocket) {
    let mut buf = [0u8; 64];
    loop {
        // An error is a peer's, told of a datagram that did not arrive.
        let Ok((len, from)) = socket.recv_from(&mut buf).await else {
            continue;
        };
        if &buf[..len] == ASK && of_the_house(from) {
            let _ = socket.send_to(ANSWER, from).await;
        }
    }
}

/// The address every machine on `net` hears.
fn all_of(net: &LocalNet) -> Ipv4Addr {
    Ipv4Addr::from(u32::from(net.own) | !u32::from(net.mask))
}

/// Who answers an ask from `own` to `to`.
async fn asked(own: Ipv4Addr, to: SocketAddr) -> Option<SocketAddr> {
    let socket = UdpSocket::bind((own, 0)).await.ok()?;
    socket.set_broadcast(true).ok()?;
    socket.send_to(ASK, to).await.ok()?;
    let mut buf = [0u8; 64];
    let heard = async {
        loop {
            if let Ok((len, from)) = socket.recv_from(&mut buf).await {
                if &buf[..len] == ANSWER && of_the_house(from) {
                    return from;
                }
            }
        }
    };
    timeout(WAIT, heard).await.ok()
}

/// The master listening on `port`, on this machine or a network it is on; the
/// first to answer.
pub async fn seek(port: u16) -> Option<SocketAddr> {
    let here = (Ipv4Addr::LOCALHOST, Ipv4Addr::LOCALHOST);
    let all = nets().into_iter().map(|n| (n.own, all_of(&n)));
    let asks: FuturesUnordered<_> = all
        .chain([here])
        .map(|(own, to)| asked(own, (to, port).into()))
        .collect();
    asks.filter_map(|a| async move { a }).boxed().next().await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_whole_network_is_asked() {
        let net = LocalNet {
            own: Ipv4Addr::new(192, 168, 1, 3),
            mask: Ipv4Addr::new(255, 255, 252, 0),
        };
        assert_eq!(all_of(&net), Ipv4Addr::new(192, 168, 3, 255));
    }

    /// **A master is found by asking**, and nobody is where none listens.
    #[tokio::test]
    async fn a_master_is_found_by_asking() {
        let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let at = socket.local_addr().unwrap();
        let answering = tokio::spawn(answer(socket));
        assert_eq!(seek(at.port()).await, Some(at));
        answering.abort();
        let _ = answering.await;
        assert_eq!(seek(at.port()).await, None);
    }
}
