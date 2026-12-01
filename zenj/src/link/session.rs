//! zenj in a Link session, listening (§4.2): every peer's discovery heard
//! on Link's multicast group, the session's timeline taken from them, and
//! the session's clock measured against ours by pinging a peer — so the
//! beat and the tempo rekordbox publishes on Link can be read at any
//! instant. zenj joins as a listener only: it sends no discovery of its
//! own, so it never changes the session's tempo or timeline.

use std::collections::HashMap;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use serde::Serialize;
use socket2::{Domain, Protocol, Socket, Type};

use super::clock::Measure;
use super::wire::{peer, ping, pong, Peer, Timeline, BYE, GROUP, PORT};

/// A peer not heard from this long has left.
pub const GONE: Duration = Duration::from_secs(5);
/// How often the session's clock is measured again.
pub const REMEASURE: Duration = Duration::from_secs(30);
/// How long one pong is waited for.
const PONG_WAIT: Duration = Duration::from_millis(100);
/// Pongs missed before a measurement is given up.
const MISSES: u32 = 10;

/// Microseconds on this machine's clock, from when zenj first asked.
pub fn host_micros() -> i64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_micros() as i64
}

/// The session as zenj last heard it.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct LinkView {
    pub peers: usize,
    pub bpm: Option<f64>,
    /// Whether the session's transport plays, when its peers share it.
    pub playing: Option<bool>,
    #[serde(skip)]
    pub timeline: Option<Timeline>,
    /// The session's ghost time less ours, in microseconds, once measured.
    pub offset_micros: Option<i64>,
}

impl LinkView {
    /// The session's beat at our time `host_micros`, once its clock is
    /// measured.
    pub fn beat_at(&self, host_micros: i64) -> Option<f64> {
        Some(self.timeline?.beat_at(host_micros + self.offset_micros?))
    }
}

/// The session's state from `peers`, heard at `now`: the timeline and
/// transport of the newest-heard peer with one.
fn view_of(peers: &HashMap<[u8; 8], (Peer, Instant)>, offset: Option<i64>) -> LinkView {
    let newest = peers
        .values()
        .filter(|(p, _)| p.timeline.is_some())
        .max_by_key(|(_, at)| *at)
        .map(|(p, _)| p);
    LinkView {
        peers: peers.len(),
        bpm: newest.and_then(|p| p.timeline).map(|t| t.bpm()),
        playing: newest.and_then(|p| p.playing),
        timeline: newest.and_then(|p| p.timeline),
        offset_micros: offset,
    }
}

fn discovery_socket() -> Result<UdpSocket, String> {
    let s =
        Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP)).map_err(|e| e.to_string())?;
    // rekordbox on this machine listens on the same port.
    s.set_reuse_address(true).map_err(|e| e.to_string())?;
    s.bind(&SocketAddr::from(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, PORT)).into())
        .map_err(|e| format!("Link's port {PORT}: {e}"))?;
    s.join_multicast_v4(&GROUP, &Ipv4Addr::UNSPECIFIED)
        .map_err(|e| format!("Link's group {GROUP}: {e}"))?;
    s.set_read_timeout(Some(Duration::from_millis(200)))
        .map_err(|e| e.to_string())?;
    Ok(s.into())
}

/// The session's clock against ours, measured by pinging `peer`.
fn measure(peer: SocketAddrV4) -> Result<Option<i64>, String> {
    let s =
        UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)).map_err(|e| e.to_string())?;
    s.set_read_timeout(Some(PONG_WAIT))
        .map_err(|e| e.to_string())?;
    let mut m = Measure::default();
    let mut prev = None;
    let mut misses = 0;
    let mut buf = [0u8; 512];
    while !m.done() && misses < MISSES {
        s.send_to(&ping(host_micros(), prev), peer)
            .map_err(|e| e.to_string())?;
        match s.recv_from(&mut buf) {
            Ok((n, _)) => match pong(&buf[..n]) {
                Some(p) => prev = Some(m.heard(&p, host_micros())),
                None => misses += 1,
            },
            Err(_) => misses += 1,
        }
    }
    Ok(m.offset())
}

/// Listen to the session until `stop`, publishing it to `out`.
pub fn listen(out: Arc<ArcSwap<LinkView>>, stop: Arc<AtomicBool>) -> Result<(), String> {
    let socket = discovery_socket()?;
    thread::Builder::new()
        .name("zenj-link".into())
        .spawn(move || {
            let mut peers: HashMap<[u8; 8], (Peer, Instant)> = HashMap::new();
            let mut offset: Option<i64> = None;
            let mut measured: Option<Instant> = None;
            let mut buf = [0u8; 512];
            while !stop.load(Ordering::Relaxed) {
                if let Ok((n, _)) = socket.recv_from(&mut buf) {
                    if let Some(p) = peer(&buf[..n]) {
                        if p.kind == BYE {
                            peers.remove(&p.node);
                        } else {
                            peers.insert(p.node, (p, Instant::now()));
                        }
                    }
                }
                peers.retain(|_, (_, at)| at.elapsed() < GONE);
                let due = measured.is_none_or(|at| at.elapsed() >= REMEASURE);
                let endpoint = peers.values().find_map(|(p, _)| p.endpoint);
                if let (true, Some(ep)) = (due, endpoint) {
                    measured = Some(Instant::now());
                    match measure(ep) {
                        Ok(Some(o)) => offset = Some(o),
                        Ok(None) => tracing::warn!("link: {ep} answered no pings"),
                        Err(e) => tracing::warn!("link: measuring {ep}: {e}"),
                    }
                }
                if peers.is_empty() {
                    offset = None;
                }
                out.store(Arc::new(view_of(&peers, offset)));
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::link::wire::build::alive;

    /// **The session is its newest peer's**: tempo, transport and timeline;
    /// with the clock measured, the beat at any instant of ours.
    #[test]
    fn the_session_is_its_peers() {
        let tl = Timeline {
            micros_per_beat: 500_000,
            beat_origin: 0,
            time_origin: 0,
        };
        let mep = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 1);
        let p = peer(&alive([1; 8], tl, true, mep)).unwrap();
        let peers = HashMap::from([(p.node, (p, Instant::now()))]);
        let v = view_of(&peers, Some(2_000_000));
        assert_eq!(v.peers, 1);
        assert_eq!(v.bpm, Some(120.0));
        assert_eq!(v.playing, Some(true));
        assert_eq!(v.beat_at(1_000_000), Some(6.0), "3 s of ghost time");
        assert_eq!(view_of(&peers, None).beat_at(0), None, "not measured");
        assert_eq!(view_of(&HashMap::new(), None), LinkView::default());
    }
}
