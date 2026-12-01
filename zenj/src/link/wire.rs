//! Ableton Link's messages, as Link's own source writes them
//! (`Ableton/link`, `include/ableton/discovery/v1/Messages.hpp` and
//! `link/v1/Messages.hpp`): discovery on multicast — every peer's
//! session, tempo and timeline — and the ping and pong a peer's clock is
//! measured by. Everything is big-endian.
//!
//! ```text
//! discovery  "_asdp_v\x01" type ttl group(2) node(8) entries…
//! measuring  "_link_v\x01" type entries…
//! an entry   key(4) size(4) value(size)
//! ```

use std::net::{Ipv4Addr, SocketAddrV4};

/// Discovery's multicast group and port.
pub const GROUP: Ipv4Addr = Ipv4Addr::new(224, 76, 78, 75);
pub const PORT: u16 = 20808;

const DISCOVERY: &[u8; 8] = b"_asdp_v\x01";
const MEASURING: &[u8; 8] = b"_link_v\x01";

/// A discovery message's type.
pub const ALIVE: u8 = 1;
pub const RESPONSE: u8 = 2;
pub const BYE: u8 = 3;
const PING: u8 = 1;
const PONG: u8 = 2;

const TIMELINE: &[u8; 4] = b"tmln";
const SESSION: &[u8; 4] = b"sess";
const START_STOP: &[u8; 4] = b"stst";
const ENDPOINT: &[u8; 4] = b"mep4";
const HOST_TIME: &[u8; 4] = b"__ht";
const GHOST_TIME: &[u8; 4] = b"__gt";
const PREV_GHOST_TIME: &[u8; 4] = b"_pgt";

/// A session's beats against its ghost time: `beat_origin` micro-beats at
/// `time_origin` microseconds, `micros_per_beat` apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timeline {
    pub micros_per_beat: i64,
    pub beat_origin: i64,
    pub time_origin: i64,
}

impl Timeline {
    pub fn bpm(&self) -> f64 {
        60e6 / self.micros_per_beat as f64
    }

    /// The beat at ghost time `ghost_micros`.
    pub fn beat_at(&self, ghost_micros: i64) -> f64 {
        (self.beat_origin as f64
            + (ghost_micros - self.time_origin) as f64 * 1e6 / self.micros_per_beat as f64)
            / 1e6
    }
}

/// What a peer says of itself on discovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Peer {
    pub kind: u8,
    pub node: [u8; 8],
    pub session: Option<[u8; 8]>,
    pub timeline: Option<Timeline>,
    /// Whether its transport plays, when it shares start and stop.
    pub playing: Option<bool>,
    /// Where its clock is measured.
    pub endpoint: Option<SocketAddrV4>,
}

fn i64_at(b: &[u8], at: usize) -> Option<i64> {
    Some(i64::from_be_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// Each entry of a payload: its key and its value.
fn entries(mut b: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    std::iter::from_fn(move || {
        let key = b.get(..4)?;
        let size = u32::from_be_bytes(b.get(4..8)?.try_into().ok()?) as usize;
        let value = b.get(8..8 + size)?;
        b = &b[8 + size..];
        Some((key, value))
    })
}

/// A discovery message, if `b` is one.
pub fn peer(b: &[u8]) -> Option<Peer> {
    if b.get(..8)? != DISCOVERY {
        return None;
    }
    let kind = *b.get(8)?;
    let node: [u8; 8] = b.get(12..20)?.try_into().ok()?;
    let mut p = Peer {
        kind,
        node,
        session: None,
        timeline: None,
        playing: None,
        endpoint: None,
    };
    for (key, v) in entries(&b[20..]) {
        match key {
            k if k == TIMELINE => {
                p.timeline = Some(Timeline {
                    micros_per_beat: i64_at(v, 0)?,
                    beat_origin: i64_at(v, 8)?,
                    time_origin: i64_at(v, 16)?,
                })
                .filter(|t| t.micros_per_beat > 0);
            }
            k if k == SESSION => p.session = v.get(..8).and_then(|s| s.try_into().ok()),
            k if k == START_STOP => p.playing = v.first().map(|b| *b != 0),
            k if k == ENDPOINT => {
                let ip = Ipv4Addr::from(u32::from_be_bytes(v.get(..4)?.try_into().ok()?));
                let port = u16::from_be_bytes(v.get(4..6)?.try_into().ok()?);
                p.endpoint = Some(SocketAddrV4::new(ip, port));
            }
            _ => {}
        }
    }
    Some(p)
}

fn entry(out: &mut Vec<u8>, key: &[u8; 4], value: &[u8]) {
    out.extend_from_slice(key);
    out.extend_from_slice(&(value.len() as u32).to_be_bytes());
    out.extend_from_slice(value);
}

/// A ping at host time `host_micros`, with the ghost time the last pong
/// said, if there was one.
pub fn ping(host_micros: i64, prev_ghost: Option<i64>) -> Vec<u8> {
    let mut out = MEASURING.to_vec();
    out.push(PING);
    entry(&mut out, HOST_TIME, &host_micros.to_be_bytes());
    if let Some(g) = prev_ghost {
        entry(&mut out, PREV_GHOST_TIME, &g.to_be_bytes());
    }
    out
}

/// A pong's times: the peer's ghost time as it answered, the ghost time our
/// ping passed back, and our ping's host time, echoed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pong {
    pub ghost: i64,
    pub prev_ghost: Option<i64>,
    pub host: Option<i64>,
}

/// A pong, if `b` is one.
pub fn pong(b: &[u8]) -> Option<Pong> {
    if b.get(..8)? != MEASURING || *b.get(8)? != PONG {
        return None;
    }
    let (mut ghost, mut prev_ghost, mut host) = (None, None, None);
    for (key, v) in entries(&b[9..]) {
        match key {
            k if k == GHOST_TIME => ghost = i64_at(v, 0),
            k if k == PREV_GHOST_TIME => prev_ghost = i64_at(v, 0),
            k if k == HOST_TIME => host = i64_at(v, 0),
            _ => {}
        }
    }
    Some(Pong {
        ghost: ghost?,
        prev_ghost,
        host,
    })
}

#[cfg(test)]
pub mod build {
    //! Messages as a Link peer writes them, for tests.

    use super::*;

    pub fn alive(node: [u8; 8], timeline: Timeline, playing: bool, mep: SocketAddrV4) -> Vec<u8> {
        let mut out = DISCOVERY.to_vec();
        out.extend_from_slice(&[ALIVE, 5, 0, 0]);
        out.extend_from_slice(&node);
        let mut tl = Vec::new();
        for v in [
            timeline.micros_per_beat,
            timeline.beat_origin,
            timeline.time_origin,
        ] {
            tl.extend_from_slice(&v.to_be_bytes());
        }
        entry(&mut out, TIMELINE, &tl);
        entry(&mut out, SESSION, &[9; 8]);
        let mut st = vec![u8::from(playing)];
        st.extend_from_slice(&0i64.to_be_bytes());
        st.extend_from_slice(&0i64.to_be_bytes());
        entry(&mut out, START_STOP, &st);
        let mut ep = u32::from(*mep.ip()).to_be_bytes().to_vec();
        ep.extend_from_slice(&mep.port().to_be_bytes());
        entry(&mut out, ENDPOINT, &ep);
        out
    }

    /// A peer's pong to `ping`, answered at ghost time `ghost`.
    pub fn pong(ghost: i64, ping: &[u8]) -> Vec<u8> {
        let mut out = MEASURING.to_vec();
        out.push(PONG);
        entry(&mut out, SESSION, &[9; 8]);
        entry(&mut out, GHOST_TIME, &ghost.to_be_bytes());
        out.extend_from_slice(&ping[9..]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TL: Timeline = Timeline {
        micros_per_beat: 500_000,
        beat_origin: 8_000_000,
        time_origin: 1_000_000,
    };

    /// **A peer's alive message reads as it was written**: its node, its
    /// session, 120 BPM, playing, its clock's endpoint.
    #[test]
    fn a_peers_alive_reads_back() {
        let mep = SocketAddrV4::new(Ipv4Addr::new(192, 168, 1, 2), 51_000);
        let b = build::alive([1, 2, 3, 4, 5, 6, 7, 8], TL, true, mep);
        assert_eq!(&b[..12], b"_asdp_v\x01\x01\x05\x00\x00");
        let p = peer(&b).unwrap();
        assert_eq!(
            p,
            Peer {
                kind: ALIVE,
                node: [1, 2, 3, 4, 5, 6, 7, 8],
                session: Some([9; 8]),
                timeline: Some(TL),
                playing: Some(true),
                endpoint: Some(mep),
            }
        );
        assert_eq!(TL.bpm(), 120.0);
        assert!(peer(b"_link_v\x01\x01").is_none());
    }

    /// **The beat at a ghost time is the timeline's**: 8 at its origin, a
    /// beat each half second after.
    #[test]
    fn the_beat_runs_from_the_timeline() {
        assert_eq!(TL.beat_at(1_000_000), 8.0);
        assert_eq!(TL.beat_at(2_000_000), 10.0);
        assert_eq!(TL.beat_at(750_000), 7.5);
    }

    /// **A ping is bytes as Link's are, and a pong to it reads back** with
    /// the ghost time and our host time echoed.
    #[test]
    fn a_ping_and_its_pong() {
        let p = ping(1_000, Some(42));
        assert_eq!(
            p,
            [
                b"_link_v\x01\x01".as_slice(),
                b"__ht\x00\x00\x00\x08",
                &1_000i64.to_be_bytes(),
                b"_pgt\x00\x00\x00\x08",
                &42i64.to_be_bytes(),
            ]
            .concat()
        );
        let back = build::pong(77_000, &p);
        assert_eq!(
            pong(&back),
            Some(Pong {
                ghost: 77_000,
                prev_ghost: Some(42),
                host: Some(1_000),
            })
        );
        assert_eq!(pong(&p), None, "a ping is no pong");
    }
}
