//! A show played on the bulbs: every bulb is read first, the frames are sent
//! at their times — only what changed, each change signed with the home's key
//! when the house holds one, a key moment sent twice — and at the end every
//! bulb that answered is put back to what it showed before, sent twice. A
//! light the score hands back is given its before-state then too.
//!
//! It blocks for the show's length: whoever plays one gives it a thread.

use std::collections::HashMap;
use std::io::{self, ErrorKind};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::proto::wiz::{read, Pilot, Reading, SigningKey, GET_PILOT};

use super::render::Frame;

/// How long the bulbs are given to say what they show before the show.
pub const READ_FOR: Duration = Duration::from_millis(1200);
/// How often a bulb that has not said what it shows is asked again.
pub const ASK_AGAIN: Duration = Duration::from_millis(300);
/// How long after a key moment it is sent again.
pub const AGAIN: Duration = Duration::from_millis(15);
/// How long after the room is put back it is put back again: one lost
/// datagram is one bulb left as the show left it.
pub const RESTORE_AGAIN: Duration = Duration::from_millis(300);

/// What came of a show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Played {
    pub frames: usize,
    /// The changes sent.
    pub sent: usize,
    /// The bulbs that said what they showed before it, and were put back.
    pub restored: usize,
}

/// What a bulb reading `r` is told to show it again.
pub fn again(r: &Reading) -> Pilot {
    let dimming = r.dimming.unwrap_or(100);
    if !r.on {
        return Pilot::Off;
    }
    match (r.scene, r.kelvin, r.colour) {
        (Some(id), _, _) if id != 0 => Pilot::Scene {
            id,
            speed: 100,
            dimming,
        },
        (_, Some(kelvin), _) => Pilot::White { kelvin, dimming },
        (_, _, Some((r, g, b))) => Pilot::Colour { r, g, b, dimming },
        _ => Pilot::White {
            kelvin: 2700,
            dimming,
        },
    }
}

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The socket a show is sent through, signing with the home's key when there
/// is one, and counting what went.
pub(crate) struct Wire {
    socket: UdpSocket,
    key: Option<SigningKey>,
    pub(crate) sent: usize,
}

impl Wire {
    pub(crate) fn open(key: Option<SigningKey>) -> io::Result<Wire> {
        Ok(Wire {
            socket: UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?,
            key,
            sent: 0,
        })
    }

    /// Sign what is sent from now on with `key`.
    pub(crate) fn set_key(&mut self, key: Option<SigningKey>) {
        self.key = key;
    }

    pub(crate) fn send(&mut self, to: SocketAddrV4, p: Pilot) {
        let msg = match &self.key {
            Some(k) => p.signed(k, now_s()),
            None => p.message(),
        };
        // UDP: a send that fails is a change lost, as one dropped on the way.
        if self.socket.send_to(msg.as_bytes(), to).is_ok() {
            self.sent += 1;
        }
    }

    /// Take what bulbs say without waiting for it ([`Self::heard`]).
    pub(crate) fn listen(&self) -> io::Result<()> {
        self.socket.set_nonblocking(true)
    }

    /// Ask the bulb at `to` what it shows. One lost is asked again later.
    pub(crate) fn ask(&self, to: SocketAddrV4) {
        let _ = self.socket.send_to(GET_PILOT.as_bytes(), to);
    }

    /// What bulbs have said they show since last asked for, a bulb's answers
    /// to its changes passed over: those name no bulb.
    pub(crate) fn heard(&self) -> Vec<(SocketAddrV4, Reading)> {
        let mut heard = Vec::new();
        let mut buf = [0u8; 2048];
        loop {
            match self.socket.recv_from(&mut buf) {
                Ok((n, SocketAddr::V4(from))) => {
                    if let Some(r) = read(&buf[..n]).ok().filter(|r| !r.mac.is_empty()) {
                        heard.push((from, r));
                    }
                }
                Ok(_) => {}
                // Windows' word that nothing listens at a bulb's address.
                Err(e) if e.kind() == ErrorKind::ConnectionReset => {}
                Err(_) => return heard,
            }
        }
    }

    /// What each of `bulbs` shows, by asking — again every [`ASK_AGAIN`] of
    /// the ones that have not said, since one lost datagram is one bulb the
    /// room could never be put back for; `None` for one that did not say in
    /// [`READ_FOR`].
    pub(crate) fn before(&self, bulbs: &[SocketAddrV4]) -> io::Result<Vec<Option<Pilot>>> {
        let mut heard: HashMap<SocketAddrV4, Pilot> = HashMap::new();
        let deadline = Instant::now() + READ_FOR;
        let mut asked = Instant::now() - ASK_AGAIN;
        let mut buf = [0u8; 2048];
        while heard.len() < bulbs.len() {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            if now.duration_since(asked) >= ASK_AGAIN {
                for to in bulbs.iter().filter(|b| !heard.contains_key(b)) {
                    self.socket.send_to(GET_PILOT.as_bytes(), to)?;
                }
                asked = now;
            }
            let wait = (asked + ASK_AGAIN)
                .min(deadline)
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(1));
            self.socket.set_read_timeout(Some(wait))?;
            match self.socket.recv_from(&mut buf) {
                Ok((n, SocketAddr::V4(from))) => {
                    if let Ok(r) = read(&buf[..n]) {
                        heard.insert(from, again(&r));
                    }
                }
                Ok(_) => {}
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(e) if e.kind() == ErrorKind::ConnectionReset => {}
                Err(e) => return Err(e),
            }
        }
        Ok(bulbs.iter().map(|b| heard.get(b).copied()).collect())
    }
}

/// Put every bulb that said what it showed back to it, sent twice; how many
/// were.
pub(crate) fn restore(wire: &mut Wire, bulbs: &[SocketAddrV4], before: &[Option<Pilot>]) -> usize {
    let mut restored = 0;
    for round in 0..2 {
        if round == 1 {
            thread::sleep(RESTORE_AGAIN);
        }
        for (to, was) in bulbs.iter().zip(before) {
            if let Some(p) = was {
                wire.send(*to, *p);
                restored += usize::from(round == 0);
            }
        }
    }
    restored
}

/// Play `frames`, ending at `end_ms`, on `bulbs` — the bulb of each light, in
/// the frames' order — signing with `key` when there is one.
pub fn play(
    frames: &[Frame],
    end_ms: f64,
    bulbs: &[SocketAddrV4],
    key: Option<&SigningKey>,
) -> io::Result<Played> {
    let mut wire = Wire::open(key.copied())?;
    let before = wire.before(bulbs)?;
    let mut last: Vec<Option<Pilot>> = vec![None; bulbs.len()];
    let start = Instant::now();
    let wait_until = |ms: f64| {
        let due = start + Duration::from_secs_f64(ms.max(0.0) / 1000.0);
        let left = due.saturating_duration_since(Instant::now());
        if !left.is_zero() {
            thread::sleep(left);
        }
    };
    for frame in frames {
        wait_until(frame.at_ms);
        let mut changed = Vec::new();
        for (i, want) in frame.lights.iter().enumerate() {
            let Some(to) = bulbs.get(i).copied() else {
                continue;
            };
            let Some(p) = want.or(before[i]) else {
                continue;
            };
            if last[i] != Some(p) || frame.key {
                wire.send(to, p);
                last[i] = Some(p);
                changed.push((to, p));
            }
        }
        if frame.key {
            thread::sleep(AGAIN);
            for (to, p) in changed {
                wire.send(to, p);
            }
        }
    }
    wait_until(end_ms);
    let restored = restore(&mut wire, bulbs, &before);
    Ok(Played {
        frames: frames.len(),
        sent: wire.sent,
        restored,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::wiz::read as read_pilot;
    use crate::proto::wiz_sim::{Behaviour, Light, SimBulb};
    use crate::show::colour::Glow;
    use crate::show::light::tests::square;
    use crate::show::render::{end_ms, render};
    use crate::show::score::parse;

    const KEY: &str = "00112233445566778899aabbccddeeff";

    fn bulb(mac: &str) -> SimBulb {
        SimBulb::start(Behaviour {
            key: Some(SigningKey::parse(KEY).unwrap()),
            ..Behaviour::new(mac)
        })
        .unwrap()
    }

    /// Set `b` to `p` before a show, signed, and wait for it to show.
    fn set(b: &SimBulb, p: Pilot) {
        let key = SigningKey::parse(KEY).unwrap();
        let s = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        s.send_to(p.signed(&key, now_s()).as_bytes(), b.addr())
            .unwrap();
        thread::sleep(Duration::from_millis(100));
    }

    /// **A bulb that loses what it is asked is asked again** until it says
    /// what it shows: of eight bulbs each losing half of what reaches them,
    /// every one is read.
    #[test]
    fn a_bulb_that_loses_the_question_is_asked_again() {
        let sims: Vec<SimBulb> = (0..8)
            .map(|i| {
                SimBulb::start(Behaviour {
                    key: Some(SigningKey::parse(KEY).unwrap()),
                    loss: 0.5,
                    seed: 7 + i,
                    ..Behaviour::new(&format!("a8bb5000a{i:03}"))
                })
                .unwrap()
            })
            .collect();
        let addrs: Vec<SocketAddrV4> = sims.iter().map(SimBulb::addr).collect();
        let read = Wire::open(None).unwrap().before(&addrs).unwrap();
        assert!(read.iter().all(Option::is_some), "{read:?}");
        assert!(
            sims.iter().any(|s| s.counts().1 > 0),
            "some questions were lost on the way"
        );
    }

    /// **A bulb's reading is what tells it to show the same again.**
    #[test]
    fn a_reading_says_what_to_show_again() {
        let r = |json: &str| read_pilot(json.as_bytes()).unwrap();
        assert_eq!(again(&r(r#"{"result":{"state":false}}"#)), Pilot::Off);
        assert_eq!(
            again(&r(r#"{"result":{"state":true,"temp":2700,"dimming":80}}"#)),
            Pilot::White {
                kelvin: 2700,
                dimming: 80
            }
        );
        assert_eq!(
            again(&r(
                r#"{"result":{"state":true,"r":0,"g":0,"b":255,"dimming":100}}"#
            )),
            Pilot::Colour {
                r: 0,
                g: 0,
                b: 255,
                dimming: 100
            }
        );
        assert_eq!(
            again(&r(r#"{"result":{"state":true,"sceneId":12,"dimming":60}}"#)),
            Pilot::Scene {
                id: 12,
                speed: 100,
                dimming: 60
            }
        );
    }

    /// **A show plays on real sockets, signed, and the room is put back**:
    /// two bulbs, one warm white and one off before it, are red through the
    /// show and as they were after.
    #[test]
    fn a_show_plays_and_the_room_is_put_back() {
        let (a, b) = (bulb("a8bb50000001"), bulb("a8bb50000002"));
        set(
            &a,
            Pilot::White {
                kelvin: 2700,
                dimming: 80,
            },
        );
        let score = parse("tempo 200\n2 beats: wash red").unwrap();
        let lights = &square()[..2];
        let frames = render(&score, lights).unwrap();
        let key = SigningKey::parse(KEY).unwrap();
        let played = play(&frames, end_ms(&score), &[a.addr(), b.addr()], Some(&key)).unwrap();
        thread::sleep(Duration::from_millis(400));
        assert_eq!(played.frames, 8);
        assert_eq!(played.restored, 2, "both bulbs said what they showed");
        let red = Light {
            on: true,
            rgb: Some((255, 0, 0)),
            kelvin: None,
            scene: None,
            dimming: 100,
        };
        for bulb in [&a, &b] {
            assert!(
                bulb.shown().iter().any(|s| s.light == red),
                "red in the show"
            );
            assert!(bulb.refused().is_empty(), "every change signed");
        }
        assert_eq!(a.light().kelvin, Some(2700), "the warm white back");
        assert_eq!(a.light().dimming, 80);
        assert!(!b.light().on, "the one that was off, off again");
        // Only changes go: the red is sent once, not on every sixteenth.
        assert!(played.sent <= 2 + 2 * 2, "{} sent", played.sent);
    }

    /// **A light handed back shows what it did before, while the show goes
    /// on elsewhere.**
    #[test]
    fn a_light_handed_back_shows_what_it_did_before() {
        let a = bulb("a8bb50000003");
        set(
            &a,
            Pilot::Colour {
                r: 0,
                g: 255,
                b: 0,
                dimming: 50,
            },
        );
        let score = parse("tempo 200\n1 beat: wash #0000ff\n1 beat: handback").unwrap();
        let frames = render(&score, &square()[..1]).unwrap();
        let key = SigningKey::parse(KEY).unwrap();
        play(&frames, end_ms(&score), &[a.addr()], Some(&key)).unwrap();
        thread::sleep(Duration::from_millis(400));
        let shown: Vec<Option<(u8, u8, u8)>> = a.shown().iter().map(|s| s.light.rgb).collect();
        let blue = Glow::hue(240.0).pilot();
        assert!(matches!(blue, Pilot::Colour { b: 255, .. }));
        assert!(shown.contains(&Some((0, 0, 255))), "blue in the show");
        assert_eq!(a.light().rgb, Some((0, 255, 0)), "green again");
    }
}
