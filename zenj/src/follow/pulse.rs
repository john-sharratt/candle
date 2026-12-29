//! The part of a frame that must be fresh, sent on its own as a datagram: the
//! beat of each deck, which is master, the mixer, and what the house's lights
//! show. Each says the whole of it, so one lost is made good by the next, eight
//! milliseconds later, and is never asked for again; one overtaken is dropped.
//! The frames carry the same, so a house that lets no datagram through has it
//! from them.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr, UdpSocket};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

use super::feed::Feed;
use crate::clock;
use crate::deck::lamps::Lamps;
use crate::deck::{Deck, Snapshot};
use crate::mixer::Mixer;
use crate::music::TrackId;
use crate::rgb::glow::Glow;

/// How often one is sent: twice for each frame a screen draws at 60 a second.
const EVERY: Duration = Duration::from_millis(8);
/// How long they go on after the follower's connection is gone, which it is
/// making again meanwhile.
const AFTER: Duration = Duration::from_secs(90);
/// The longest datagram read; one sent is about half of what a packet holds.
pub const LONGEST: usize = 4096;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PulseDeck {
    pub number: u8,
    pub track: Option<TrackId>,
    pub bpm: f32,
    pub beat: Option<f64>,
    pub playing: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pulse {
    /// Which connection it goes with, as that one's frames say.
    pub run: u64,
    /// Its place among them and the frames ([`Feed::n`]).
    pub n: u64,
    pub at: DateTime<Local>,
    pub decks: Vec<PulseDeck>,
    pub master: Option<u8>,
    pub blind: Option<String>,
    pub mixer: Mixer,
    pub glow: Glow,
}

impl Pulse {
    pub fn of(run: u64, n: u64, snap: &Snapshot, mixer: &Mixer, glow: Glow) -> Pulse {
        let deck = |d: &Deck| PulseDeck {
            number: d.number,
            track: d.track.clone(),
            bpm: d.bpm,
            beat: d.beat,
            playing: d.playing,
        };
        Pulse {
            run,
            n,
            at: clock::now(),
            decks: snap.decks.iter().map(deck).collect(),
            master: snap.master,
            blind: snap.blind.clone(),
            mixer: mixer.clone(),
            glow,
        }
    }

    /// The decks as a screen reads them.
    pub fn snapshot(&self) -> Snapshot {
        let deck = |d: &PulseDeck| Deck {
            number: d.number,
            loaded: d.track.is_some(),
            track: d.track.clone(),
            song: None,
            bpm: d.bpm,
            position_ms: 0.0,
            beat: d.beat,
            playing: d.playing,
            looping: None,
            lamps: Lamps::default(),
        };
        Snapshot {
            decks: self.decks.iter().map(deck).collect(),
            master: self.master,
            blind: self.blind.clone(),
        }
    }
}

/// Whether pulses may be sent to `to`: a machine of the house, never a place
/// outside it.
pub fn of_the_house(to: SocketAddr) -> bool {
    match to.ip() {
        IpAddr::V4(ip) => ip.is_private() || ip.is_loopback(),
        IpAddr::V6(_) => false,
    }
}

/// Whom pulses go to now, each with the connection they go with: a follower
/// that connects again has the new one's alone.
pub type Followers = Arc<Mutex<HashMap<SocketAddr, u64>>>;

/// Send `feed`'s pulses to `to` as connection `run`, for as long as `held` is
/// held and [`AFTER`] it; where they come from. On a thread of its own, whose
/// sleep is to the millisecond: the runtime's is to Windows' tick of sixteen.
pub fn send(
    feed: Arc<Feed>,
    to: SocketAddr,
    run: u64,
    held: Weak<()>,
) -> std::io::Result<SocketAddr> {
    let socket = UdpSocket::bind("0.0.0.0:0")?;
    socket.connect(to)?;
    socket.set_nonblocking(true)?;
    let from = socket.local_addr()?;
    let followers = feed.followers.clone();
    let of = move || {
        followers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&to)
            .copied()
    };
    feed.followers
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(to, run);
    let pulses = thread::Builder::new().name("zenj-pulses".into());
    pulses.spawn(move || {
        let mut last_held = Instant::now();
        while of() == Some(run) && last_held.elapsed() < AFTER {
            thread::sleep(EVERY);
            if held.strong_count() > 0 {
                last_held = Instant::now();
            }
            let (snap, mixer) = (feed.snapshot.load(), feed.mixer.load());
            let p = Pulse::of(run, feed.n(), &snap, &mixer, feed.glow());
            // One the network will not take now is as one lost.
            let _ = socket.send(&serde_json::to_vec(&p).unwrap_or_default());
        }
    })?;
    Ok(from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::{Band, Knob};
    use crate::follow::frame::fixture::snapshot;

    /// **A pulse fits a packet and says what the scenes are moved by**, with
    /// two decks on, every knob set and as many lights as the house has room
    /// for.
    #[test]
    fn a_pulse_fits_a_packet() {
        let mut snap = snapshot("USRC11702967", 1234.567890123, true);
        let mut second = snap.decks[0].clone();
        second.number = 2;
        snap.decks.push(second);
        let mut mixer = Mixer::default();
        for d in [1, 2] {
            for k in [
                Knob::Fader(d),
                Knob::Trim(d),
                Knob::Filter(d),
                Knob::Tempo(d),
            ] {
                mixer.moved(k, 0.123_456_79);
            }
            for b in [Band::High, Band::Mid, Band::Low] {
                mixer.moved(Knob::Eq(d, b), 0.123_456_79);
            }
        }
        mixer.moved(Knob::Crossfader, 0.5);
        let glow = Glow {
            calm: false,
            lights: vec![[255, 255, 255]; 22],
            header: None,
        };
        let p = Pulse::of(u64::MAX, u64::MAX, &snap, &mixer, glow);
        let bytes = serde_json::to_vec(&p).unwrap();
        assert!(bytes.len() < 1400, "{}", bytes.len());
        let read: Pulse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(read.mixer, mixer);
        let (a, b) = (read.snapshot(), snap);
        assert_eq!(a.on_air().map(|d| d.number), Some(1));
        assert_eq!(a.decks[1].track, b.decks[1].track);
        assert_eq!(a.decks[1].bpm, b.decks[1].bpm);
    }

    #[test]
    fn pulses_stay_in_the_house() {
        for (to, may) in [
            ("192.168.1.3:5000", true),
            ("127.0.0.1:5000", true),
            ("8.8.8.8:5000", false),
        ] {
            assert_eq!(of_the_house(to.parse().unwrap()), may, "{to}");
        }
    }
}
