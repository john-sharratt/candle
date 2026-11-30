//! A show begun on this machine: the score read and drawn on the room's
//! lights, each light's bulb checked to be on the house network, and the
//! show played on a thread of its own — answered at once, so whoever asked
//! is not held for the show's length. One show plays at a time: a second is
//! refused until the first has put the room back.

use std::net::{Ipv4Addr, SocketAddrV4};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use serde::{Deserialize, Serialize};

use crate::proto::wiz::{SigningKey, PORT};
use crate::scope::{in_house, LocalNet};

use super::light::Light;
use super::player::{play, Played};
use super::render::{end_ms, render};
use super::score::parse;

/// Whether a show is playing on this machine.
static PLAYING: AtomicBool = AtomicBool::new(false);

/// A light of the show and where its bulb is on the network.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Placed {
    #[serde(flatten)]
    pub light: Light,
    /// Its bulb's address on the house network.
    pub address: String,
}

/// The show `score` drawn on `placed` and begun on its own thread, signed
/// with `key` when there is one; `ended` is told how it came out once the
/// room is put back. The line a caller reads, or why it was refused.
pub fn begin(
    score: &str,
    placed: &[Placed],
    key: Option<SigningKey>,
    nets: &[LocalNet],
    ended: impl FnOnce(Result<Played, String>) + Send + 'static,
) -> Result<String, String> {
    let score = parse(score)?;
    if placed.is_empty() {
        return Err("the show has no lights to play on".into());
    }
    let lights: Vec<Light> = placed.iter().map(|p| p.light.clone()).collect();
    let frames = render(&score, &lights)?;
    let bulbs = placed
        .iter()
        .map(|p| {
            let ip: Ipv4Addr = p
                .address
                .parse()
                .map_err(|_| format!("{} is at no address: `{}`", p.light.name, p.address))?;
            if !in_house(nets, ip) {
                return Err(format!("{} at {ip} is not on the house network", p.light.name));
            }
            Ok(SocketAddrV4::new(ip, PORT))
        })
        .collect::<Result<Vec<_>, String>>()?;
    if PLAYING.swap(true, Ordering::AcqRel) {
        return Err("a show is playing: it ends, and puts the room back, before another \
                    begins"
            .into());
    }
    let (end, seconds) = (end_ms(&score), score.seconds());
    let spawned = thread::Builder::new()
        .name("light-show".into())
        .spawn(move || {
            let came = play(&frames, end, &bulbs, key.as_ref()).map_err(|e| e.to_string());
            PLAYING.store(false, Ordering::Release);
            ended(came);
        });
    if let Err(e) = spawned {
        PLAYING.store(false, Ordering::Release);
        return Err(format!("the show could not be begun: {e}"));
    }
    Ok(format!(
        "The show is playing: {seconds:.1} seconds on {} lights. Every light is put back as \
         it was when it ends.",
        placed.len()
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;
    use crate::show::light::tests::square;

    /// A house network where nothing answers.
    fn house() -> Vec<LocalNet> {
        vec![LocalNet {
            own: Ipv4Addr::new(192, 168, 77, 1),
            mask: Ipv4Addr::new(255, 255, 255, 0),
        }]
    }

    const NOBODY: &str = "192.168.77.250";

    fn placed(address: &str) -> Vec<Placed> {
        vec![Placed {
            light: square()[0].clone(),
            address: address.into(),
        }]
    }

    /// **A show is refused before it begins when anything in it is wrong**:
    /// its score, a light off the house network, a light with no address.
    #[test]
    fn a_wrong_show_is_refused_before_it_begins() {
        let none = |_: Result<Played, String>| {};
        let nets = house();
        assert_eq!(
            begin("4 bars: sparkle", &placed(NOBODY), None, &nets, none),
            Err("line 1: `sparkle` is no layer: wash, beam, counter, tide, call, spectrum, \
                 strobe, black, hit or handback"
                .into())
        );
        assert_eq!(
            begin("1 beat: hit", &placed("10.9.9.9"), None, &nets, none),
            Err("wiz_000001 at 10.9.9.9 is not on the house network".into())
        );
        assert_eq!(
            begin("1 beat: hit", &placed("the hall"), None, &nets, none),
            Err("wiz_000001 is at no address: `the hall`".into())
        );
        assert_eq!(
            begin("1 beat: hit", &[], None, &nets, none),
            Err("the show has no lights to play on".into())
        );
    }

    /// **A show answers at once and plays on; a second waits for it.**
    #[test]
    fn a_show_answers_at_once_and_one_plays_at_a_time() {
        // The show sends to an address on the house network where nothing
        // answers: what is asserted here is the stage, not the light, which
        // the player's own tests see on simulated bulbs.
        let (tx, rx) = mpsc::channel();
        let said = begin(
            "tempo 200\n1 beat: wash red",
            &placed(NOBODY),
            None,
            &house(),
            move |came| tx.send(came).unwrap(),
        )
        .unwrap();
        assert_eq!(
            said,
            "The show is playing: 0.3 seconds on 1 lights. Every light is put back as it was \
             when it ends."
        );
        assert_eq!(
            begin("1 beat: hit", &placed(NOBODY), None, &house(), |_| {}),
            Err("a show is playing: it ends, and puts the room back, before another begins".into())
        );
        let came = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(came.frames, 4);
        assert_eq!(came.restored, 0, "nothing answered");
        assert!(begin("1 beat: hit", &placed(NOBODY), None, &house(), |_| {}).is_ok());
    }
}
