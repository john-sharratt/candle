//! The house's show, live on the machine that plays it
//! (`docs/house_lights.md` §6.9): a conductor ([`super::conductor`]) the asks
//! go to, and a thread of its own sending what it draws to the bulbs.
//!
//! The first ask reads every bulb and begins the thread; later asks join the
//! timeline it plays — now, interrupting, queued or at an instant — each
//! with its transition. Every [`TICK`] the thread draws the instant and sends
//! each light only a change, so no bulb is asked more often than the room's
//! bulbs keep up with; a keyed moment is sent at once and again. When the
//! timeline runs out, or is stopped, every bulb that said what it showed is
//! put back, and the stage is free for the next show.

use std::net::{Ipv4Addr, SocketAddrV4};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::proto::wiz::{Pilot, SigningKey, PORT};
use crate::scope::{in_house, LocalNet};

use super::arrange::Planned;
use super::conductor::{Conductor, Script};
use super::light::Light;
use super::player::{restore, Played, Wire, AGAIN};
use super::score::parse;
use super::transition::Transition;

/// How often the room is drawn and sent: a light is changed at most this
/// often — under the 17 a second the room's bulbs were measured at.
pub const TICK: Duration = Duration::from_millis(60);

/// A light of the show and where its bulb is on the network: an address, or
/// an address and port.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Placed {
    #[serde(flatten)]
    pub light: Light,
    pub address: String,
}

/// The time on the stage's clock: Unix milliseconds, the clock a DJ feed's
/// instants are on.
pub fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64() * 1_000.0)
}

struct Live {
    conductor: Conductor,
    lights: Vec<Light>,
}

/// A stage: at most one show at a time, live while its timeline lasts.
#[derive(Default)]
pub struct Stage {
    live: Arc<Mutex<Option<Live>>>,
}

fn lock(m: &Mutex<Option<Live>>) -> MutexGuard<'_, Option<Live>> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The machine's stage, which the agent's asks go to.
pub fn stage() -> &'static Stage {
    static STAGE: OnceLock<Stage> = OnceLock::new();
    STAGE.get_or_init(Stage::default)
}

/// Each light's bulb, refused when one is at no address or off the house
/// network.
pub fn addresses(placed: &[Placed], nets: &[LocalNet]) -> Result<Vec<SocketAddrV4>, String> {
    placed
        .iter()
        .map(|p| {
            let at = p
                .address
                .parse::<SocketAddrV4>()
                .or_else(|_| {
                    p.address
                        .parse::<Ipv4Addr>()
                        .map(|ip| SocketAddrV4::new(ip, PORT))
                })
                .map_err(|_| format!("{} is at no address: `{}`", p.light.name, p.address))?;
            if !in_house(nets, *at.ip()) {
                return Err(format!(
                    "{} at {} is not on the house network",
                    p.light.name,
                    at.ip()
                ));
            }
            Ok(at)
        })
        .collect()
}

fn seconds(ms: f64) -> String {
    format!("{:.0} s", (ms / 1_000.0).max(0.0))
}

impl Stage {
    /// Take `asks` onto the show on `placed`'s lights, signing with `key`,
    /// beginning the show when none plays; everything scheduled at or after
    /// `clear_from` is let go first. `ended` is told how the show came out
    /// once the room is put back. The line a caller reads, or why it was
    /// refused — nothing is taken when anything is wrong.
    pub fn ask(
        &self,
        placed: &[Placed],
        key: Option<SigningKey>,
        nets: &[LocalNet],
        asks: &[Planned],
        clear_from: Option<f64>,
        ended: impl FnOnce(Result<Played, String>) + Send + 'static,
    ) -> Result<String, String> {
        if placed.is_empty() {
            return Err("the show has no lights to play on".into());
        }
        let bulbs = addresses(placed, nets)?;
        let lights = placed.iter().map(|p| p.light.clone()).collect();
        self.play(lights, bulbs, key, asks, clear_from, ended)
    }

    /// [`Self::ask`] on bulbs already found.
    pub fn play(
        &self,
        lights: Vec<Light>,
        bulbs: Vec<SocketAddrV4>,
        key: Option<SigningKey>,
        asks: &[Planned],
        clear_from: Option<f64>,
        ended: impl FnOnce(Result<Played, String>) + Send + 'static,
    ) -> Result<String, String> {
        if asks.is_empty() {
            return Err("nothing was asked to play".into());
        }
        let scripts = asks
            .iter()
            .map(|a| {
                let score = parse(&a.score).map_err(|e| format!("{}: {e}", a.name))?;
                Script::new(&a.name, &score, &lights).map_err(|e| format!("{}: {e}", a.name))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let now = now_ms();
        let mut live = lock(&self.live);
        let begins = live.is_none();
        if let Some(l) = live.as_ref() {
            let names = |ls: &[Light]| ls.iter().map(|l| l.name.clone()).collect::<Vec<_>>();
            if names(&l.lights) != names(&lights) {
                return Err("a show is playing on other lights: stop it first".into());
            }
        }
        let l = live.get_or_insert_with(|| Live {
            conductor: Conductor::new(lights.len()),
            lights: lights.clone(),
        });
        if let Some(from) = clear_from {
            l.conductor.clear_from(from.max(now));
        }
        let mut said = Vec::new();
        for (a, s) in asks.iter().zip(scripts) {
            let at = l.conductor.ask(now, s, a.when, a.repeat, a.transition);
            said.push(match at - now {
                d if d <= 1.0 => format!("{} now", a.name),
                d => format!("{} in {}", a.name, seconds(d)),
            });
        }
        drop(live);
        if begins {
            let live = Arc::clone(&self.live);
            let spawned = thread::Builder::new()
                .name("light-show".into())
                .spawn(move || {
                    let came = run(&live, &bulbs, key.as_ref());
                    ended(came);
                });
            if let Err(e) = spawned {
                *lock(&self.live) = None;
                return Err(format!("the show could not be begun: {e}"));
            }
        }
        let n = lights.len();
        Ok(format!(
            "Playing on {n} lights: {}. Every light goes back to how it was when the show ends.",
            said.join("; ")
        ))
    }

    /// Hand the room back by `transition`; refused when nothing plays.
    pub fn stop(&self, transition: Transition) -> Result<String, String> {
        let mut live = lock(&self.live);
        let Some(l) = live.as_mut() else {
            return Err("no show is playing".into());
        };
        l.conductor.stop(now_ms(), transition);
        Ok("The show is ending: the room goes back to how it was.".into())
    }

    /// What plays and what waits, in a line.
    pub fn status(&self) -> String {
        let live = lock(&self.live);
        let Some(l) = live.as_ref() else {
            return "No show is playing.".into();
        };
        let now = now_ms();
        let playing = l
            .conductor
            .frame(now)
            .and_then(|f| f.playing)
            .unwrap_or_else(|| "nothing yet".into());
        let queued: Vec<String> = l
            .conductor
            .queued(now)
            .into_iter()
            .map(|(name, at)| format!("{name} in {}", seconds(at - now)))
            .collect();
        match queued.is_empty() {
            true => format!("Playing {playing}; nothing queued."),
            false => format!("Playing {playing}; then {}.", queued.join(", ")),
        }
    }

    /// Whether a show is live.
    pub fn playing(&self) -> bool {
        lock(&self.live).is_some()
    }
}

/// Draw and send the live show until its timeline runs out, then put the
/// room back.
fn run(
    live: &Mutex<Option<Live>>,
    bulbs: &[SocketAddrV4],
    key: Option<&SigningKey>,
) -> Result<Played, String> {
    let opened = Wire::open(key).and_then(|w| {
        let before = w.before(bulbs)?;
        Ok((w, before))
    });
    let (mut wire, before) = match opened {
        Ok(o) => o,
        Err(e) => {
            *lock(live) = None;
            return Err(e.to_string());
        }
    };
    let mut last: Vec<Option<Pilot>> = vec![None; bulbs.len()];
    let mut last_key = None;
    let mut frames = 0;
    loop {
        let t = now_ms();
        let (frame, done) = {
            let mut guard = lock(live);
            let Some(l) = guard.as_mut() else {
                break;
            };
            let frame = l.conductor.frame(t);
            let done = l.conductor.done(t);
            l.conductor.prune(t);
            if done {
                *guard = None;
            }
            (frame, done)
        };
        if let Some(f) = frame {
            frames += 1;
            let keyed = f.key.is_some() && f.key != last_key;
            last_key = f.key;
            let mut sent = Vec::new();
            for (i, cell) in f.cells.iter().enumerate() {
                let (Some(to), Some(p)) = (bulbs.get(i), cell.pilot().or(before[i])) else {
                    continue;
                };
                if last[i] != Some(p) || keyed {
                    wire.send(*to, p);
                    last[i] = Some(p);
                    sent.push((*to, p));
                }
            }
            if keyed {
                thread::sleep(AGAIN);
                for (to, p) in sent {
                    wire.send(to, p);
                }
            }
        }
        if done {
            break;
        }
        thread::sleep(TICK);
    }
    let restored = restore(&mut wire, bulbs, &before);
    Ok(Played {
        frames,
        sent: wire.sent,
        restored,
    })
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;
    use std::sync::mpsc;

    use super::*;
    use crate::proto::wiz_sim::{Behaviour, SimBulb};
    use crate::show::conductor::When;
    use crate::show::light::tests::square;

    fn house() -> Vec<LocalNet> {
        vec![LocalNet {
            own: Ipv4Addr::new(192, 168, 77, 1),
            mask: Ipv4Addr::new(255, 255, 255, 0),
        }]
    }

    fn placed(address: &str) -> Vec<Placed> {
        vec![Placed {
            light: square()[0].clone(),
            address: address.into(),
        }]
    }

    fn ask(name: &str, score: &str, when: When, repeat: bool, t: Transition) -> Planned {
        Planned {
            name: name.into(),
            score: score.into(),
            when,
            repeat,
            transition: t,
        }
    }

    /// **A show is refused before anything plays when anything in it is
    /// wrong**: its score, a light off the house network or at no address,
    /// no lights, nothing asked.
    #[test]
    fn a_wrong_show_is_refused_before_it_plays() {
        let s = Stage::default();
        let none = |_: Result<Played, String>| {};
        let red = ask("red", "1 bar: wash red", When::Now, true, Transition::Cut);
        let bad = ask("bad", "4 bars: sparkle", When::Now, true, Transition::Cut);
        assert!(s
            .ask(
                &placed("192.168.77.250"),
                None,
                &house(),
                &[bad],
                None,
                none
            )
            .unwrap_err()
            .starts_with("bad: line 1: `sparkle` is no layer"));
        assert_eq!(
            s.ask(
                &placed("10.9.9.9"),
                None,
                &house(),
                from_ref(&red),
                None,
                none
            ),
            Err("wiz_000001 at 10.9.9.9 is not on the house network".into())
        );
        assert_eq!(
            s.ask(
                &placed("the hall"),
                None,
                &house(),
                from_ref(&red),
                None,
                none
            ),
            Err("wiz_000001 is at no address: `the hall`".into())
        );
        assert_eq!(
            s.ask(&[], None, &house(), &[red], None, none),
            Err("the show has no lights to play on".into())
        );
        assert_eq!(
            s.ask(&placed("192.168.77.250"), None, &house(), &[], None, none),
            Err("nothing was asked to play".into())
        );
        assert!(!s.playing());
        assert_eq!(s.stop(Transition::Cut), Err("no show is playing".into()));
    }

    /// The harness: `n` simulated bulbs on the loopback, signed and late as
    /// the real ones are, the first `off` of them switched off at the wall,
    /// each warm white before the show.
    fn bulbs(n: usize, off: usize) -> (Vec<SimBulb>, Vec<Light>, SigningKey) {
        let key = SigningKey::parse("00112233445566778899aabbccddeeff").unwrap();
        let sims: Vec<SimBulb> = (0..n)
            .map(|i| {
                SimBulb::start(Behaviour {
                    key: Some(key),
                    reply: Duration::from_millis(15),
                    apply: Duration::from_millis(25),
                    ..Behaviour::new(&format!("a8bb5000{i:04}"))
                })
                .unwrap()
            })
            .collect();
        let warm = Pilot::White {
            kelvin: 2700,
            dimming: 80,
        };
        let socket = std::net::UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        for b in &sims {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs();
            socket
                .send_to(warm.signed(&key, ts).as_bytes(), b.addr())
                .unwrap();
        }
        for b in &sims {
            b.await_kelvin(2700);
        }
        for b in sims.iter().take(off) {
            b.set_silent(true);
        }
        let lights = (0..n)
            .map(|i| Light {
                name: format!("wiz_{i:06}"),
                angle: i as f64 * 360.0 / n as f64,
                depth: i as f64 / n as f64,
                run: if i % 2 == 0 { "a".into() } else { "b".into() },
            })
            .collect();
        (sims, lights, key)
    }

    /// **Against simulated bulbs: a show plays, a later ask interrupts it
    /// with its transition, a stop hands the room back — and the bulbs that
    /// were switched off are left alone while the rest come back to how they
    /// were.**
    #[test]
    fn a_live_show_plays_interrupts_stops_and_puts_the_room_back() {
        let (sims, lights, key) = bulbs(4, 1);
        let addrs: Vec<SocketAddrV4> = sims.iter().map(SimBulb::addr).collect();
        let stage = Stage::default();
        let (tx, rx) = mpsc::channel();
        let tx2 = tx.clone();
        let said = stage
            .play(
                lights.clone(),
                addrs.clone(),
                Some(key),
                &[ask(
                    "red",
                    "tempo 200\n1 bar: wash #ff0000",
                    When::Now,
                    true,
                    Transition::Cut,
                )],
                None,
                move |c| tx.send(c).unwrap(),
            )
            .unwrap();
        assert_eq!(
            said,
            "Playing on 4 lights: red now. Every light goes back to how it was when the show ends."
        );
        thread::sleep(Duration::from_millis(1_800));
        for b in &sims[1..] {
            assert_eq!(b.light().rgb, Some((255, 0, 0)), "red on every lit bulb");
        }
        stage
            .play(
                lights.clone(),
                addrs.clone(),
                Some(key),
                &[ask(
                    "blue",
                    "tempo 200\n1 bar: wash #0000ff",
                    When::Interrupt,
                    true,
                    Transition::Fade(2.0),
                )],
                None,
                move |c| tx2.send(c).unwrap(),
            )
            .unwrap();
        assert!(stage.status().starts_with("Playing "), "{}", stage.status());
        thread::sleep(Duration::from_millis(900));
        assert_eq!(
            sims[2].light().rgb,
            Some((0, 0, 255)),
            "blue once the fade has run"
        );
        let faded = sims[2]
            .shown()
            .iter()
            .any(|s| s.light.rgb.is_some_and(|(r, _, b)| r > 0 && b > 0));
        assert!(faded, "a colour between red and blue on the way");
        stage.stop(Transition::Cut).unwrap();
        let came = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        thread::sleep(Duration::from_millis(500));
        assert_eq!(came.restored, 3, "the three bulbs that answered");
        for b in &sims[1..] {
            let now = b.light();
            assert_eq!(
                (now.kelvin, now.dimming),
                (Some(2700), 80),
                "back to warm white"
            );
            assert!(b.refused().is_empty(), "every change signed");
        }
        assert!(
            sims[0].shown().iter().all(|s| s.light.rgb.is_none()),
            "the bulb that was off showed nothing of it"
        );
        assert!(!stage.playing());
    }

    /// **A queued script follows on the bulbs, and a once-only show ends of
    /// itself and puts the room back.**
    #[test]
    fn a_queued_script_follows_and_the_show_ends_of_itself() {
        let (sims, lights, key) = bulbs(2, 0);
        let addrs: Vec<SocketAddrV4> = sims.iter().map(SimBulb::addr).collect();
        let stage = Stage::default();
        let (tx, rx) = mpsc::channel();
        stage
            .play(
                lights,
                addrs,
                Some(key),
                &[
                    ask(
                        "green",
                        "tempo 200\n1 bar: wash #00ff00",
                        When::Now,
                        false,
                        Transition::Cut,
                    ),
                    ask(
                        "violet",
                        "tempo 200\n1 bar: wash #8000ff",
                        When::Queue,
                        false,
                        Transition::Hit,
                    ),
                ],
                None,
                move |c| tx.send(c).unwrap(),
            )
            .unwrap();
        let came = rx.recv_timeout(Duration::from_secs(10)).unwrap().unwrap();
        thread::sleep(Duration::from_millis(500));
        let shown: Vec<Option<(u8, u8, u8)>> =
            sims[0].shown().iter().map(|s| s.light.rgb).collect();
        let g = shown
            .iter()
            .position(|c| *c == Some((0, 255, 0)))
            .expect("green");
        let w = shown
            .iter()
            .position(|c| *c == Some((255, 255, 255)))
            .expect("the hit");
        let v = shown
            .iter()
            .position(|c| *c == Some((128, 0, 255)))
            .expect("violet");
        assert!(g < w && w < v, "green, the hit, then violet: {shown:?}");
        assert_eq!(came.restored, 2);
        assert_eq!(sims[0].light().kelvin, Some(2700));
    }
}
