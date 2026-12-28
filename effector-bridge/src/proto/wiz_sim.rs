//! A WiZ bulb in software, over real UDP on the loopback, for the tests of
//! everything that drives bulbs: it answers as firmware 1.38 does, at the
//! delays a real bulb has, and loses what a real network loses.
//!
//! - **It is reached like a bulb**: JSON datagrams to its socket, answered to
//!   the sender's. `getPilot` and `getSystemConfig` answer anyone; a
//!   `setPilot` with a home key set must be signed with it ([`super::wiz`]) —
//!   unsigned is refused `-32602 Invalid params`, a wrong or stale signature
//!   `-32605`, as the real bulbs refuse them.
//! - **It is late as a bulb is late**: an answer leaves [`Behaviour::reply`]
//!   after the datagram came, and a change shows [`Behaviour::apply`] after.
//! - **It loses as a network loses**: each datagram coming in is dropped with
//!   [`Behaviour::loss`], from a seed, so a test's losses are the same every
//!   run; and it can be made silent, a bulb switched off at the wall.
//! - **It remembers what it showed and when** ([`SimBulb::shown`]), which is
//!   what a test asserts on: the light in the room, not the datagrams.

use std::io::ErrorKind;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use hmac::{Hmac, Mac};
use serde_json::{json, Value};
use sha2::Sha256;

use super::wiz::SigningKey;

/// How old a signature may be before it is refused, in seconds.
pub const SIGNATURE_WINDOW_S: u64 = 30;

/// How a simulated bulb behaves.
#[derive(Debug, Clone)]
pub struct Behaviour {
    /// Its hardware address as it writes it: twelve hex digits.
    pub mac: String,
    /// The home's key: with one, a change must be signed with it.
    pub key: Option<SigningKey>,
    /// How long after a datagram its answer leaves.
    pub reply: Duration,
    /// How long after a change comes it shows.
    pub apply: Duration,
    /// The share of datagrams coming in that are lost, `0..=1`.
    pub loss: f64,
    /// The seed its losses are drawn from.
    pub seed: u64,
}

impl Behaviour {
    /// A bulb at `mac` that answers in 20 ms, shows a change in 30 ms, loses
    /// nothing and asks for no signature.
    pub fn new(mac: &str) -> Behaviour {
        Behaviour {
            mac: mac.to_string(),
            key: None,
            reply: Duration::from_millis(20),
            apply: Duration::from_millis(30),
            loss: 0.0,
            seed: 1,
        }
    }
}

/// What a bulb shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Light {
    pub on: bool,
    pub rgb: Option<(u8, u8, u8)>,
    pub kelvin: Option<u16>,
    pub scene: Option<u8>,
    pub dimming: u8,
}

/// One change the bulb showed, and when.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shown {
    pub at: Instant,
    pub light: Light,
}

#[derive(Debug, Default)]
struct Log {
    shown: Vec<Shown>,
    now: Light,
    received: usize,
    dropped: usize,
    refused: Vec<i64>,
    silent: bool,
    /// When the last change it took was signed; 0 since it was powered.
    signed: u64,
}

enum Due {
    Reply(SocketAddrV4, Vec<u8>),
    Show(Light),
}

/// A simulated bulb, answering on its own thread until dropped.
pub struct SimBulb {
    addr: SocketAddrV4,
    log: Arc<Mutex<Log>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

fn lock(log: &Mutex<Log>) -> MutexGuard<'_, Log> {
    log.lock().unwrap_or_else(|e| e.into_inner())
}

impl SimBulb {
    /// A bulb answering on the loopback, at an address of its own.
    pub fn start(b: Behaviour) -> std::io::Result<SimBulb> {
        let socket = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0))?;
        socket.set_read_timeout(Some(Duration::from_millis(1)))?;
        let SocketAddr::V4(addr) = socket.local_addr()? else {
            unreachable!("bound on IPv4")
        };
        let log = Arc::new(Mutex::new(Log::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (log, stop) = (log.clone(), stop.clone());
            thread::Builder::new()
                .name(format!("wiz-sim-{}", b.mac))
                .spawn(move || serve(socket, b, log, stop))?
        };
        Ok(SimBulb {
            addr,
            log,
            stop,
            thread: Some(thread),
        })
    }

    /// Where it answers.
    pub fn addr(&self) -> SocketAddrV4 {
        self.addr
    }

    /// Every change it has shown, in order.
    pub fn shown(&self) -> Vec<Shown> {
        lock(&self.log).shown.clone()
    }

    /// What it shows now.
    pub fn light(&self) -> Light {
        lock(&self.log).now
    }

    /// The datagrams it took in, and those it lost.
    pub fn counts(&self) -> (usize, usize) {
        let l = lock(&self.log);
        (l.received, l.dropped)
    }

    /// The error codes of the changes it refused.
    pub fn refused(&self) -> Vec<i64> {
        lock(&self.log).refused.clone()
    }

    /// Have it show white at `kelvin`, `dimming` bright, from the start: what
    /// a harness finds the bulb at, put there and not sent.
    pub fn begin_white(&self, kelvin: u16, dimming: u8) {
        lock(&self.log).now = Light {
            on: true,
            kelvin: Some(kelvin),
            dimming,
            rgb: None,
            scene: None,
        };
    }

    /// Wait until it shows white at `kelvin`, for a harness that must know a
    /// change has landed before going on; panics after five seconds.
    pub fn await_kelvin(&self, kelvin: u16) {
        let until = Instant::now() + Duration::from_secs(5);
        while self.light().kelvin != Some(kelvin) {
            assert!(
                Instant::now() < until,
                "{} never showed {kelvin} K",
                self.addr
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    /// Cut its power and give it back: it shows its own power-on look, and
    /// has taken no change.
    pub fn restart(&self) {
        let mut l = lock(&self.log);
        l.now = Light {
            on: true,
            kelvin: Some(2700),
            dimming: 100,
            rgb: None,
            scene: Some(11),
        };
        l.signed = 0;
    }

    /// Make it answer nothing and show nothing new, or answer again.
    pub fn set_silent(&self, silent: bool) {
        lock(&self.log).silent = silent;
    }
}

impl Drop for SimBulb {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// A small deterministic draw: xorshift64.
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> f64 {
        let mut x = self.0.max(1);
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn serve(socket: UdpSocket, b: Behaviour, log: Arc<Mutex<Log>>, stop: Arc<AtomicBool>) {
    let mut draw = Draw(b.seed);
    let mut due: Vec<(Instant, Due)> = Vec::new();
    let mut buf = [0u8; 2048];
    while !stop.load(Ordering::Relaxed) {
        match socket.recv_from(&mut buf) {
            Ok((n, SocketAddr::V4(from))) => {
                let now = Instant::now();
                let mut l = lock(&log);
                if l.silent || draw.next() < b.loss {
                    l.dropped += 1;
                    continue;
                }
                l.received += 1;
                let (answer, show) = take(&b, &mut l, &buf[..n]);
                drop(l);
                due.push((now + b.reply, Due::Reply(from, answer)));
                if let Some(light) = show {
                    due.push((now + b.apply, Due::Show(light)));
                }
            }
            Ok(_) => {}
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
            Err(e) if e.kind() == ErrorKind::ConnectionReset => {}
            Err(_) => return,
        }
        let now = Instant::now();
        let mut i = 0;
        while i < due.len() {
            if due[i].0 > now {
                i += 1;
                continue;
            }
            let (at, what) = due.remove(i);
            match what {
                Due::Reply(to, bytes) => {
                    let _ = socket.send_to(&bytes, to);
                }
                Due::Show(light) => {
                    let mut l = lock(&log);
                    l.now = light;
                    l.shown.push(Shown { at, light });
                }
            }
        }
    }
}

/// The raw text of a message's `params` object, exactly as sent: what its
/// signature is over.
pub fn raw_params(text: &str) -> Option<&str> {
    let start = text.find(r#""params":"#)? + r#""params":"#.len();
    let rest = &text[start..];
    let open = rest.find('{')?;
    let mut depth = 0usize;
    for (i, c) in rest[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&rest[open..open + i + 1]);
                }
            }
            _ => {}
        }
    }
    None
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn answer(method: &str, body: Value) -> Vec<u8> {
    let mut v = json!({"method": method, "env": "pro"});
    if let Some(o) = v.as_object_mut() {
        match body.get("error") {
            Some(e) => o.insert("error".into(), e.clone()),
            None => o.insert("result".into(), body),
        };
    }
    v.to_string().into_bytes()
}

fn refuse(l: &mut Log, method: &str, code: i64, message: &str) -> (Vec<u8>, Option<Light>) {
    l.refused.push(code);
    (
        answer(method, json!({"error": {"code": code, "message": message}})),
        None,
    )
}

/// What a signed change must carry, checked against `key`: why it is refused,
/// if it is.
fn check_signature(text: &str, v: &Value, key: &SigningKey) -> Result<(), (i64, &'static str)> {
    let invalid = (-32602, "Invalid params");
    let raw = raw_params(text).ok_or(invalid)?;
    let ts = v["params"]["sigTs"].as_u64().ok_or(invalid)?;
    let hmac = v["hmac"].as_str().ok_or(invalid)?;
    let mut mac = Hmac::<Sha256>::new_from_slice(key.bytes()).expect("HMAC takes any key");
    mac.update(raw.as_bytes());
    let want = STANDARD.encode(mac.finalize().into_bytes());
    if want != hmac {
        return Err((-32605, "Security error"));
    }
    if unix_now().saturating_sub(ts) > SIGNATURE_WINDOW_S {
        return Err((-32605, "Security error"));
    }
    Ok(())
}

/// A light after `params` is applied to `was`.
fn applied(was: Light, params: &Value) -> Light {
    let small = |k: &str| params[k].as_u64();
    if params["state"].as_bool() == Some(false) {
        return Light { on: false, ..was };
    }
    let mut l = Light { on: true, ..was };
    if let (Some(r), Some(g), Some(b)) = (small("r"), small("g"), small("b")) {
        l.rgb = Some((r as u8, g as u8, b as u8));
        l.kelvin = None;
        l.scene = None;
    }
    if let Some(k) = small("temp") {
        l.kelvin = Some(k as u16);
        l.rgb = None;
        l.scene = None;
    }
    if let Some(s) = small("sceneId") {
        l.scene = Some(s as u8);
        l.rgb = None;
        l.kelvin = None;
    }
    if let Some(d) = small("dimming") {
        l.dimming = d as u8;
    }
    l
}

/// One datagram taken: the answer it is owed, and the light it asks for.
fn take(b: &Behaviour, l: &mut Log, bytes: &[u8]) -> (Vec<u8>, Option<Light>) {
    let text = String::from_utf8_lossy(bytes);
    let Ok(v) = serde_json::from_str::<Value>(&text) else {
        return refuse(l, "", -32700, "Parse error");
    };
    let method = v["method"].as_str().unwrap_or_default().to_string();
    match method.as_str() {
        "getPilot" => {
            let mut r =
                json!({"mac": b.mac, "rssi": -60, "state": l.now.on, "dimming": l.now.dimming});
            if let Some((red, green, blue)) = l.now.rgb {
                r["r"] = json!(red);
                r["g"] = json!(green);
                r["b"] = json!(blue);
            }
            if let Some(k) = l.now.kelvin {
                r["temp"] = json!(k);
            }
            r["sceneId"] = json!(l.now.scene.unwrap_or(0));
            if b.key.is_some() {
                r["sigTs"] = json!(l.signed);
            }
            (answer("getPilot", r), None)
        }
        "getSystemConfig" => (
            answer(
                "getSystemConfig",
                json!({"mac": b.mac, "moduleName": "ESP25_SHRGB_01", "fwVersion": "1.38.0"}),
            ),
            None,
        ),
        "setPilot" | "pulse" => {
            if let Some(key) = &b.key {
                if let Err((code, message)) = check_signature(&text, &v, key) {
                    return refuse(l, &method, code, message);
                }
                l.signed = v["params"]["sigTs"].as_u64().unwrap_or(0);
            }
            let show = (method == "setPilot").then(|| applied(l.now, &v["params"]));
            (answer(&method, json!({"success": true})), show)
        }
        _ => refuse(l, &method, -32601, "Method not found"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::wiz::{read, took, Pilot, GET_PILOT};

    const KEY: &str = "00112233445566778899aabbccddeeff";

    fn key() -> SigningKey {
        SigningKey::parse(KEY).unwrap()
    }

    /// Send `msg` to `bulb` and wait for its answer.
    fn ask(bulb: &SimBulb, msg: &str) -> (Vec<u8>, Duration) {
        let s = UdpSocket::bind("127.0.0.1:0").unwrap();
        s.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        let sent = Instant::now();
        s.send_to(msg.as_bytes(), bulb.addr()).unwrap();
        let mut buf = [0u8; 2048];
        let n = s.recv(&mut buf).unwrap();
        (buf[..n].to_vec(), sent.elapsed())
    }

    fn wait_shown(bulb: &SimBulb, n: usize) {
        let until = Instant::now() + Duration::from_secs(1);
        while bulb.shown().len() < n && Instant::now() < until {
            thread::sleep(Duration::from_millis(2));
        }
    }

    /// **A signed change is taken, answered after its reply delay and shown
    /// after its apply delay**, and a reading says what it shows.
    #[test]
    fn a_signed_change_is_answered_then_shown() {
        let b = SimBulb::start(Behaviour {
            key: Some(key()),
            ..Behaviour::new("9877d5d422c8")
        })
        .unwrap();
        let red = Pilot::Colour {
            r: 255,
            g: 0,
            b: 0,
            dimming: 80,
        };
        let sent = Instant::now();
        let (answer, rtt) = ask(&b, &red.signed(&key(), unix_now()));
        assert!(took(&answer), "{}", String::from_utf8_lossy(&answer));
        assert!(
            rtt >= Duration::from_millis(20),
            "answered after its delay: {rtt:?}"
        );
        wait_shown(&b, 1);
        let shown = b.shown();
        assert_eq!(shown.len(), 1);
        assert!(shown[0].at.duration_since(sent) >= Duration::from_millis(30));
        assert_eq!(
            shown[0].light,
            Light {
                on: true,
                rgb: Some((255, 0, 0)),
                kelvin: None,
                scene: None,
                dimming: 80
            }
        );
        let (reading, _) = ask(&b, GET_PILOT);
        let r = read(&reading).unwrap();
        assert_eq!(
            (r.on, r.colour, r.dimming),
            (true, Some((255, 0, 0)), Some(80))
        );
        assert_eq!(r.mac, "9877d5d422c8");
    }

    /// **Unsigned is refused as firmware 1.38 refuses it, and so is a wrong
    /// or a stale signature**; a reading needs no signature.
    #[test]
    fn unsigned_wrong_and_stale_are_refused() {
        let b = SimBulb::start(Behaviour {
            key: Some(key()),
            ..Behaviour::new("9877d5d422c8")
        })
        .unwrap();
        let off = Pilot::Off;
        let (unsigned, _) = ask(&b, &off.message());
        assert!(!took(&unsigned));
        let other = SigningKey::parse("ffeeddccbbaa99887766554433221100").unwrap();
        ask(&b, &off.signed(&other, unix_now()));
        ask(&b, &off.signed(&key(), unix_now() - 120));
        assert_eq!(b.refused(), [-32602, -32605, -32605]);
        assert!(b.shown().is_empty(), "nothing refused is shown");
        assert!(read(&ask(&b, GET_PILOT).0).is_ok());
    }

    /// **A lossy bulb loses its share, the same share every run**; a silent
    /// one loses everything.
    #[test]
    fn losses_are_drawn_from_the_seed_and_silence_is_total() {
        let b = SimBulb::start(Behaviour {
            loss: 0.5,
            seed: 42,
            ..Behaviour::new("9877d5d422c8")
        })
        .unwrap();
        let s = UdpSocket::bind("127.0.0.1:0").unwrap();
        for _ in 0..200 {
            s.send_to(Pilot::Off.message().as_bytes(), b.addr())
                .unwrap();
        }
        let until = Instant::now() + Duration::from_secs(1);
        while b.counts().0 + b.counts().1 < 200 && Instant::now() < until {
            thread::sleep(Duration::from_millis(2));
        }
        let (got, lost) = b.counts();
        assert_eq!(got + lost, 200);
        assert!((70..=130).contains(&lost), "about half lost: {lost}");
        b.set_silent(true);
        let quiet = UdpSocket::bind("127.0.0.1:0").unwrap();
        quiet
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        quiet.send_to(GET_PILOT.as_bytes(), b.addr()).unwrap();
        let mut buf = [0u8; 64];
        assert!(
            quiet.recv(&mut buf).is_err(),
            "a silent bulb answers nothing"
        );
    }

    #[test]
    fn the_params_are_read_exactly_as_sent() {
        let m = r#"{"method":"setPilot","env":"pro","params":{"r":1,"g":2,"b":3,"sigTs":9},"hmac":"x"}"#;
        assert_eq!(raw_params(m), Some(r#"{"r":1,"g":2,"b":3,"sigTs":9}"#));
        assert_eq!(raw_params(r#"{"method":"getPilot"}"#), None);
    }
}
