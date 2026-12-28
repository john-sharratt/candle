//! The follower's side: the frames read, and what the screens draw from kept
//! as the frames say. Between frames, and through a gap, the beat runs on by
//! itself, so a dropped connection or the master begun again is not seen; one
//! gone for [`GONE`] leaves the screens to themselves until it is back.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use chrono::{DateTime, Local};
use reqwest::header::{HeaderMap, HeaderValue};
use reqwest::Client;
use tokio::net::UdpSocket;
use tokio::time::{interval, sleep, timeout};
use url::Url;

use super::cfg::Master;
use super::frame::{run_on, taken, Frame};
use super::pulse::{Pulse, LONGEST};
use super::{pass, FOLLOW_PATH, PASS, PULSES_TO};
use crate::clock;
use crate::deck::Snapshot;
use crate::live::Live;
use crate::mixer::Mixer;
use crate::visual::playing::Playing;

/// How often the beat is run on, as often as the deck reader reads it.
const PERIOD: Duration = Duration::from_millis(5);
/// How long a connection may say nothing before it is made again.
const SILENT: Duration = Duration::from_secs(3);
/// How long between tries at the master.
const AGAIN: Duration = Duration::from_secs(2);
/// How long the music is believed to go on with no word from the master.
const GONE: Duration = Duration::from_secs(90);
/// How often it is looked whether the screens are to be up.
const LOOK: Duration = Duration::from_millis(500);
/// How often the master is told its pulses are welcome.
const HELLO: Duration = Duration::from_secs(1);
/// The longest line a master sends: two tracks' sounds are a tenth of it.
const LONGEST_LINE: usize = 8 << 20;

/// What the screens read, as the master last said it.
#[derive(Clone)]
pub struct Heard {
    pub live: Arc<ArcSwap<Live>>,
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    pub mixer: Arc<ArcSwap<Mixer>>,
    pub playing: Arc<ArcSwap<Vec<Arc<Playing>>>>,
    /// Whether the screens are to be up, as the master last said: while it is
    /// not heard they stay as they are.
    pub screens: Arc<AtomicBool>,
    last: Arc<Mutex<Last>>,
}

/// The newest word of the decks.
#[derive(Default)]
struct Last {
    /// The connection it is of and its place there.
    run: u64,
    n: u64,
    /// The decks and when they were heard of; none while nobody is.
    decks: Option<(Snapshot, Instant)>,
    /// Where this connection's pulses come from.
    pulses: Option<SocketAddr>,
    /// How many of its pulses came.
    came: u64,
}

impl Default for Heard {
    fn default() -> Heard {
        Heard {
            live: Arc::default(),
            snapshot: Arc::new(ArcSwap::from_pointee(Snapshot::blind(NOBODY))),
            mixer: Arc::default(),
            playing: Arc::default(),
            screens: Arc::default(),
            last: Arc::default(),
        }
    }
}

/// Why nothing is on the decks while the master is not heard.
const NOBODY: &str = "the ZenJ followed is not heard";

impl Heard {
    fn last(&self) -> MutexGuard<'_, Last> {
        self.last.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The decks and the mixer at `n` of the connection, unless something
    /// newer was heard: a frame held up on its way changes nothing.
    fn newer(&self, n: u64, at: DateTime<Local>, snap: Snapshot, mixer: Mixer, now: Instant) {
        let mut last = self.last();
        if n <= last.n && last.decks.is_some() {
            return;
        }
        last.n = n;
        last.decks = Some((snap, now));
        clock::follow(at);
        self.mixer.store(Arc::new(mixer));
    }

    fn pulse(&self, p: Pulse, now: Instant) {
        {
            let mut last = self.last();
            if p.run != last.run {
                return;
            }
            last.came += 1;
            if last.came == 1 {
                tracing::info!("follow: the master's pulses come");
            }
        }
        self.newer(p.n, p.at, p.snapshot(), p.mixer, now);
    }

    fn take(&self, f: Frame, now: Instant) {
        {
            let mut last = self.last();
            if last.run != f.run {
                (last.run, last.n, last.came) = (f.run, 0, 0);
            }
            last.pulses = f.pulses;
        }
        self.screens.store(f.screens, Ordering::SeqCst);
        let held = self.playing.load_full();
        if held.iter().map(|p| &p.track).ne(&f.playing) || !f.new.is_empty() {
            let now = taken(&held, &f.playing, f.new);
            self.playing.store(Arc::new(now));
        }
        self.live.store(Arc::new(f.said.live()));
        self.newer(f.n, f.at, f.snapshot, f.mixer, now);
    }

    /// The decks as they are at `now`, by the last frame.
    fn tick(&self, now: Instant) {
        let mut last = self.last();
        let Some((snap, at)) = last.decks.as_ref() else {
            return;
        };
        let since = now.saturating_duration_since(*at);
        if since < GONE {
            self.snapshot
                .store(Arc::new(run_on(snap, since.as_secs_f64())));
            return;
        }
        self.snapshot.store(Arc::new(Snapshot::blind(NOBODY)));
        self.live.store(Arc::default());
        last.decks = None;
    }

    /// Take the pulses that come to `socket`, saying to where they come from
    /// that they may: this machine's firewall lets in what answers it.
    async fn pulses(self, socket: UdpSocket) {
        let mut buf = [0u8; LONGEST];
        let mut hello = interval(HELLO);
        loop {
            tokio::select! {
                _ = hello.tick() => {
                    let to = self.last().pulses;
                    if let Some(to) = to {
                        let _ = socket.send_to(b"zenj", to).await;
                    }
                }
                got = socket.recv_from(&mut buf) => {
                    let Ok((len, from)) = got else { continue };
                    if self.last().pulses != Some(from) {
                        continue;
                    }
                    if let Ok(p) = serde_json::from_slice(&buf[..len]) {
                        self.pulse(p, Instant::now());
                    }
                }
            }
        }
    }

    /// Wait until the screens are to be up, or down again, as `up` says.
    pub fn wait(&self, up: bool) {
        while self.screens.load(Ordering::SeqCst) != up {
            thread::sleep(LOOK);
        }
    }

    /// Read frames from `url` until the connection ends, and why it did.
    async fn once(&self, http: &Client, url: &str, shown: &HeaderMap) -> String {
        let asked = http.get(url).headers(shown.clone());
        let mut res = match timeout(SILENT, asked.send()).await {
            Ok(Ok(r)) if r.status().is_success() => r,
            Ok(Ok(r)) => return format!("answered {}", r.status()),
            Ok(Err(e)) => return e.to_string(),
            Err(_) => return "no answer".into(),
        };
        tracing::info!("follow: the master is heard");
        let mut held: Vec<u8> = Vec::new();
        loop {
            match timeout(SILENT, res.chunk()).await {
                Ok(Ok(Some(bytes))) => held.extend_from_slice(&bytes),
                Ok(Ok(None)) => return "the answer ended".into(),
                Ok(Err(e)) => return e.to_string(),
                Err(_) => return "silent".into(),
            }
            while let Some(end) = held.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = held.drain(..=end).collect();
                match serde_json::from_slice::<Frame>(&line) {
                    Ok(f) => self.take(f, Instant::now()),
                    Err(e) => return format!("a frame does not read: {e}"),
                }
            }
            if held.len() > LONGEST_LINE {
                return "a frame without end".into();
            }
        }
    }

    /// Follow `master`, whose cluster's key is `key`, for ever.
    pub async fn follow(self, master: Master, key: String) {
        let ticking = self.clone();
        // A thread's sleep is to the millisecond; the runtime's is to Windows'
        // tick of sixteen.
        thread::spawn(move || loop {
            thread::sleep(PERIOD);
            ticking.tick(Instant::now());
        });
        let mut shown = HeaderMap::new();
        for (name, value) in [("host", master.host.clone()), (PASS, pass(&key))] {
            if let Ok(v) = HeaderValue::from_str(&value) {
                shown.insert(name, v);
            }
        }
        match listen(&master.gateway).await {
            Ok((socket, at)) => {
                if let Ok(v) = HeaderValue::from_str(&at.to_string()) {
                    shown.insert(PULSES_TO, v);
                }
                tokio::spawn(self.clone().pulses(socket));
            }
            Err(e) => tracing::warn!("follow: no pulses, the frames alone: {e}"),
        }
        let http = Client::new();
        let url = format!("{}{FOLLOW_PATH}", master.gateway.trim_end_matches('/'));
        let mut said = String::new();
        loop {
            let began = Instant::now();
            let why = self.once(&http, &url, &shown).await;
            if why != said || began.elapsed() > GONE {
                tracing::warn!("follow: {why}; trying again");
                said = why;
            }
            sleep(AGAIN).await;
        }
    }
}

/// A socket for the pulses, and its address as the house sees it: the one this
/// machine reaches `gateway` from.
async fn listen(gateway: &str) -> Result<(UdpSocket, SocketAddr), String> {
    let url = Url::parse(gateway).map_err(|e| e.to_string())?;
    let host = url.host_str().ok_or("no host")?.to_string();
    let port = url.port_or_known_default().unwrap_or(80);
    let probe = UdpSocket::bind("0.0.0.0:0")
        .await
        .map_err(|e| e.to_string())?;
    probe
        .connect((host, port))
        .await
        .map_err(|e| e.to_string())?;
    let ip = probe.local_addr().map_err(|e| e.to_string())?.ip();
    let socket = UdpSocket::bind((ip, 0)).await.map_err(|e| e.to_string())?;
    let at = socket.local_addr().map_err(|e| e.to_string())?;
    Ok((socket, at))
}

#[cfg(test)]
mod tests {
    use tokio::net::TcpListener;

    use super::*;
    use crate::follow::feed::{fixture::feed, router};
    use crate::follow::frame::fixture::{frame, snapshot};

    /// **The beat runs on through a gap, and the decks are nobody's once the
    /// master is gone.**
    #[test]
    fn the_beat_runs_through_a_gap() {
        let (h, t) = (Heard::default(), Instant::now());
        h.tick(t);
        assert!(h.snapshot.load().blind.is_some());
        h.take(frame(), t);
        h.tick(t + Duration::from_secs(30));
        assert_eq!(h.snapshot.load().decks[0].beat, Some(124.0));
        h.tick(t + GONE);
        assert!(h.snapshot.load().blind.is_some());
        assert_eq!(h.live.load().banner, None);
    }

    /// **Pulses lost are not missed and one overtaken is dropped**: the beat
    /// runs on from the newest, whatever a frame held up behind it says, and
    /// another connection's are not heard.
    #[test]
    fn a_pulse_lost_is_not_missed() {
        let (h, t) = (Heard::default(), Instant::now());
        let ms = Duration::from_millis;
        h.take(frame(), t);
        let pulse = |n: u64, run: u64, beat: f64| {
            Pulse::of(run, n, &snapshot("a", beat, true), &Mixer::default())
        };
        h.pulse(pulse(8_000, 7, 65.0), t + ms(500));
        // Those of the next half a second lost, the beat is where it would be.
        h.tick(t + ms(1000));
        assert_eq!(h.snapshot.load().decks[0].beat, Some(66.0));
        h.pulse(pulse(4_000, 7, 1.0), t + ms(1000));
        h.pulse(pulse(9_000, 8, 1.0), t + ms(1000));
        let mut late = frame();
        late.n = 7_000;
        h.take(late, t + ms(1000));
        h.tick(t + ms(1000));
        assert_eq!(h.snapshot.load().decks[0].beat, Some(66.0));
    }

    /// **A follower has what the master has**, over a connection of theirs, and
    /// has it again when the master is begun again.
    #[tokio::test]
    async fn a_follower_has_what_the_master_has() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = listener.local_addr().unwrap();
        let first = tokio::spawn(async move { axum::serve(listener, router(feed("k"))).await });
        let h = Heard::default();
        let master = Master {
            gateway: format!("http://{at}"),
            host: "localhost".into(),
            group_key: "".into(),
        };
        tokio::spawn(h.clone().follow(master, "k\n".into()));
        let on_air = |h: &Heard| h.snapshot.load().on_air().is_some();
        let heard = |h: Heard| async move {
            while !on_air(&h) || h.playing.load().is_empty() {
                sleep(Duration::from_millis(10)).await;
            }
        };
        timeout(Duration::from_secs(5), heard(h.clone()))
            .await
            .unwrap();
        assert_eq!(h.live.load().banner.as_deref(), Some("one for Yen's mum"));
        assert_eq!(h.playing.load()[0].track.as_str(), "a");
        let pulsed = async {
            while h.last().came < 10 {
                sleep(Duration::from_millis(10)).await;
            }
        };
        timeout(Duration::from_secs(5), pulsed).await.unwrap();
        first.abort();
        h.last().decks = None;
        h.snapshot.store(Arc::new(Snapshot::blind("")));
        let listener = loop {
            match TcpListener::bind(at).await {
                Ok(l) => break l,
                Err(_) => sleep(Duration::from_millis(20)).await,
            }
        };
        tokio::spawn(async move { axum::serve(listener, router(feed("k"))).await });
        timeout(Duration::from_secs(10), heard(h.clone()))
            .await
            .unwrap();
    }
}
