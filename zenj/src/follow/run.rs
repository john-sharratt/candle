//! The follower's side: the frames read, and what the screens draw from kept
//! as the frames say. Between frames, and through a gap, the beat runs on by
//! itself, so a dropped connection or the master begun again is not seen; one
//! gone for [`GONE`] leaves the screens to themselves until it is back.

use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use chrono::{DateTime, Local};
use reqwest::header::{HeaderMap, HeaderValue};
use reqwest::Client;
use tokio::net::UdpSocket;
use tokio::task::JoinHandle;
use tokio::time::{interval, sleep, timeout};

use super::behind::Hours;
use super::frame::{run_on, taken, Frame};
use super::pulse::{Pulse, LONGEST};
use super::seek::seek;
use super::{FOLLOW_PATH, PULSES_TO};
use crate::clock;
use crate::deck::Snapshot;
use crate::live::Live;
use crate::mixer::Mixer;
use crate::rgb::glow::Glow;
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

/// What the screens and the lights read, as the master last said it.
#[derive(Clone)]
pub struct Heard {
    pub live: Arc<ArcSwap<Live>>,
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    pub mixer: Arc<ArcSwap<Mixer>>,
    pub playing: Arc<ArcSwap<Vec<Arc<Playing>>>>,
    pub glow: Arc<ArcSwap<Glow>>,
    /// Where the master is, once it has been found.
    pub master: Arc<ArcSwap<Option<SocketAddr>>>,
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
            glow: Arc::default(),
            master: Arc::default(),
            screens: Arc::default(),
            last: Arc::default(),
        }
    }
}

/// Where one that follows listens for its pulses.
struct Ear {
    ip: IpAddr,
    at: SocketAddr,
    hearing: JoinHandle<()>,
}

/// What a frame and a pulse both say.
struct Word {
    n: u64,
    at: DateTime<Local>,
    snap: Snapshot,
    mixer: Mixer,
    glow: Glow,
}

/// Why nothing is on the decks while the master is not heard.
const NOBODY: &str = "the ZenJ followed is not heard";

impl Heard {
    fn last(&self) -> MutexGuard<'_, Last> {
        self.last.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The decks, the mixer and the lights as `w` has them, unless something
    /// newer was heard: a frame held up on its way changes nothing.
    fn newer(&self, w: Word, now: Instant) {
        let mut last = self.last();
        if w.n <= last.n && last.decks.is_some() {
            return;
        }
        last.n = w.n;
        last.decks = Some((w.snap, now));
        clock::follow(w.at);
        self.mixer.store(Arc::new(w.mixer));
        self.glow.store(Arc::new(w.glow));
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
        let w = Word {
            n: p.n,
            at: p.at,
            snap: p.snapshot(),
            mixer: p.mixer,
            glow: p.glow,
        };
        self.newer(w, now);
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
        let w = Word {
            n: f.n,
            at: f.at,
            snap: f.snapshot,
            mixer: f.mixer,
            glow: f.glow,
        };
        self.newer(w, now);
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

    /// Wait until the screens are to be up, or down again, as `up` says: up
    /// while the master has them up and it is one of their `hours`, by the
    /// night's clock, where they have any.
    pub fn wait(&self, up: bool, hours: Option<Hours>) {
        while self.are_up(hours, clock::now()) != up {
            thread::sleep(LOOK);
        }
    }

    fn are_up(&self, hours: Option<Hours>, now: DateTime<Local>) -> bool {
        self.screens.load(Ordering::SeqCst) && hours.is_none_or(|h| h.hold(now.time()))
    }

    /// Read frames from `url` until the connection ends, and why it did;
    /// its pulses are to come to `ear`.
    async fn once(&self, http: &Client, url: &str, ear: Option<SocketAddr>) -> String {
        let mut told = HeaderMap::new();
        if let Some(v) = ear.and_then(|at| HeaderValue::from_str(&at.to_string()).ok()) {
            told.insert(PULSES_TO, v);
        }
        let asked = http.get(url).headers(told);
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

    /// Follow the master that answers on `port`, for ever: looked for again
    /// whenever it is no longer heard, so one begun on another machine, or
    /// given another address, is found.
    pub async fn follow(self, port: u16) {
        let ticking = self.clone();
        // A thread's sleep is to the millisecond; the runtime's is to Windows'
        // tick of sixteen.
        thread::spawn(move || loop {
            thread::sleep(PERIOD);
            ticking.tick(Instant::now());
        });
        let http = Client::new();
        let mut ear: Option<Ear> = None;
        let mut said = String::new();
        loop {
            let began = Instant::now();
            let why = match seek(port).await {
                Some(at) => {
                    self.master.store(Arc::new(Some(at)));
                    if let Err(e) = self.hear_at(&mut ear, at).await {
                        tracing::warn!("follow: no pulses, the frames alone: {e}");
                    }
                    let url = format!("http://{at}{FOLLOW_PATH}");
                    self.once(&http, &url, ear.as_ref().map(|e| e.at)).await
                }
                None => "no ZenJ with the decks is found".into(),
            };
            if why != said || began.elapsed() > GONE {
                tracing::warn!("follow: {why}; trying again");
                said = why;
            }
            sleep(AGAIN).await;
        }
    }

    /// Have `ear` hear the pulses of the master at `at`, on the address this
    /// machine reaches it from: the one it has, when that is still so.
    async fn hear_at(&self, ear: &mut Option<Ear>, at: SocketAddr) -> std::io::Result<()> {
        let probe = UdpSocket::bind("0.0.0.0:0").await?;
        probe.connect(at).await?;
        let ip = probe.local_addr()?.ip();
        if ear.as_ref().is_some_and(|e| e.ip == ip) {
            return Ok(());
        }
        if let Some(e) = ear.take() {
            e.hearing.abort();
        }
        let socket = UdpSocket::bind((ip, 0)).await?;
        *ear = Some(Ear {
            ip,
            at: socket.local_addr()?,
            hearing: tokio::spawn(self.clone().pulses(socket)),
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use chrono::{NaiveTime, TimeZone};
    use tokio::net::TcpListener;

    use super::*;
    use crate::follow::feed::{fixture::feed, router};
    use crate::follow::frame::fixture::{frame, snapshot};
    use crate::follow::seek::answer;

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

    /// **The screens are up in their hours while the master has them up**, and
    /// at any hour where they have none.
    #[test]
    fn the_screens_keep_their_hours() {
        let t = |h, m, s| NaiveTime::from_hms_opt(h, m, s).unwrap();
        let hours = Some(Hours {
            from: t(20, 0, 0),
            until: t(0, 2, 40),
        });
        let at = |d, h, m, s| Local.with_ymd_and_hms(2026, 12, d, h, m, s).unwrap();
        let heard = Heard::default();
        assert!(!heard.are_up(None, at(31, 21, 0, 0)));
        heard.screens.store(true, Ordering::SeqCst);
        assert!(heard.are_up(None, at(31, 14, 0, 0)));
        assert!(!heard.are_up(hours, at(31, 19, 59, 59)));
        assert!(heard.are_up(hours, at(31, 20, 0, 0)));
        assert!(heard.are_up(hours, at(31, 23, 59, 59)));
        let after = at(31, 23, 59, 59) + chrono::TimeDelta::seconds(161);
        assert!(!heard.are_up(hours, after));
        heard.screens.store(false, Ordering::SeqCst);
        assert!(!heard.are_up(hours, at(31, 21, 0, 0)));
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
            let red = Glow {
                calm: false,
                lights: vec![[n as u8, 0, 0]],
                header: None,
            };
            Pulse::of(run, n, &snapshot("a", beat, true), &Mixer::default(), red)
        };
        assert_eq!(**h.glow.load(), frame().glow);
        h.pulse(pulse(8_000, 7, 65.0), t + ms(500));
        assert_eq!(h.glow.load().lights, [[64, 0, 0]]);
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
        let dir = tempfile::tempdir().unwrap();
        let serving = |listener: TcpListener| {
            let app = router(feed(dir.path()));
            let app = app.into_make_service_with_connect_info::<SocketAddr>();
            tokio::spawn(async move { axum::serve(listener, app).await })
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = listener.local_addr().unwrap();
        tokio::spawn(answer(UdpSocket::bind(at).await.unwrap()));
        let first = serving(listener);
        let h = Heard::default();
        tokio::spawn(h.clone().follow(at.port()));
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
        serving(listener);
        timeout(Duration::from_secs(10), heard(h.clone()))
            .await
            .unwrap();
    }
}
