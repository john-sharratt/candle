//! The follower's side: the frames read, and what the screens draw from kept
//! as the frames say. Between frames, and through a gap, the beat runs on by
//! itself, so a dropped connection or the master begun again is not seen; one
//! gone for [`GONE`] leaves the screens to themselves until it is back.

use std::sync::Arc;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use reqwest::Client;
use tokio::time::{interval, sleep, timeout, MissedTickBehavior};

use super::cfg::Master;
use super::frame::{run_on, taken, Frame};
use super::{pass, FOLLOW_PATH, PASS};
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
/// The longest line a master sends: two tracks' sounds are a tenth of it.
const LONGEST: usize = 8 << 20;

/// What the screens read, as the master last said it.
#[derive(Clone)]
pub struct Heard {
    pub live: Arc<ArcSwap<Live>>,
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    pub mixer: Arc<ArcSwap<Mixer>>,
    pub playing: Arc<ArcSwap<Vec<Arc<Playing>>>>,
    /// The last frame's decks and when it came.
    last: Arc<ArcSwap<Option<(Snapshot, Instant)>>>,
}

impl Default for Heard {
    fn default() -> Heard {
        Heard {
            live: Arc::default(),
            snapshot: Arc::new(ArcSwap::from_pointee(Snapshot::blind(NOBODY))),
            mixer: Arc::default(),
            playing: Arc::default(),
            last: Arc::default(),
        }
    }
}

/// Why nothing is on the decks while the master is not heard.
const NOBODY: &str = "the ZenJ followed is not heard";

impl Heard {
    fn take(&self, f: Frame, now: Instant) {
        clock::follow(f.at);
        let held = self.playing.load_full();
        if held.iter().map(|p| &p.track).ne(&f.playing) || !f.new.is_empty() {
            let now = taken(&held, &f.playing, f.new);
            self.playing.store(Arc::new(now));
        }
        self.mixer.store(Arc::new(f.mixer));
        self.live.store(Arc::new(f.said.live()));
        self.last.store(Arc::new(Some((f.snapshot, now))));
    }

    /// The decks as they are at `now`, by the last frame.
    fn tick(&self, now: Instant) {
        let last = self.last.load();
        let Some((snap, at)) = last.as_ref() else {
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
        self.last.store(Arc::new(None));
    }

    /// Read frames from `url` until the connection ends, and why it did.
    async fn once(&self, http: &Client, url: &str, host: &str, pass: &str) -> String {
        let asked = http.get(url).header("host", host).header(PASS, pass);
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
            if held.len() > LONGEST {
                return "a frame without end".into();
            }
        }
    }

    /// Follow `master`, whose cluster's key is `key`, for ever.
    pub async fn follow(self, master: Master, key: String) {
        let ticking = self.clone();
        tokio::spawn(async move {
            let mut tick = interval(PERIOD);
            tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
            loop {
                tick.tick().await;
                ticking.tick(Instant::now());
            }
        });
        let (http, pass) = (Client::new(), pass(&key));
        let url = format!("{}{FOLLOW_PATH}", master.gateway.trim_end_matches('/'));
        let mut said = String::new();
        loop {
            let began = Instant::now();
            let why = self.once(&http, &url, &master.host, &pass).await;
            if why != said || began.elapsed() > GONE {
                tracing::warn!("follow: {why}; trying again");
                said = why;
            }
            sleep(AGAIN).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use tokio::net::TcpListener;

    use super::*;
    use crate::follow::feed::{fixture::feed, router};
    use crate::follow::frame::fixture::frame;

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
        first.abort();
        h.last.store(Arc::new(None));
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
