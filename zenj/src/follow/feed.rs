//! What followers are served, on a listener of its own that answers the
//! house's machines and nobody else: the frames, a line of JSON each on one
//! answer that does not end, and what they are drawn with.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use axum::body::Body;
use axum::extract::{ConnectInfo, Request, State};
use axum::http::header::{CONTENT_TYPE, ETAG, IF_NONE_MATCH};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{from_fn, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use chrono::NaiveDateTime;
use effector_bridge::show::stage::now_ms;
use futures_util::stream::unfold;
use tokio::net::{TcpListener, UdpSocket};
use tokio::sync::OnceCell;
use tokio::task::spawn_blocking;
use tokio::time::{interval, MissedTickBehavior};

use super::frame::{told, Frame, Said};
use super::kit::{pack, Packed, KIT_PATH};
use super::pulse::{of_the_house, send, Followers};
use super::seek::answer;
use super::{FOLLOW_PATH, PULSES_TO};
use crate::clock;
use crate::config::ScreensCfg;
use crate::deck::Snapshot;
use crate::lights::house::House;
use crate::live::Live;
use crate::mixer::Mixer;
use crate::party::shown::Shown;
use crate::rgb::glow::Glow;
use crate::visual::playing::Playing;

/// How often a frame is sent: what must be fresher goes by pulse.
const EVERY: Duration = Duration::from_millis(33);

/// What followers draw with, packed when the first of them asks.
pub struct Kits {
    pub screens: ScreensCfg,
    pub midnight: NaiveDateTime,
    pub packed: OnceCell<Packed>,
}

impl Kits {
    async fn packed(&self) -> Result<&Packed, String> {
        let pack = || async {
            let (screens, midnight) = (self.screens.clone(), self.midnight);
            spawn_blocking(move || pack(&screens, midnight))
                .await
                .map_err(|e| e.to_string())?
        };
        self.packed.get_or_try_init(pack).await
    }
}

/// What frames are made of.
pub struct Feed {
    pub live: Arc<ArcSwap<Live>>,
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    pub mixer: Arc<ArcSwap<Mixer>>,
    pub playing: Arc<ArcSwap<Vec<Arc<Playing>>>>,
    pub house: Arc<House>,
    /// Whether the followers' screens are to be up.
    pub screens: Arc<AtomicBool>,
    /// What the television shows.
    pub shown: Arc<Shown>,
    pub kits: Kits,
    /// Since when frames and pulses are counted.
    pub began: Instant,
    pub followers: Followers,
}

/// One follower's connection.
struct Told {
    feed: Arc<Feed>,
    run: u64,
    pulses: Option<SocketAddr>,
    /// Let go of with the connection, which ends its pulses.
    _held: Arc<()>,
}

impl Feed {
    /// The place of what is read now among all that is sent, in microseconds.
    pub fn n(&self) -> u64 {
        self.began.elapsed().as_micros() as u64
    }

    /// What the house's lights show now.
    pub fn glow(&self) -> Glow {
        self.house.glow(now_ms())
    }

    /// The frame now, for one told of the tracks `had`, and the tracks it is
    /// then told of.
    fn frame(&self, told_as: &Told, had: &[Arc<Playing>]) -> (Frame, Arc<Vec<Arc<Playing>>>) {
        let now = self.playing.load_full();
        let (playing, new) = told(had, &now);
        let now_is = clock::now();
        let frame = Frame {
            run: told_as.run,
            n: self.n(),
            pulses: told_as.pulses,
            at: now_is,
            screens: self.screens.load(Ordering::SeqCst),
            tv: self.shown.scenes(now_is),
            snapshot: Snapshot::clone(&self.snapshot.load()),
            mixer: Mixer::clone(&self.mixer.load()),
            glow: self.glow(),
            said: Said::of(&self.live.load()),
            playing,
            new,
        };
        (frame, now)
    }
}

async fn follow(State(feed): State<Arc<Feed>>, headers: HeaderMap) -> Response {
    let to = headers.get(PULSES_TO).and_then(|v| v.to_str().ok());
    let to = to.and_then(|t| t.parse().ok()).filter(|t| of_the_house(*t));
    let (run, held) = (rand::random(), Arc::new(()));
    let pulses = match to {
        Some(to) => send(feed.clone(), to, run, Arc::downgrade(&held))
            .map_err(|e| tracing::warn!("follow: no pulses to {to}: {e}"))
            .ok(),
        None => None,
    };
    tracing::info!(?to, ?pulses, "follow: a follower's screens are fed");
    let told_as = Told {
        feed,
        run,
        pulses,
        _held: held,
    };
    let mut tick = interval(EVERY);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let lines = unfold(
        (told_as, tick, Arc::default()),
        |(told_as, mut tick, had): (Told, _, Arc<Vec<_>>)| async move {
            tick.tick().await;
            let (f, had) = told_as.feed.frame(&told_as, &had);
            let mut line = serde_json::to_string(&f).unwrap_or_default();
            line.push('\n');
            Some((Ok::<_, Infallible>(line), (told_as, tick, had)))
        },
    );
    (
        [(CONTENT_TYPE, "application/x-ndjson")],
        Body::from_stream(lines),
    )
        .into_response()
}

async fn kit(State(feed): State<Arc<Feed>>, headers: HeaderMap) -> Response {
    let packed = match feed.kits.packed().await {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!("follow: the scenes cannot be sent: {e}");
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        }
    };
    let held = headers.get(IF_NONE_MATCH).and_then(|v| v.to_str().ok());
    if held == Some(packed.mark.as_str()) {
        return StatusCode::NOT_MODIFIED.into_response();
    }
    let head = [
        (CONTENT_TYPE, "application/zip".to_string()),
        (ETAG, packed.mark.clone()),
    ];
    (head, packed.bytes.clone()).into_response()
}

/// One of the house's machines let in, and anyone else refused.
async fn of_house(
    ConnectInfo(from): ConnectInfo<SocketAddr>,
    req: Request,
    next: Next,
) -> Response {
    match of_the_house(from) {
        true => next.run(req).await,
        false => StatusCode::FORBIDDEN.into_response(),
    }
}

pub fn router(feed: Feed) -> Router {
    Router::new()
        .route(FOLLOW_PATH, get(follow))
        .route(KIT_PATH, get(kit))
        .layer(from_fn(of_house))
        .with_state(Arc::new(feed))
}

/// Serve `feed` on `port`, to whoever in the house asks for the decks.
pub async fn serve(feed: Feed, port: u16) -> std::io::Result<()> {
    let asked = UdpSocket::bind(("0.0.0.0", port)).await?;
    let listener = TcpListener::bind(("0.0.0.0", port)).await?;
    tokio::spawn(answer(asked));
    let app = router(feed).into_make_service_with_connect_info::<SocketAddr>();
    axum::serve(listener, app).await
}

#[cfg(test)]
pub mod fixture {
    use std::path::Path;

    use super::*;
    use crate::follow::frame::fixture;
    use crate::follow::kit::fixture::{midnight, screens};

    /// A feed with one track on air, its scenes in `dir`.
    pub fn feed(dir: &Path) -> Feed {
        let f = fixture::frame();
        Feed {
            live: Arc::new(ArcSwap::from_pointee(f.said.live())),
            snapshot: Arc::new(ArcSwap::from_pointee(f.snapshot)),
            mixer: Arc::new(ArcSwap::from_pointee(f.mixer)),
            playing: Arc::new(ArcSwap::from_pointee(vec![fixture::track("a")])),
            house: Arc::default(),
            screens: Arc::new(AtomicBool::new(true)),
            shown: Arc::default(),
            kits: Kits {
                screens: screens(dir),
                midnight: midnight(),
                packed: OnceCell::new(),
            },
            began: Instant::now(),
            followers: Followers::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use axum::http::Request;
    use tower::ServiceExt;

    use super::*;

    /// **The house's machines are answered and nobody else's**, the scenes
    /// too, which are sent once to one that keeps them.
    #[tokio::test]
    async fn a_stranger_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let app = router(fixture::feed(dir.path()));
        let ask = |from: &str, path: &str, held: &str| {
            let from: SocketAddr = from.parse().unwrap();
            let req = Request::get(path)
                .header(IF_NONE_MATCH, held)
                .extension(ConnectInfo(from))
                .body(Body::empty());
            app.clone().oneshot(req.unwrap())
        };
        for path in [FOLLOW_PATH, KIT_PATH] {
            let got = ask("8.8.8.8:5000", path, "").await.unwrap();
            assert_eq!(got.status(), StatusCode::FORBIDDEN);
            let got = ask("192.168.1.3:5000", path, "").await.unwrap();
            assert_eq!(got.status(), StatusCode::OK);
        }
        let got = ask("192.168.1.3:5000", KIT_PATH, "").await.unwrap();
        let mark = got.headers()[ETAG].to_str().unwrap().to_string();
        let got = ask("192.168.1.3:5000", KIT_PATH, &mark).await.unwrap();
        assert_eq!(got.status(), StatusCode::NOT_MODIFIED);
    }
}
