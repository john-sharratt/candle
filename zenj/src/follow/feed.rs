//! The frames served to followers: a line of JSON each, on one answer that
//! does not end, to whoever shows the cluster's pass.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use axum::body::Body;
use axum::extract::State;
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use futures_util::stream::unfold;
use tokio::time::{interval, MissedTickBehavior};

use super::frame::{told, Frame, Said};
use super::pulse::{of_the_house, send, Followers};
use super::{FOLLOW_PATH, PASS, PULSES_TO};
use crate::clock;
use crate::deck::Snapshot;
use crate::live::Live;
use crate::mixer::Mixer;
use crate::music::TrackId;
use crate::visual::playing::Playing;

/// How often a frame is sent: what must be fresher goes by pulse.
const EVERY: Duration = Duration::from_millis(33);

/// What frames are made of.
#[derive(Clone)]
pub struct Feed {
    pub live: Arc<ArcSwap<Live>>,
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    pub mixer: Arc<ArcSwap<Mixer>>,
    pub playing: Arc<ArcSwap<Vec<Arc<Playing>>>>,
    /// Whether the followers' screens are to be up.
    pub screens: Arc<AtomicBool>,
    /// What a follower must show ([`super::pass`]).
    pub pass: String,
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

    /// The frame now, for one told of the tracks `had`.
    fn frame(&self, told_as: &Told, had: &[TrackId]) -> Frame {
        let (playing, new) = told(had, &self.playing.load());
        Frame {
            run: told_as.run,
            n: self.n(),
            pulses: told_as.pulses,
            at: clock::now(),
            screens: self.screens.load(Ordering::SeqCst),
            snapshot: Snapshot::clone(&self.snapshot.load()),
            mixer: Mixer::clone(&self.mixer.load()),
            said: Said::of(&self.live.load()),
            playing,
            new,
        }
    }
}

async fn follow(State(feed): State<Arc<Feed>>, headers: HeaderMap) -> Response {
    let shown = headers.get(PASS).and_then(|v| v.to_str().ok());
    if shown != Some(feed.pass.as_str()) {
        return StatusCode::FORBIDDEN.into_response();
    }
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
        (told_as, tick, Vec::new()),
        |(told_as, mut tick, had)| async move {
            tick.tick().await;
            let f = told_as.feed.frame(&told_as, &had);
            let mut line = serde_json::to_string(&f).unwrap_or_default();
            line.push('\n');
            Some((Ok::<_, Infallible>(line), (told_as, tick, f.playing)))
        },
    );
    (
        [(CONTENT_TYPE, "application/x-ndjson")],
        Body::from_stream(lines),
    )
        .into_response()
}

pub fn router(feed: Feed) -> Router {
    Router::new()
        .route(FOLLOW_PATH, get(follow))
        .with_state(Arc::new(feed))
}

#[cfg(test)]
pub mod fixture {
    use super::*;
    use crate::follow::frame::fixture;

    /// A feed with one track on air, for those who hold `key`.
    pub fn feed(key: &str) -> Feed {
        let f = fixture::frame();
        Feed {
            live: Arc::new(ArcSwap::from_pointee(f.said.live())),
            snapshot: Arc::new(ArcSwap::from_pointee(f.snapshot)),
            mixer: Arc::new(ArcSwap::from_pointee(f.mixer)),
            playing: Arc::new(ArcSwap::from_pointee(vec![fixture::track("a")])),
            screens: Arc::new(AtomicBool::new(true)),
            pass: crate::follow::pass(key),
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

    /// **One without the cluster's pass is told nothing.**
    #[tokio::test]
    async fn a_stranger_is_refused() {
        for shown in [None, Some("abc")] {
            let mut req = Request::get(FOLLOW_PATH);
            if let Some(s) = shown {
                req = req.header(PASS, s);
            }
            let got = router(fixture::feed("abc"))
                .oneshot(req.body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(got.status(), StatusCode::FORBIDDEN);
        }
    }
}
