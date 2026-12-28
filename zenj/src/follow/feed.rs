//! The frames served to followers: a line of JSON each, on one answer that
//! does not end, to whoever shows the cluster's pass.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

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
use super::{FOLLOW_PATH, PASS};
use crate::clock;
use crate::deck::Snapshot;
use crate::live::Live;
use crate::mixer::Mixer;
use crate::music::TrackId;
use crate::visual::playing::Playing;

/// How often a frame is sent: twice for each a screen draws at 60 a second, so
/// a hand on the mixer is seen in the next one drawn.
const EVERY: Duration = Duration::from_millis(8);

/// What frames are made of.
#[derive(Clone)]
pub struct Feed {
    pub live: Arc<ArcSwap<Live>>,
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    pub mixer: Arc<ArcSwap<Mixer>>,
    pub playing: Arc<ArcSwap<Vec<Arc<Playing>>>>,
    /// What a follower must show ([`super::pass`]).
    pub pass: String,
}

impl Feed {
    /// The frame now, for one told of the tracks `had`.
    fn frame(&self, had: &[TrackId]) -> Frame {
        let (playing, new) = told(had, &self.playing.load());
        Frame {
            at: clock::now(),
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
    tracing::info!("follow: a follower's screens are fed");
    let mut tick = interval(EVERY);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let lines = unfold(
        (feed, tick, Vec::new()),
        |(feed, mut tick, had)| async move {
            tick.tick().await;
            let f = feed.frame(&had);
            let mut line = serde_json::to_string(&f).unwrap_or_default();
            line.push('\n');
            Some((Ok::<_, Infallible>(line), (feed, tick, f.playing)))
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
            pass: crate::follow::pass(key),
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
