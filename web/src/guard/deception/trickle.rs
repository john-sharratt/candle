//! A fake sent over its wait (`docs/gateway_deception.md` §3): its headers
//! within a minute — Cloudflare gives up on headers at 100 s — then its body cut
//! at random places into ragged pieces, sent at random gaps of at most 20 s
//! that add up to the wait. One long response in ten breaks off partway, as a
//! flaky server's would, inviting a retry.
//!
//! The place it holds in the caps is given back when its body ends, is cut, or
//! is dropped because the client gave up.

use std::io;
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use futures::stream;
use rand::Rng;

use super::caps::Held;
use super::fakes::Fake;

/// The longest before a fake's headers go out: well inside Cloudflare's 100 s.
pub const HEAD_WITHIN: Duration = Duration::from_secs(60);
/// The longest between two pieces of a body.
pub const PIECE_EVERY: Duration = Duration::from_secs(20);
/// A body is cut into a piece for each this long of its wait, give or take.
const PIECE_SPAN: Duration = Duration::from_secs(12);
/// The lightest a piece's share of the wait may be against the heaviest: with
/// [`PIECE_SPAN`], no gap passes [`PIECE_EVERY`] (12 s ÷ 0.6 = 20 s).
const LIGHTEST: f64 = 0.6;
/// A response at least this long may be cut off partway.
const CUTTABLE: Duration = Duration::from_secs(30);
/// One cuttable response in this many is cut off.
const CUT_ONE_IN: u32 = 10;
/// What every fake says served it: not the gateway.
pub const SERVER: &str = "Apache/2.4.58 (Ubuntu)";

/// How one fake is sent: its headers after `head`, then each piece after its
/// gap; `cut`, the connection is broken after the last piece sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub head: Duration,
    pub pieces: Vec<(Duration, Bytes)>,
    pub cut: bool,
}

/// The plan for sending `body` over `wait`.
pub fn plan(body: String, wait: Duration, rng: &mut impl Rng) -> Plan {
    let most = wait.min(HEAD_WITHIN);
    let head = most.mul_f64(rng.random_range(0.5..=1.0));
    let rest = wait - head;
    let n = if rest.is_zero() {
        1
    } else {
        rest.as_millis().div_ceil(PIECE_SPAN.as_millis()) as usize + rng.random_range(0..=2)
    };
    // Shares of the rest, none lighter than LIGHTEST of the heaviest.
    let weights: Vec<f64> = (0..n).map(|_| rng.random_range(LIGHTEST..=1.0)).collect();
    let sum: f64 = weights.iter().sum();
    let gaps: Vec<Duration> = weights.iter().map(|w| rest.mul_f64(w / sum)).collect();
    // Cut points: n − 1 distinct places inside the body, a short body padded
    // with newlines so every piece puts a byte on the wire.
    let mut bytes = body.into_bytes();
    if bytes.len() < n {
        bytes.resize(n, b'\n');
    }
    let len = bytes.len();
    let mut cuts: Vec<usize> = Vec::with_capacity(n + 1);
    cuts.push(0);
    while cuts.len() < n {
        let at = rng.random_range(1..len);
        if !cuts.contains(&at) {
            cuts.push(at);
        }
    }
    cuts.push(len);
    cuts.sort_unstable();
    let bytes = Bytes::from(bytes);
    let mut pieces: Vec<(Duration, Bytes)> = gaps
        .into_iter()
        .zip(cuts.windows(2))
        .map(|(gap, w)| (gap, bytes.slice(w[0]..w[1])))
        .collect();
    let cut = wait >= CUTTABLE && pieces.len() > 1 && rng.random_ratio(1, CUT_ONE_IN);
    if cut {
        let keep = rng.random_range(pieces.len() / 2..pieces.len());
        pieces.truncate(keep.max(1));
    }
    Plan { head, pieces, cut }
}

/// `fake`, sent by `plan`, holding `held` until its body ends.
pub async fn paced(status: u16, content_type: &'static str, plan: Plan, held: Held) -> Response {
    tokio::time::sleep(plan.head).await;
    let cut = plan.cut;
    let body = stream::unfold(
        (plan.pieces.into_iter(), held, cut),
        |(mut rest, held, cut)| async move {
            match rest.next() {
                Some((gap, piece)) => {
                    tokio::time::sleep(gap).await;
                    Some((Ok::<Bytes, io::Error>(piece), (rest, held, cut)))
                }
                // A cut body ends in an error: the connection is dropped
                // mid-body, as a flaky server's is.
                None if cut => Some((
                    Err(io::Error::new(io::ErrorKind::ConnectionReset, "cut")),
                    (rest, held, false),
                )),
                None => None,
            }
        },
    );
    let mut res = Response::new(Body::from_stream(body));
    *res.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::OK);
    let headers = res.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(header::SERVER, HeaderValue::from_static(SERVER));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    res
}

/// `fake` as [`paced`] sends it.
pub async fn send(fake: Fake, plan: Plan, held: Held) -> Response {
    paced(fake.status, fake.content_type, plan, held).await
}

/// `fake` at once and whole, holding nothing: the answer past the caps
/// (`burst`).
pub fn now(fake: Fake) -> Response {
    let mut res = Response::new(Body::from(fake.body));
    *res.status_mut() = StatusCode::from_u16(fake.status).unwrap_or(StatusCode::OK);
    let headers = res.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(fake.content_type),
    );
    headers.insert(header::SERVER, HeaderValue::from_static(SERVER));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    res
}

#[cfg(test)]
mod tests {
    use http_body_util::BodyExt;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    use super::*;
    use crate::guard::bans::Key;
    use crate::guard::deception::caps::Caps;

    const BODY: &str =
        "DB_HOST=10.20.0.14\nDB_PASSWORD=tkr_0123456789abcdef0123456789abcdef0123456789abcdef\n";

    /// **Over many plans, every one keeps Cloudflare waiting and the wait
    /// true**: headers within a minute, no gap past 20 s, no empty piece, the
    /// gaps adding up to the wait, and a whole body unless the plan is cut.
    #[test]
    fn every_plan_keeps_cloudflare_waiting_and_adds_up() {
        let mut rng = StdRng::seed_from_u64(11);
        let mut cuts = 0;
        for i in 0..2_000u64 {
            let wait = Duration::from_millis(200 + (i * 997) % 900_000);
            let p = plan(BODY.into(), wait, &mut rng);
            assert!(p.head <= HEAD_WITHIN && p.head <= wait);
            assert!(!p.pieces.is_empty());
            for (gap, piece) in &p.pieces {
                assert!(*gap <= PIECE_EVERY + Duration::from_millis(1), "{gap:?}");
                assert!(!piece.is_empty());
            }
            let sent: Vec<u8> = p.pieces.iter().flat_map(|(_, b)| b.to_vec()).collect();
            // The body, then the newlines a short body is padded with.
            let padded = BODY.bytes().chain(std::iter::repeat(b'\n'));
            assert!(sent.iter().zip(padded).all(|(a, b)| *a == b));
            if p.cut {
                cuts += 1;
                assert!(wait >= CUTTABLE);
            } else {
                let gaps: Duration = p.pieces.iter().map(|(g, _)| *g).sum();
                let total = p.head + gaps;
                assert!(
                    total.abs_diff(wait) < Duration::from_millis(5),
                    "{total:?} {wait:?}"
                );
                assert!(sent.len() >= BODY.len(), "a whole body");
            }
        }
        assert!((100..400).contains(&cuts), "{cuts} cut of 2000");
    }

    /// **Two plans of one wait differ**: the pieces are ragged, not a clock.
    #[test]
    fn plans_are_ragged() {
        let mut rng = StdRng::seed_from_u64(3);
        let a = plan(BODY.into(), Duration::from_secs(300), &mut rng);
        let b = plan(BODY.into(), Duration::from_secs(300), &mut rng);
        assert_ne!(a, b);
        let sizes: Vec<usize> = a.pieces.iter().map(|(_, p)| p.len()).collect();
        assert!(sizes.windows(2).any(|w| w[0] != w[1]), "{sizes:?}");
    }

    /// **Headers at the head, the body after its gaps, the place given back
    /// when it ends**, with the fake's status, type and server.
    #[tokio::test(start_paused = true)]
    async fn a_planned_answer_arrives_on_time_and_gives_its_place_back() {
        let caps = Caps::default();
        let held = caps.take(Key::V4(1)).unwrap();
        let plan = Plan {
            head: Duration::from_secs(40),
            pieces: vec![
                (Duration::from_secs(15), Bytes::from("DB_")),
                (Duration::from_secs(5), Bytes::from("PASSWORD=x\n")),
            ],
            cut: false,
        };
        let start = tokio::time::Instant::now();
        let res = paced(200, "text/plain; charset=utf-8", plan, held).await;
        assert_eq!(start.elapsed(), Duration::from_secs(40));
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers()[header::SERVER], SERVER);
        assert_eq!(caps.in_flight(), 1, "held while the body runs");
        let body = res.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(start.elapsed(), Duration::from_secs(60));
        assert_eq!(body, "DB_PASSWORD=x\n");
        assert_eq!(caps.in_flight(), 0, "given back when the body ends");
    }

    /// **A cut answer breaks off** after what it sent, and still gives its
    /// place back.
    #[tokio::test(start_paused = true)]
    async fn a_cut_answer_breaks_off_and_gives_its_place_back() {
        let caps = Caps::default();
        let held = caps.take(Key::V4(2)).unwrap();
        let plan = Plan {
            head: Duration::from_secs(1),
            pieces: vec![(Duration::from_secs(2), Bytes::from("DB_PASS"))],
            cut: true,
        };
        let res = paced(200, "text/plain; charset=utf-8", plan, held).await;
        assert!(res.into_body().collect().await.is_err(), "cut mid-body");
        assert_eq!(caps.in_flight(), 0);
    }
}
