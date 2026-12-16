//! A fake sent at a pace (`docs/gateway_deception.md` §3): its headers after
//! the pace's head, then its body in pieces, each after the pace's gap. The
//! place it holds in the caps is given back when its body ends, or when the
//! client gives up and the body is dropped.

use std::convert::Infallible;

use axum::body::Body;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use futures::stream;

use super::caps::Held;
use super::fakes::Fake;
use super::ladder::Pace;

/// What every fake says served it: not the gateway.
const SERVER: &str = "Apache/2.4.58 (Ubuntu)";

/// `body` cut into `n` pieces, none of them empty: a body shorter than `n`
/// is padded with newlines, so every piece puts a byte on the wire.
pub fn pieces(body: String, n: u32) -> Vec<Bytes> {
    let n = n.max(1) as usize;
    let mut bytes = body.into_bytes();
    if bytes.len() < n {
        bytes.resize(n, b'\n');
    }
    let len = bytes.len();
    let bytes = Bytes::from(bytes);
    (0..n)
        .map(|i| bytes.slice(i * len / n..(i + 1) * len / n))
        .collect()
}

/// `fake` at `pace`, holding `held` until its body ends.
pub async fn paced(fake: Fake, pace: Pace, held: Held) -> Response {
    tokio::time::sleep(pace.head).await;
    let gap = pace.gap;
    let body = stream::unfold(
        (pieces(fake.body, pace.pieces).into_iter(), held),
        move |(mut rest, held)| async move {
            let piece = rest.next()?;
            if !gap.is_zero() {
                tokio::time::sleep(gap).await;
            }
            Some((Ok::<Bytes, Infallible>(piece), (rest, held)))
        },
    );
    let mut res = Response::new(Body::from_stream(body));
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
    use std::time::Duration;

    use http_body_util::BodyExt;

    use super::*;
    use crate::guard::bans::Key;
    use crate::guard::deception::caps::Caps;

    /// **The body comes back whole, in the pieces asked for**; a short one is
    /// padded so no piece is empty.
    #[test]
    fn a_body_is_cut_into_pieces_none_empty() {
        let p = pieces("abcdefghij".into(), 3);
        assert_eq!(
            p,
            [Bytes::from("abc"), Bytes::from("def"), Bytes::from("ghij")]
        );
        let short = pieces("ab".into(), 4);
        assert_eq!(short.concat(), b"ab\n\n");
        assert!(short.iter().all(|piece| !piece.is_empty()));
        assert_eq!(pieces("x".into(), 0), [Bytes::from("x")]);
    }

    /// **Headers at the head, the body at the end of its gaps, the place given
    /// back when it ends**, and the fake's status, type and server.
    #[tokio::test(start_paused = true)]
    async fn a_paced_answer_arrives_on_time_and_gives_its_place_back() {
        let caps = Caps::default();
        let held = caps.take(Key::V4(1)).unwrap();
        let fake = Fake {
            status: 200,
            content_type: "text/plain; charset=utf-8",
            body: "DB_PASSWORD=tkr_x\n".into(),
        };
        let pace = Pace {
            head: Duration::from_secs(60),
            pieces: 3,
            gap: Duration::from_secs(20),
        };
        let start = tokio::time::Instant::now();
        let res = paced(fake, pace, held).await;
        assert_eq!(start.elapsed(), Duration::from_secs(60));
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers()[header::SERVER], SERVER);
        assert_eq!(caps.in_flight(), 1, "held while the body runs");
        let body = res.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(start.elapsed(), Duration::from_secs(120));
        assert_eq!(body, "DB_PASSWORD=tkr_x\n");
        assert_eq!(caps.in_flight(), 0, "given back when the body ends");
    }
}
