//! The tripwire on the real endpoints (`docs/gateway_deception.md` §6a):
//! every credential a fake hands out is a token, so a request to a route the
//! gateway would forward that carries one — in its `Authorization` or
//! `X-Api-Key`, its cookies, its query or the start of its body — is a stolen
//! decoy tried on the real thing.
//!
//! **Cheap on every request.** The places are read where they lie, borrowed
//! from the request: nothing is allocated, and nothing but a search for the
//! token's prefix is done, unless the prefix is there. A body is looked at
//! only when it has one, and only its first frame, at most [`BODY_SCANNED`]
//! bytes of it, handed on to the backend untouched ([`peek`]).

use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, HeaderMap, HeaderName};
use bytes::Bytes;
use http_body_util::BodyExt;
use hyper::body::{Body as HttpBody, Frame, SizeHint};

use super::honeytoken::PREFIX;

/// The most of a body's start searched.
pub const BODY_SCANNED: usize = 4 * 1024;
/// How long a body's first frame is waited for before the request is passed
/// on unread.
const PEEK_WAIT: Duration = Duration::from_secs(2);

/// Where a request carried a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    Path,
    Header,
    Cookie,
    Query,
    Body,
}

impl Place {
    pub fn name(self) -> &'static str {
        match self {
            Place::Path => "path",
            Place::Header => "header",
            Place::Cookie => "cookie",
            Place::Query => "query",
            Place::Body => "body",
        }
    }

    /// Whether a token here is a credential presented, not a link followed.
    pub fn is_credential(self) -> bool {
        self != Place::Path
    }
}

/// Whether `bytes` hold the token's prefix.
pub fn carries(bytes: &[u8]) -> bool {
    let p = PREFIX.as_bytes();
    bytes.len() >= p.len() && bytes.windows(p.len()).any(|w| w == p)
}

/// The places of a request's credentials that hold the token's prefix, as
/// they lie: its `Authorization` and `X-Api-Key` headers, its cookies, and
/// its query. Borrowed: a request without the prefix costs the search alone.
pub fn suspects<'a>(headers: &'a HeaderMap, query: &'a str) -> Vec<(Place, &'a str)> {
    const API_KEY: HeaderName = HeaderName::from_static("x-api-key");
    let mut found = Vec::new();
    for (name, place) in [
        (header::AUTHORIZATION, Place::Header),
        (API_KEY, Place::Header),
        (header::COOKIE, Place::Cookie),
    ] {
        for value in headers.get_all(name) {
            if carries(value.as_bytes()) {
                if let Ok(text) = value.to_str() {
                    found.push((place, text));
                }
            }
        }
    }
    if carries(query.as_bytes()) {
        found.push((Place::Query, query));
    }
    found
}

/// Whether `body` is known to carry nothing: a request without one is never
/// waited on.
pub fn bodiless(body: &Body) -> bool {
    body.is_end_stream() || body.size_hint().upper() == Some(0)
}

/// `body`'s first frame, at most [`BODY_SCANNED`] of it, and the body to hand
/// on — that frame first, then the rest, as it came. A body whose first frame
/// does not come within [`PEEK_WAIT`] is handed on unread.
pub async fn peek(mut body: Body) -> (Body, Option<Bytes>) {
    let first = match tokio::time::timeout(PEEK_WAIT, body.frame()).await {
        Ok(Some(frame)) => frame,
        Ok(None) | Err(_) => return (body, None),
    };
    let head = first
        .as_ref()
        .ok()
        .and_then(|f| f.data_ref())
        .map(|d| d.slice(..d.len().min(BODY_SCANNED)));
    let whole = Body::new(Prepended {
        first: Some(first),
        rest: body,
    });
    (whole, head)
}

/// A body whose first frame was already read: it, then the rest.
struct Prepended {
    first: Option<Result<Frame<Bytes>, axum::Error>>,
    rest: Body,
}

impl HttpBody for Prepended {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        if let Some(first) = self.first.take() {
            return Poll::Ready(Some(first));
        }
        Pin::new(&mut self.rest).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.first.is_none() && self.rest.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        let ahead = self
            .first
            .as_ref()
            .and_then(|f| f.as_ref().ok())
            .and_then(|f| f.data_ref())
            .map_or(0, |d| d.len() as u64);
        let rest = self.rest.size_hint();
        let mut hint = SizeHint::new();
        hint.set_lower(rest.lower() + ahead);
        if let Some(upper) = rest.upper() {
            hint.set_upper(upper + ahead);
        }
        hint
    }
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderValue;
    use futures::stream;

    use super::*;

    const TOKEN: &str = "tkr_0123456789abcdef0123456789abcdef0123456789abcdef";

    /// **A request without the prefix costs the search alone**: a browser's
    /// headers, a bearer that is no token, cookies and a query — nothing is
    /// found, and its empty body is never waited on.
    #[test]
    fn a_normal_request_pays_nothing_beyond_the_prefix_search() {
        let mut h = HeaderMap::new();
        h.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer eyJhbGciOi.abc.def"),
        );
        h.insert(
            header::COOKIE,
            HeaderValue::from_static("session=abc.def; theme=dark"),
        );
        h.insert(header::USER_AGENT, HeaderValue::from_static("Mozilla/5.0"));
        assert!(suspects(&h, "page=2&q=tkr").is_empty());
        assert!(bodiless(&Body::empty()));
        assert!(!carries(b"tkr"));
        assert!(!carries(b""));
    }

    /// **A token in a credential's place is found where it lies**: the
    /// `Authorization` and `X-Api-Key` headers, a cookie, the query.
    #[test]
    fn a_token_is_found_in_each_credentials_place() {
        let mut h = HeaderMap::new();
        h.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {TOKEN}")).unwrap(),
        );
        h.insert(
            HeaderName::from_static("x-api-key"),
            HeaderValue::from_static(TOKEN),
        );
        h.append(
            header::COOKIE,
            HeaderValue::from_str(&format!("sid={TOKEN}")).unwrap(),
        );
        let query = format!("key={TOKEN}");
        let bearer = format!("Bearer {TOKEN}");
        let cookie = format!("sid={TOKEN}");
        assert_eq!(
            suspects(&h, &query),
            [
                (Place::Header, bearer.as_str()),
                (Place::Header, TOKEN),
                (Place::Cookie, cookie.as_str()),
                (Place::Query, query.as_str()),
            ]
        );
        assert!(!Place::Path.is_credential() && Place::Body.is_credential());
    }

    /// **A body is peeked and handed on whole**: its first frame, at most
    /// [`BODY_SCANNED`] of it, and every byte after.
    #[tokio::test]
    async fn a_body_is_peeked_and_handed_on_whole() {
        let mut first = vec![b'a'; BODY_SCANNED + 10];
        first[..TOKEN.len()].copy_from_slice(TOKEN.as_bytes());
        let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
            Ok(Bytes::from(first.clone())),
            Ok(Bytes::from_static(b"-rest")),
        ];
        let body = Body::from_stream(stream::iter(chunks));
        assert!(!bodiless(&body));
        let (body, head) = peek(body).await;
        let head = head.unwrap();
        assert_eq!(head.len(), BODY_SCANNED);
        assert!(carries(&head));
        let whole = body.collect().await.unwrap().to_bytes();
        let mut want = first;
        want.extend_from_slice(b"-rest");
        assert_eq!(whole.as_ref(), want.as_slice());
    }

    /// **A known length is kept** for the backend: the frame read, and what
    /// is left.
    #[tokio::test]
    async fn a_peeked_body_keeps_its_length() {
        let (body, head) = peek(Body::from("password=hunter2")).await;
        assert_eq!(head.as_deref(), Some(&b"password=hunter2"[..]));
        assert_eq!(body.size_hint().exact(), Some(16));
        assert_eq!(
            body.collect().await.unwrap().to_bytes().as_ref(),
            b"password=hunter2"
        );
    }
}
