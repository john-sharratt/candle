//! How each entrance serves one TCP connection: HTTP/1.1 or HTTP/2, whichever
//! the client speaks, with the time limits that keep a slow client from holding
//! it for ever.
//!
//! - **HTTP/1.1** must send a request's headers within [`HEADERS`] — the first
//!   request's, and each next one's on a kept-alive connection. A client that
//!   trickles a header a byte at a time (a slowloris) is closed at that bound
//!   rather than holding its socket open indefinitely.
//! - **HTTP/2** is pinged every [`PING_EVERY`] while it is open and closed when
//!   a ping goes unanswered for [`PING_WAIT`], and one connection runs at most
//!   [`STREAMS`] requests at once.
//!
//! Neither limit touches a response in flight: a long download, a stream of
//! events or an upgraded websocket runs as long as it needs.

use std::time::Duration;

use hyper_util::rt::{TokioExecutor, TokioTimer};
use hyper_util::server::conn::auto::Builder;

/// How long an HTTP/1.1 client has to send a request's headers.
pub const HEADERS: Duration = Duration::from_secs(30);
/// How often an open HTTP/2 connection is pinged.
pub const PING_EVERY: Duration = Duration::from_secs(30);
/// How long a ping's answer is waited for before the connection is closed.
pub const PING_WAIT: Duration = Duration::from_secs(20);
/// The most requests one HTTP/2 connection runs at once.
pub const STREAMS: u32 = 128;

/// The connection builder both entrances serve with.
pub fn builder() -> Builder<TokioExecutor> {
    let mut builder = Builder::new(TokioExecutor::new());
    builder
        .http1()
        .timer(TokioTimer::new())
        .header_read_timeout(HEADERS);
    builder
        .http2()
        .timer(TokioTimer::new())
        .keep_alive_interval(PING_EVERY)
        .keep_alive_timeout(PING_WAIT)
        .max_concurrent_streams(STREAMS);
    builder
}
