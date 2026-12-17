//! The plain entrance: HTTP/1.1 and cleartext HTTP/2 on `server.bind`, where
//! the CA's HTTP-01 challenges arrive, a tunnel terminating TLS itself delivers
//! requests, and an `http://` visitor is sent on to the TLS entrance.
//!
//! Each connection is admitted against the entrance's caps ([`Conns`]) and
//! served with the time limits every entrance keeps ([`conn::builder`]), so a
//! client that opens many connections, or sends its headers a byte at a time,
//! cannot hold the gateway's sockets.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::Router;
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::Request;
use hyper_util::rt::TokioIo;
use hyper_util::server::graceful::GracefulShutdown;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tower::Service;

use crate::conn;
use crate::conns::Conns;

/// Accept connections until `stop` flips, each served on its own task; then
/// stop accepting and wait for every open connection to finish what it is
/// answering.
pub async fn serve(listener: TcpListener, router: Router, mut stop: watch::Receiver<bool>) {
    let conns = Arc::new(Conns::default());
    let graceful = GracefulShutdown::new();
    loop {
        let (sock, peer) = tokio::select! {
            accepted = listener.accept() => match accepted {
                Ok(a) => a,
                Err(e) => {
                    // Out of descriptors, mostly: accepting again at once
                    // would spin on the same error.
                    tracing::warn!(error = %e, "web: accept failed");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                    continue;
                }
            },
            _ = stop.changed() => break,
        };
        let Some(admitted) = conns.admit(peer.ip()) else {
            tracing::debug!(%peer, open = conns.open(), "web: connection refused at its cap");
            continue;
        };
        // **No Nagle on the client side.** A response body leaves in many
        // small writes; with Nagle on, each one waits for the ACK of the last,
        // and the client's delayed ACK holds that for up to ~200 ms. Over
        // Cloudflare's round trip that capped a 150 KB response at ~20 KB/s.
        let _ = sock.set_nodelay(true);
        let router = router.clone();
        let watcher = graceful.watcher();
        tokio::spawn(async move {
            let _admitted = admitted;
            let svc = service_fn(move |req: Request<Incoming>| {
                let mut router = router.clone();
                async move {
                    let mut req = req.map(Body::new);
                    req.extensions_mut().insert(ConnectInfo(peer));
                    let res = match router.call(req).await {
                        Ok(r) => r,
                        Err(never) => match never {},
                    };
                    Ok::<_, Infallible>(res)
                }
            });
            // With upgrades: a member's socket and a websocket are HTTP/1.1
            // upgrades.
            let served = conn::builder()
                .serve_connection_with_upgrades(TokioIo::new(sock), svc)
                .into_owned();
            if let Err(e) = watcher.watch(served).await {
                tracing::debug!(%peer, error = %e, "web: connection ended");
            }
        });
    }
    drop(listener);
    graceful.shutdown().await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;

    use axum::routing::get;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    /// A router answering who called it.
    fn router() -> Router {
        Router::new().route(
            "/",
            get(|ConnectInfo(peer): ConnectInfo<SocketAddr>| async move { peer.ip().to_string() }),
        )
    }

    async fn started() -> (SocketAddr, watch::Sender<bool>, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = watch::channel(false);
        let task = tokio::spawn(serve(listener, router(), rx));
        (addr, tx, task)
    }

    /// A request is served, and the router is told who its peer is.
    #[tokio::test]
    async fn a_request_is_served_with_its_peer() {
        let (addr, stop, task) = started().await;
        let mut c = TcpStream::connect(addr).await.unwrap();
        c.write_all(b"GET / HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut answer = String::new();
        c.read_to_string(&mut answer).await.unwrap();
        assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
        assert!(answer.ends_with("127.0.0.1"), "{answer}");
        stop.send(true).unwrap();
        task.await.unwrap();
    }

    /// **A client that never finishes its headers is closed at
    /// [`conn::HEADERS`]**, with nothing served. The connection serves one
    /// whole request first, so the server is reading the next one's headers
    /// before the paused clock is let run.
    #[tokio::test(start_paused = true)]
    async fn a_slow_header_is_closed_at_the_bound() {
        let (addr, stop, task) = started().await;
        let mut c = TcpStream::connect(addr).await.unwrap();
        c.write_all(b"GET / HTTP/1.1\r\nhost: x\r\n\r\n")
            .await
            .unwrap();
        let mut first = Vec::new();
        let mut buf = [0u8; 1024];
        while !String::from_utf8_lossy(&first).ends_with("127.0.0.1") {
            let n = c.read(&mut buf).await.unwrap();
            assert_ne!(n, 0, "closed before the first answer");
            first.extend_from_slice(&buf[..n]);
        }
        c.write_all(b"GET / HTTP/1.1\r\nhost: x\r\n").await.unwrap();
        let mut answer = Vec::new();
        let read = tokio::time::timeout(
            conn::HEADERS + Duration::from_secs(5),
            c.read_to_end(&mut answer),
        )
        .await;
        assert!(read.is_ok(), "the connection was still open past the bound");
        assert!(!String::from_utf8_lossy(&answer).contains("200 OK"));
        stop.send(true).unwrap();
        task.await.unwrap();
    }
}
