//! HTTP/2 and HTTP/1.1 over TLS — the half of the entrance every client can
//! reach, and the one that tells a client HTTP/3 is there (`Alt-Svc`).

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{header, HeaderValue};
use axum::Router;
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::Request;
use hyper_util::rt::TokioIo;
use hyper_util::server::graceful::GracefulShutdown;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio::time::timeout;
use tokio_rustls::TlsAcceptor;
use tower::Service;

use super::origin::origin_form;
use super::origin_pull::{presented, OriginPull};
use super::SecureEntrance;
use crate::conn;
use crate::conns::Conns;
use crate::guard::ja4::parse_client_hello;

/// How long a client has to finish the TLS handshake. On a public port a
/// connection that opens and sends nothing is routine, and without a bound
/// each one holds a task and a socket for ever.
const HANDSHAKE: Duration = Duration::from_secs(10);

/// How long a client's first record is waited for to fingerprint it; a client
/// slower than this is served without a JA4, and its handshake still has
/// [`HANDSHAKE`].
const PEEK: Duration = Duration::from_secs(2);

/// Accept TLS connections until `stop` flips, each admitted against the
/// entrance's caps ([`Conns`]) and served on its own task in whichever
/// protocol ALPN settled on, with the limits every entrance keeps
/// ([`conn::builder`]); then stop accepting and wait for every open connection
/// to finish what it is answering — HTTP/2 is sent `GOAWAY`, an idle HTTP/1.1
/// connection is closed.
pub async fn serve(
    listener: TcpListener,
    acceptor: TlsAcceptor,
    router: Router,
    alt_svc: HeaderValue,
    mut stop: watch::Receiver<bool>,
) {
    let conns = Arc::new(Conns::default());
    let graceful = GracefulShutdown::new();
    loop {
        let (sock, peer) = tokio::select! {
            accepted = listener.accept() => match accepted {
                Ok(a) => a,
                Err(e) => {
                    // Out of descriptors, mostly. Accepting again at once
                    // would spin on the same error, so the loop rests first —
                    // what `axum::serve` does for the plain entrance.
                    tracing::warn!(error = %e, "tls: accept failed");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                    continue;
                }
            },
            _ = stop.changed() => break,
        };
        let Some(admitted) = conns.admit(peer.ip()) else {
            tracing::debug!(%peer, open = conns.open(), "tls: connection refused at its cap");
            continue;
        };
        // Small response writes must not wait on the client's delayed ACK — the
        // same reason the plain entrance sets it.
        let _ = sock.set_nodelay(true);
        let acceptor = acceptor.clone();
        let router = router.clone();
        let alt_svc = alt_svc.clone();
        let watcher = graceful.watcher();
        tokio::spawn(async move {
            let _admitted = admitted;
            // The client's fingerprint, read from its ClientHello before the
            // handshake consumes it, and carried on every request of the
            // connection (`guard::ja4`).
            let ja4 = timeout(PEEK, peek_hello(&sock))
                .await
                .ok()
                .flatten()
                .and_then(|record| parse_client_hello(&record))
                .map(|hello| hello.ja4());
            let tls = match timeout(HANDSHAKE, acceptor.accept(sock)).await {
                Ok(Ok(s)) => s,
                // Scanners and abandoned handshakes are routine on a public port.
                Ok(Err(e)) => {
                    tracing::debug!(%peer, error = %e, "tls: handshake failed");
                    return;
                }
                Err(_) => {
                    tracing::debug!(%peer, "tls: handshake timed out");
                    return;
                }
            };
            // Cloudflare, pulling for one of the estate's zones (`origin_pull`).
            let pulled = presented(tls.get_ref().1);
            let svc = service_fn(move |req: Request<Incoming>| {
                let mut router = router.clone();
                let alt_svc = alt_svc.clone();
                let ja4 = ja4.clone();
                async move {
                    let mut req = req.map(Body::new);
                    origin_form(&mut req);
                    req.extensions_mut().insert(ConnectInfo(peer));
                    req.extensions_mut().insert(SecureEntrance);
                    if pulled {
                        req.extensions_mut().insert(OriginPull);
                    }
                    if let Some(ja4) = ja4 {
                        req.extensions_mut().insert(ja4);
                    }
                    let mut res = match router.call(req).await {
                        Ok(r) => r,
                        Err(never) => match never {},
                    };
                    res.headers_mut().insert(header::ALT_SVC, alt_svc);
                    Ok::<_, Infallible>(res)
                }
            });
            // With upgrades, so a websocket over HTTP/1.1 reaches the proxy's
            // tunnel exactly as it does on the plain entrance.
            let served = conn::builder()
                .serve_connection_with_upgrades(TokioIo::new(tls), svc)
                .into_owned();
            if let Err(e) = watcher.watch(served).await {
                tracing::debug!(%peer, error = %e, "tls: connection ended");
            }
        });
    }
    drop(listener);
    graceful.shutdown().await;
}

/// The largest first record read for a fingerprint: a TLS record's limit.
const MAX_RECORD: usize = 5 + 16 * 1024;

/// The connection's first TLS record, peeked — left in the socket for the
/// handshake — once all of it has arrived; `None` for anything that is not a
/// handshake record, or a connection that closes first. A ClientHello with a
/// post-quantum key share spans two segments, so a short peek waits briefly
/// for the rest.
async fn peek_hello(sock: &TcpStream) -> Option<Vec<u8>> {
    let mut buf = vec![0u8; MAX_RECORD];
    loop {
        let n = sock.peek(&mut buf).await.ok()?;
        if n == 0 || buf[0] != 0x16 {
            return None;
        }
        if n >= 5 {
            let want = (5 + u16::from_be_bytes([buf[3], buf[4]]) as usize).min(MAX_RECORD);
            if n >= want {
                buf.truncate(want);
                return Some(buf);
            }
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// A record sent in two halves is peeked whole, and is still all there
    /// for the handshake to read afterwards.
    #[tokio::test]
    async fn a_split_record_is_peeked_whole_and_left_in_place() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut record = vec![0x16, 0x03, 0x01, 0x00, 0x08];
        record.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let sent = record.clone();
        let client = tokio::spawn(async move {
            let mut c = TcpStream::connect(addr).await.unwrap();
            c.write_all(&sent[..7]).await.unwrap();
            tokio::time::sleep(Duration::from_millis(50)).await;
            c.write_all(&sent[7..]).await.unwrap();
            tokio::time::sleep(Duration::from_millis(200)).await;
        });
        let (mut sock, _) = listener.accept().await.unwrap();
        let peeked = timeout(PEEK, peek_hello(&sock)).await.unwrap().unwrap();
        assert_eq!(peeked, record);
        let mut read = vec![0u8; record.len()];
        sock.read_exact(&mut read).await.unwrap();
        assert_eq!(read, record);
        client.await.unwrap();
    }

    /// What is not a TLS handshake is not peeked for.
    #[tokio::test]
    async fn plain_http_is_not_a_hello() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let client = tokio::spawn(async move {
            let mut c = TcpStream::connect(addr).await.unwrap();
            c.write_all(b"GET / HTTP/1.1\r\n\r\n").await.unwrap();
            tokio::time::sleep(Duration::from_millis(100)).await;
        });
        let (sock, _) = listener.accept().await.unwrap();
        assert_eq!(timeout(PEEK, peek_hello(&sock)).await.unwrap(), None);
        client.await.unwrap();
    }
}
