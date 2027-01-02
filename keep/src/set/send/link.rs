//! `keep send` in the cluster: a member of the app `keep` for as long as it
//! runs, under a node of its own and a host name no machine has, so a request
//! for this machine's keep never comes here. It serves keep's routes with no
//! service to name, and sends its requests to `group:keep`, which the gateway
//! passes to the keep of the machine they name.

use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use cluster::card;
use cluster::dial::Connect;
use cluster::gateway::KEEP;
use cluster::handshake::GroupKey;
use cluster::member::{AppMember, Identity};
use cluster::version::this_build;
use http_body_util::BodyExt;
use hyper::body::{Body, Bytes, Frame};
use hyper::client::conn::http1;
use hyper::{Method, Request};
use hyper_util::rt::TokioIo;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use sysinfo::System;
use tokio::fs::File;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::sync::mpsc;
use tokio::time::{sleep, timeout};

use crate::presence::capacity;
use crate::remote;
use crate::set::{Declared, Told, SET};

/// The machine a request is for, as the gateway reads it
/// (`web::cluster::keeps`).
const HOST_HEADER: &str = "x-tokera-host";

/// How long one request may take. The largest carries a piece over a slow link.
const ANSWER: Duration = Duration::from_secs(10 * 60);

/// How long to wait to be a member before saying that there is no way there.
const ADMITTED: Duration = Duration::from_secs(15);

/// How much of a file is read at a time.
const READ: usize = 256 << 10;

/// Why a request came to nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failed {
    /// keep refuses it, and would again.
    Refused(String),
    /// It did not get there, or not whole: it is tried again.
    Broken(String),
}

fn broken(e: impl ToString) -> Failed {
    Failed::Broken(e.to_string())
}

/// This process in the cluster, and the machine it sends to.
pub struct Link {
    member: Arc<AppMember>,
    to: String,
}

/// A request's body, as it is read from a file.
struct Bytesful(mpsc::Receiver<std::io::Result<Bytes>>);

impl Body for Bytesful {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<std::io::Result<Frame<Bytes>>>> {
        self.0
            .poll_recv(cx)
            .map(|next| next.map(|read| read.map(Frame::data)))
    }
}

/// keep's answer to a request it refuses, and the gateway's.
#[derive(Deserialize)]
struct Refused {
    error: String,
    detail: String,
}

#[derive(Deserialize)]
struct Held {
    held: u64,
}

impl Link {
    /// Join the cluster of `key` at `url` through `connector`, to send to the
    /// keep of machine `to`.
    pub fn join<C>(key: GroupKey, url: String, to: &str, connector: C) -> Link
    where
        C: Connect + Send + 'static,
        C::Tx: Send,
        C::Rx: Send,
    {
        let machine = System::host_name().unwrap_or_else(|| "a-machine".into());
        let member = AppMember::new(
            Identity {
                app: KEEP.to_string(),
                node: rand::random::<u64>().max(1),
                host: format!("{machine}-sending"),
                card: card::this(),
                build: this_build(),
                model: None,
                repos: Vec::new(),
                leaseholder: true,
            },
            key,
            vec![url],
            remote::table(),
            Box::new(capacity),
            None,
            Instant::now(),
        );
        let run = member.clone();
        tokio::spawn(async move {
            let stopped = run
                .run(0, connector, |conn| {
                    remote::serve(conn, Arc::new(Vec::new()))
                })
                .await;
            eprintln!("keep send: left the cluster: {stopped:?}");
        });
        Link {
            member,
            to: to.to_string(),
        }
    }

    /// Leave the cluster.
    pub fn leave(&self) {
        self.member.shutdown("the set was sent");
    }

    /// Declare the set, and what keep makes of it.
    pub async fn declare(&self, declared: &Declared) -> Result<Told, Failed> {
        let (tx, body) = mpsc::channel(1);
        let _ = tx
            .send(Ok(Bytes::from(
                serde_json::to_vec(declared).map_err(broken)?,
            )))
            .await;
        drop(tx);
        self.ask(Method::POST, SET, body).await
    }

    /// Send `bytes` of the file at `source` from byte `at` on; how much of it is
    /// there then.
    pub async fn piece(
        &self,
        declared: &Declared,
        sha256: &str,
        source: &Path,
        at: u64,
        bytes: u64,
    ) -> Result<u64, Failed> {
        let unread = |e: std::io::Error| Failed::Refused(format!("{}: {e}", source.display()));
        let mut file = File::open(source).await.map_err(unread)?;
        file.seek(std::io::SeekFrom::Start(at))
            .await
            .map_err(unread)?;
        let (tx, body) = mpsc::channel(4);
        tokio::spawn(async move {
            let mut file = file.take(bytes);
            loop {
                let mut buf = vec![0; READ];
                match file.read(&mut buf).await {
                    Ok(0) => return,
                    Ok(n) => {
                        buf.truncate(n);
                        // The request ended before its bytes did.
                        if tx.send(Ok(Bytes::from(buf))).await.is_err() {
                            return;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                }
            }
        });
        let path = format!(
            "{SET}/{}/{}/{sha256}/{at}",
            declared.service, declared.commit
        );
        let Held { held } = self.ask(Method::PUT, &path, body).await?;
        if bytes > 0 && held <= at {
            return Err(Failed::Broken(format!(
                "nothing of {} arrived",
                source.display()
            )));
        }
        Ok(held)
    }

    async fn ask<T: DeserializeOwned>(
        &self,
        method: Method,
        path: &str,
        body: mpsc::Receiver<std::io::Result<Bytes>>,
    ) -> Result<T, Failed> {
        let waiting = Instant::now();
        while !self.member.admitted() {
            if waiting.elapsed() > ADMITTED {
                return Err(broken("the cluster has not admitted this command"));
            }
            sleep(Duration::from_millis(50)).await;
        }
        // A piece refused while it is being sent: what keep has is asked anew.
        let piece = method == Method::PUT;
        let answered = timeout(ANSWER, self.answer(method, path, body)).await;
        let (status, body) = answered.map_err(|_| broken("no answer came"))??;
        if status == 200 {
            return serde_json::from_slice(&body).map_err(broken);
        }
        let why = match serde_json::from_slice::<Refused>(&body) {
            Ok(refused) => {
                let final_word = refused.error == "refused" && !piece && (400..500).contains(&status);
                if final_word || status == 507 {
                    return Err(Failed::Refused(refused.detail));
                }
                refused.detail
            }
            Err(_) => format!("{} answered {status}", self.to),
        };
        Err(Failed::Broken(why))
    }

    async fn answer(
        &self,
        method: Method,
        path: &str,
        body: mpsc::Receiver<std::io::Result<Bytes>>,
    ) -> Result<(u16, Bytes), Failed> {
        let conn = self
            .member
            .open_group(KEEP)
            .ok_or_else(|| broken("the connection to the cluster broke"))?;
        let (mut sender, connection) = http1::handshake(TokioIo::new(conn))
            .await
            .map_err(broken)?;
        tokio::spawn(async move {
            let _ = connection.await;
        });
        let req = Request::builder()
            .method(method)
            .uri(path)
            .header(HOST_HEADER, &self.to)
            .body(Bytesful(body))
            .map_err(broken)?;
        let res = sender.send_request(req).await.map_err(broken)?;
        let status = res.status().as_u16();
        let body = res.into_body().collect().await.map_err(broken)?;
        Ok((status, body.to_bytes()))
    }
}
