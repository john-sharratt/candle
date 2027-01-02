//! The bytes of a lacking file, from the request that carries them to the
//! file they are for, through no more memory than a buffer.
//!
//! Only a file the set was declared with is taken, only from the byte its
//! piece ends at, and never past its declared size. What arrived before a
//! connection broke stays, and is gone on from. Whether the bytes are the
//! declared ones is asked when the file is whole (`receive`).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use http_body_util::BodyExt;
use hyper::body::Incoming;
use hyper::Request;
use tokio::fs::File;
use tokio::io::{AsyncWriteExt, BufWriter};
use tokio::task::spawn_blocking;
use tokio::time::timeout;

use super::manifest;
use super::names::{is_commit, is_sha256};
use super::receive::{declared_in, part_of, piece_of};
use super::{Refusal, SET};
use crate::companions::CompanionsCfg;

/// How long a request may bring nothing before its connection is given up.
const SILENCE: Duration = Duration::from_secs(60);

/// What is gathered before it is written.
const BUFFER: usize = 1 << 20;

/// The pieces being written: one request at a time writes each.
static WRITING: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());

fn writing() -> MutexGuard<'static, BTreeSet<PathBuf>> {
    WRITING.lock().unwrap_or_else(|e| e.into_inner())
}

/// The right to write a piece, until it is dropped.
struct Writing(PathBuf);

impl Writing {
    fn take(piece: &Path) -> Option<Writing> {
        writing()
            .insert(piece.to_path_buf())
            .then(|| Writing(piece.to_path_buf()))
    }
}

impl Drop for Writing {
    fn drop(&mut self) {
        writing().remove(&self.0);
    }
}

/// What a request's path asks for.
#[derive(Debug, PartialEq, Eq)]
pub struct Ask {
    pub service: String,
    commit: String,
    sha256: String,
    at: u64,
}

/// Read `path`, `/v1/keep/set/<service>/<commit>/<sha256>/<at>`.
pub fn ask_of(path: &str) -> Result<Ask, Refusal> {
    let parts: Vec<&str> = path
        .strip_prefix(SET)
        .and_then(|rest| rest.strip_prefix('/'))
        .map(|rest| rest.split('/').collect())
        .unwrap_or_default();
    let read = match parts[..] {
        [service, commit, sha256, at] if is_commit(commit) && is_sha256(sha256) => {
            at.parse().ok().map(|at| Ask {
                service: service.into(),
                commit: commit.into(),
                sha256: sha256.into(),
                at,
            })
        }
        _ => None,
    };
    read.ok_or_else(|| {
        Refusal::new(
            422,
            format!("a file's bytes go to {SET}/<service>/<commit>/<sha256>/<at>"),
        )
    })
}

/// A piece open to be written from where it ends.
struct Open {
    file: fs::File,
    held: u64,
    size: u64,
    _writing: Writing,
}

fn open(cfg: &CompanionsCfg, ask: &Ask) -> Result<Open, Refusal> {
    let broken = |e: std::io::Error| Refusal::new(500, format!("the piece: {e}"));
    let part = part_of(&cfg.sets, &ask.commit);
    let size = manifest::read(&declared_in(&part))
        .map_err(broken)?
        .and_then(|m| {
            let file = m.files.into_iter().find(|f| f.sha256 == ask.sha256)?;
            Some(file.size)
        })
        .ok_or_else(|| {
            Refusal::new(
                409,
                "no set of this commit that is still to come was declared with this file",
            )
        })?;
    let piece = piece_of(&part, &ask.sha256);
    let writing = Writing::take(&piece)
        .ok_or_else(|| Refusal::new(409, "another request is writing this file"))?;
    let file = fs::File::options()
        .create(true)
        .append(true)
        .open(&piece)
        .map_err(broken)?;
    let held = file.metadata().map_err(broken)?.len();
    if held != ask.at {
        return Err(Refusal::new(
            409,
            format!("the file is here up to byte {held}, not {}", ask.at),
        ));
    }
    Ok(Open {
        file,
        held,
        size,
        _writing: writing,
    })
}

/// Write the body of `req` to the piece `ask` names; how much of the file is
/// here then.
///
/// It runs as a task of its own: a connection that breaks drops the request
/// and not this, so what had arrived is written before the piece is let go.
pub async fn receive(
    cfg: CompanionsCfg,
    ask: Ask,
    req: Request<Incoming>,
) -> Result<u64, Refusal> {
    let run = tokio::spawn(async move {
        let open = spawn_blocking(move || open(&cfg, &ask))
            .await
            .map_err(|e| Refusal::new(500, format!("the piece: {e}")))??;
        write(open, req.into_body()).await
    });
    run.await
        .unwrap_or_else(|e| Err(Refusal::new(500, format!("the piece: {e}"))))
}

async fn write(open: Open, mut body: Incoming) -> Result<u64, Refusal> {
    let Open {
        file,
        mut held,
        size,
        _writing,
    } = open;
    let mut out = BufWriter::with_capacity(BUFFER, File::from_std(file));
    let arrived = loop {
        let frame = match timeout(SILENCE, body.frame()).await {
            Ok(Some(Ok(frame))) => frame,
            Ok(Some(Err(e))) => break Err(Refusal::new(400, format!("the bytes stopped: {e}"))),
            Ok(None) => break Ok(()),
            Err(_) => break Err(Refusal::new(408, "no byte came for a minute")),
        };
        let Ok(bytes) = frame.into_data() else {
            continue;
        };
        if bytes.len() as u64 > size - held.min(size) {
            break Err(Refusal::new(
                422,
                format!("more bytes came than the {size} declared"),
            ));
        }
        if let Err(e) = out.write_all(&bytes).await {
            break Err(Refusal::new(500, format!("the piece: {e}")));
        }
        held += bytes.len() as u64;
    };
    out.flush()
        .await
        .map_err(|e| Refusal::new(500, format!("the piece: {e}")))?;
    arrived.map(|()| held)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pieces_path_is_read_whole_or_not_at_all() {
        let (commit, sum) = ("a".repeat(40), "b".repeat(64));
        assert_eq!(
            ask_of(&format!("{SET}/game/{commit}/{sum}/77")).unwrap(),
            Ask {
                service: "game".into(),
                commit: commit.clone(),
                sha256: sum.clone(),
                at: 77
            }
        );
        for path in [
            format!("{SET}/game/{commit}/{sum}"),
            format!("{SET}/game/{commit}/{sum}/-1"),
            format!("{SET}/game/{commit}/{sum}/1/2"),
            format!("{SET}/game/../{sum}/1"),
            format!("{SET}/game/{commit}/../1"),
            format!("{SET}/game/{commit}/..%2f..%2fx/1"),
            SET.to_string(),
        ] {
            assert_eq!(ask_of(&path).unwrap_err().status, 422, "{path}");
        }
    }

    /// One request at a time writes a piece, and the next may once it is done.
    #[test]
    fn a_piece_has_one_writer() {
        let piece = Path::new("one-writer");
        let first = Writing::take(piece).unwrap();
        assert!(Writing::take(piece).is_none());
        drop(first);
        assert!(Writing::take(piece).is_some());
    }
}
