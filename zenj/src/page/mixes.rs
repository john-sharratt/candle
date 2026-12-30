//! The sets recorded, for the page's admins to take away (§14.1): the files
//! the recorder writes ([`crate::room::tape`]), the one being written now
//! among them, as far as it has come.

use std::fs::DirEntry;
use std::io;
use std::path::{Path, PathBuf};

use axum::body::Body;
use axum::extract::Request;
use axum::http::header::{CACHE_CONTROL, CONTENT_DISPOSITION, CONTENT_TYPE};
use axum::http::HeaderValue;
use axum::response::Response;
use serde::Serialize;
use tower::ServiceExt;
use tower_http::services::ServeFile;

/// Nothing between here and the browser keeps a copy: a cache on the way that
/// did, as they do for a `.flac`, would hand it to anyone who asked.
pub const NOWHERE: HeaderValue = HeaderValue::from_static("private, no-store, no-transform");

#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Recorded {
    pub name: String,
    pub bytes: u64,
}

fn one(f: io::Result<DirEntry>) -> Option<Recorded> {
    let path = f.ok()?.path();
    // What the folder's own list says of a file still open is out of date.
    let meta = path.metadata().ok().filter(|m| m.is_file())?;
    let name = path.file_name()?.to_str()?.to_string();
    name.ends_with(".flac").then_some(Recorded {
        name,
        bytes: meta.len(),
    })
}

/// The recordings in `dir`, the newest first; none when there is no folder.
pub fn all(dir: &Path) -> Vec<Recorded> {
    let Ok(files) = dir.read_dir() else {
        return Vec::new();
    };
    let mut all: Vec<Recorded> = files.filter_map(one).collect();
    // They are named by when they began.
    all.sort_by(|a, b| b.name.cmp(&a.name));
    all
}

/// The file of the recording called `name`: only what [`all`] lists is one.
pub fn file(dir: &Path, name: &str) -> Option<PathBuf> {
    let is = all(dir).iter().any(|r| r.name == name);
    is.then(|| dir.join(name))
}

/// The recording at `file` as `req` asks for it: whole, or the rest of one
/// that broke off.
pub async fn send(file: &Path, req: Request) -> Response {
    let name = file
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let mut res = match ServeFile::new(file).oneshot(req).await {
        Ok(res) => res.map(Body::new),
        Err(never) => match never {},
    };
    let h = res.headers_mut();
    h.insert(CACHE_CONTROL, NOWHERE);
    h.insert(CONTENT_TYPE, HeaderValue::from_static("audio/flac"));
    if let Ok(v) = HeaderValue::from_str(&format!("attachment; filename=\"{name}\"")) {
        h.insert(CONTENT_DISPOSITION, v);
    }
    res
}

#[cfg(test)]
mod tests {
    use std::fs;

    use axum::body::to_bytes;
    use axum::http::header::{CONTENT_RANGE, RANGE};

    use super::*;

    const OLD: &str = "mix 2026-12-30 20-00-00.flac";
    const NEW: &str = "mix 2026-12-31 14-00-00.flac";

    fn recorded() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join(OLD), b"old").unwrap();
        fs::write(dir.path().join(NEW), b"0123456789").unwrap();
        fs::write(dir.path().join("set.json"), b"{}").unwrap();
        dir
    }

    /// **The recordings are listed, the newest first, and nothing else is
    /// given**, whatever it is called.
    #[test]
    fn only_a_recording_is_given() {
        let dir = recorded();
        let is = |name: &str, bytes| Recorded {
            name: name.into(),
            bytes,
        };
        assert_eq!(all(dir.path()), [is(NEW, 10), is(OLD, 3)]);
        assert_eq!(file(dir.path(), NEW), Some(dir.path().join(NEW)));
        for no in ["set.json", "", "..", "../page/people.yaml", "mix.flac"] {
            assert_eq!(file(dir.path(), no), None, "{no}");
        }
        assert_eq!(all(&dir.path().join("none")), []);
    }

    /// **A download that broke off goes on where it was**, and no cache on
    /// the way keeps one.
    #[tokio::test]
    async fn a_recording_is_sent_whole_or_from_where_it_broke_off() {
        let dir = recorded();
        let path = dir.path().join(NEW);
        for (range, status, want) in [
            (None, 200, "0123456789"),
            (Some("bytes=6-"), 206, "6789"),
        ] {
            let mut req = Request::builder().uri("/");
            if let Some(r) = range {
                req = req.header(RANGE, r);
            }
            let res = send(&path, req.body(Body::empty()).unwrap()).await;
            assert_eq!(res.status(), status);
            let h = res.headers().clone();
            assert_eq!(h[CACHE_CONTROL], "private, no-store, no-transform");
            assert_eq!(
                h[CONTENT_DISPOSITION],
                format!("attachment; filename=\"{NEW}\"")
            );
            assert_eq!(h.contains_key(CONTENT_RANGE), range.is_some());
            assert_eq!(to_bytes(res.into_body(), 99).await.unwrap(), want);
        }
    }
}
