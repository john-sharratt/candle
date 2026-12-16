//! Closing the visits a stopped gateway left open (`docs/gateway_deception.md`
//! §8). keep stops the gateway by killing it, so no visit is closed on the way
//! down; instead, at start, the two newest day files are read back, and every
//! visit opened before this start that has no `close` line is closed from its
//! own `hit` and `chat` lines — `ended: restart` — its features read as they
//! would have been. Bounded as the live visits are: at most
//! [`MOST_OPEN`](super::MOST_OPEN) visits and [`MOST_HITS`](super::MOST_HITS)
//! requests each.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::{close_line, digest, Ended, Hit, CHAT, MOST_HITS, MOST_OPEN};
use crate::guard::deception::fakes::Tried;

/// A visit left open, as its lines tell it.
#[derive(Debug, Clone, PartialEq)]
pub struct Left {
    pub id: String,
    pub client: String,
    pub opened_ms: u64,
    pub last_ms: u64,
    pub hits: Vec<Hit>,
    pub variant: Option<String>,
}

/// The day files of visits in `dir`, the newest two, oldest first.
fn newest_two(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("sessions-") && n.ends_with(".log"))
        })
        .collect();
    files.sort();
    let skip = files.len().saturating_sub(2);
    files.split_off(skip)
}

/// How a `hit` line names its answer, as the visit holds it.
fn how_of(how: &str) -> &'static str {
    match how {
        "fast" => "fast",
        "slow" => "slow",
        "cut" => "cut",
        CHAT => CHAT,
        _ => "refused",
    }
}

/// A `hit` line as the request it records.
fn hit_of(v: &Value) -> Hit {
    let text = |k: &str| v[k].as_str().unwrap_or("").to_string();
    let flag = |k: &str| v[k].as_bool().unwrap_or(false);
    Hit {
        at_ms: v["t_ms"].as_u64().unwrap_or(0),
        wait_ms: v["wait_ms"].as_u64().unwrap_or(0),
        method: text("method"),
        path: text("path"),
        payload: digest(v["payload"].as_str().unwrap_or("")),
        status: v["status"].as_u64().unwrap_or(0) as u16,
        how: how_of(v["how"].as_str().unwrap_or("")),
        tried: v["login"].as_object().map(|l| Tried {
            user: l.get("user").and_then(Value::as_str).unwrap_or("").into(),
            pass: l.get("pass").and_then(Value::as_str).unwrap_or("").into(),
            accepted: l.get("accepted").and_then(Value::as_bool).unwrap_or(false),
        }),
        token_used: flag("token_used"),
        clue_followed: flag("clue_followed"),
        followed_link: flag("followed_link"),
    }
}

/// The visits the lines `read` gives — read twice, streamed — opened before
/// `before_ms` and never closed, in the order they opened.
pub fn left_open<I>(read: impl Fn() -> I, before_ms: u64) -> Vec<Left>
where
    I: Iterator<Item = String>,
{
    let parsed = || read().filter_map(|l| serde_json::from_str::<Value>(&l).ok());
    let closed: HashSet<String> = parsed()
        .filter(|v| v["line"] == "close")
        .filter_map(|v| v["visit"].as_str().map(str::to_string))
        .collect();
    let mut order = Vec::new();
    let mut left: HashMap<String, Left> = HashMap::new();
    for v in parsed() {
        let Some(id) = v["visit"].as_str() else {
            continue;
        };
        if closed.contains(id) {
            continue;
        }
        let ts = v["ts"].as_u64().unwrap_or(0);
        match v["line"].as_str() {
            Some("open") if ts < before_ms && left.len() < MOST_OPEN => {
                order.push(id.to_string());
                left.insert(
                    id.to_string(),
                    Left {
                        id: id.to_string(),
                        client: v["client"].as_str().unwrap_or("").to_string(),
                        opened_ms: ts,
                        last_ms: ts,
                        hits: Vec::new(),
                        variant: None,
                    },
                );
            }
            Some("hit") => {
                if let Some(visit) = left.get_mut(id) {
                    visit.last_ms = visit.last_ms.max(ts);
                    if visit.hits.len() < MOST_HITS {
                        visit.hits.push(hit_of(&v));
                    }
                }
            }
            Some("chat") => {
                if let Some(visit) = left.get_mut(id) {
                    visit.variant = v["variant"].as_str().map(str::to_string);
                }
            }
            _ => {}
        }
    }
    order
        .into_iter()
        .filter_map(|id| left.remove(&id))
        .collect()
}

/// Close every visit the day files in `dir` hold open from before
/// `before_ms`; how many.
pub fn recover(dir: &Path, before_ms: u64) -> usize {
    let files = newest_two(dir);
    let read = || {
        files
            .iter()
            .filter_map(|file| File::open(file).ok())
            .flat_map(|f| BufReader::new(f).lines().map_while(Result::ok))
    };
    let left = left_open(read, before_ms);
    for v in &left {
        close_line(
            &v.id,
            &v.client,
            &v.hits,
            v.last_ms.saturating_sub(v.opened_ms) / 1_000,
            v.variant.as_deref(),
            Ended::Restart,
        );
    }
    left.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(text: &[&str]) -> Vec<String> {
        text.iter().map(|l| l.to_string()).collect()
    }

    /// **A visit opened before the start and never closed is left open**, its
    /// requests and variant read back; a closed one, and one opened since the
    /// start, are not.
    #[test]
    fn a_visit_never_closed_is_read_back() {
        let log = lines(&[
            r#"{"line":"open","visit":"a@1","client":"203.0.113.1","ts":1000}"#,
            r#"{"line":"hit","visit":"a@1","n":0,"t_ms":0,"method":"GET","path":"/.env","payload":"","status":200,"how":"fast","wait_ms":300,"login":null,"token_used":false,"clue_followed":false,"followed_link":false,"ts":1000}"#,
            r#"{"line":"open","visit":"b@1","client":"203.0.113.2","ts":1500}"#,
            r#"{"line":"close","visit":"b@1","ts":1600}"#,
            r#"{"line":"hit","visit":"a@1","n":1,"t_ms":4000,"method":"POST","path":"/admin","payload":"u=a&p=b","status":200,"how":"slow","wait_ms":2000,"login":{"user":"admin","pass":"admin","accepted":true},"token_used":true,"clue_followed":false,"followed_link":false,"ts":5000}"#,
            r#"{"line":"chat","visit":"a@1","variant":"open","turn":1,"ts":5100}"#,
            r#"{"line":"open","visit":"c@9","client":"203.0.113.3","ts":9000}"#,
            "not json",
        ]);
        let left = left_open(|| log.iter().cloned(), 8_000);
        assert_eq!(left.len(), 1);
        let a = &left[0];
        assert_eq!((a.id.as_str(), a.client.as_str()), ("a@1", "203.0.113.1"));
        assert_eq!((a.opened_ms, a.last_ms), (1000, 5000));
        assert_eq!(a.variant.as_deref(), Some("open"));
        assert_eq!(a.hits.len(), 2);
        assert_eq!(a.hits[1].how, "slow");
        assert_eq!(a.hits[1].payload, digest("u=a&p=b"));
        assert_eq!(
            a.hits[1].tried,
            Some(Tried {
                user: "admin".into(),
                pass: "admin".into(),
                accepted: true
            })
        );
        assert!(a.hits[1].token_used);
    }

    /// **The newest two day files are read, oldest first**; nothing else in
    /// the folder is.
    #[test]
    fn the_newest_two_day_files_are_read() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "sessions-2026-12-14.log",
            "sessions-2026-12-15.log",
            "sessions-2026-12-16.log",
            "access-2026-12-16.log",
        ] {
            fs::write(dir.path().join(name), "").unwrap();
        }
        let names: Vec<String> = newest_two(dir.path())
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            ["sessions-2026-12-15.log", "sessions-2026-12-16.log"]
        );
        assert!(newest_two(&dir.path().join("missing")).is_empty());
    }

    /// **A visit spanning midnight is closed from both days**, once.
    #[test]
    fn a_visit_across_midnight_is_closed_once() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("sessions-2026-12-15.log"),
            r#"{"line":"open","visit":"a@1","client":"203.0.113.1","ts":1000}"#.to_string() + "\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("sessions-2026-12-16.log"),
            r#"{"line":"hit","visit":"a@1","n":0,"t_ms":0,"method":"GET","path":"/x","payload":"","status":200,"how":"fast","wait_ms":0,"login":null,"token_used":false,"clue_followed":false,"followed_link":false,"ts":2000}"#.to_string() + "\n",
        )
        .unwrap();
        assert_eq!(recover(dir.path(), 10_000), 1);
    }
}
