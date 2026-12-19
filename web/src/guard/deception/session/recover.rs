//! Closing the visits a stopped gateway left open (`docs/gateway_deception.md`
//! §8). keep stops the gateway by killing it, so no visit is closed on the way
//! down; instead, at start, the two newest day files are read back, and every
//! visit opened before this start that has no `close` line is closed from its
//! own `hit` and `chat` lines — `ended: restart` — its features read as they
//! would have been. Bounded as the live visits are: at most
//! [`MOST_OPEN`](super::MOST_OPEN) visits and [`MOST_HITS`](super::MOST_HITS)
//! requests each.
//!
//! The same read gives back the actors (`actors`): every client that opened a
//! visit in the day before this start, with the actor its `open` line named
//! and the paths its visits asked for, and every merge a `link` line recorded
//! since — so an operator stays one actor across a restart. A visit closed
//! here has its list compared as a live close compares it ([`Seed::Closed`]):
//! the gateway is redeployed often, a visit is open thirty minutes after its
//! last request, and a close that compared nothing would leave two clients
//! that walked one list as two actors.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;

use super::actors::rules::{block_of, Signature};
use super::actors::{PATHS_KEPT, REMEMBERED};
use super::{close_line, digest, Closing, Ended, Hit, CHAT, MOST_HITS, MOST_OPEN};
use crate::guard::deception::fakes::Tried;

/// A visit left open, as its lines tell it.
#[derive(Debug, Clone, PartialEq)]
pub struct Left {
    pub id: String,
    /// Its actor, after every merge the log records.
    pub actor: Option<String>,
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

/// The actors the last run knew, as the log tells them, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Seed {
    /// `client` was `actor`'s, as `sig`, `age` before this start. The first
    /// of a client's seeds holds `paths`: every path its visits of the day
    /// asked for, in order, each once, at most [`PATHS_KEPT`].
    Member {
        client: IpAddr,
        actor: String,
        sig: Signature,
        age: Duration,
        paths: Vec<String>,
    },
    /// Actor `gone` was merged into `kept`.
    Merged { gone: String, kept: String },
    /// `client`'s visit was closed at this start (`ended: restart`): its list
    /// is compared with its network's, as at a live close. After every
    /// member and merge.
    Closed { client: IpAddr },
}

/// What the log holds of the last run: the visits it left open, and its
/// actors.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Back {
    pub left: Vec<Left>,
    pub seeds: Vec<Seed>,
}

/// `actor` after every merge `renames` records.
fn resolved(actor: &str, renames: &HashMap<String, String>) -> String {
    let mut at = actor.to_string();
    for _ in 0..64 {
        match renames.get(&at) {
            Some(next) => at = next.clone(),
            None => break,
        }
    }
    at
}

/// What the lines `read` gives — read twice, streamed — hold from before
/// `before_ms`: the visits never closed, in the order they opened, and the
/// actors of the [`REMEMBERED`] before it.
pub fn read_back<I>(read: impl Fn() -> I, before_ms: u64) -> Back
where
    I: Iterator<Item = String>,
{
    let parsed = || read().filter_map(|l| serde_json::from_str::<Value>(&l).ok());
    let closed: HashSet<String> = parsed()
        .filter(|v| v["line"] == "close")
        .filter_map(|v| v["visit"].as_str().map(str::to_string))
        .collect();
    let remembered_from = before_ms.saturating_sub(REMEMBERED.as_millis() as u64);
    let mut order = Vec::new();
    let mut left: HashMap<String, Left> = HashMap::new();
    let mut seeds = Vec::new();
    let mut renames: HashMap<String, String> = HashMap::new();
    // Each remembered visit's client, each client's first seed, and the paths
    // its visits asked for.
    let mut client_of: HashMap<String, IpAddr> = HashMap::new();
    let mut first_seed: HashMap<IpAddr, usize> = HashMap::new();
    let mut walked: HashMap<IpAddr, (HashSet<String>, Vec<String>)> = HashMap::new();
    for v in parsed() {
        let ts = v["ts"].as_u64().unwrap_or(0);
        if ts >= before_ms {
            continue;
        }
        if v["line"] == "link" {
            if let (Some(gone), Some(kept)) = (v["merged"].as_str(), v["actor"].as_str()) {
                renames.insert(gone.to_string(), kept.to_string());
                seeds.push(Seed::Merged {
                    gone: gone.to_string(),
                    kept: kept.to_string(),
                });
            }
            continue;
        }
        let Some(id) = v["visit"].as_str() else {
            continue;
        };
        let actor = v["actor"].as_str();
        if v["line"] == "open" && ts >= remembered_from {
            let client = v["client"].as_str().and_then(|c| c.parse::<IpAddr>().ok());
            if let (Some(client), Some(actor)) = (client, actor) {
                let text = |k: &str| v[k].as_str().unwrap_or("").to_string();
                first_seed.entry(client).or_insert(seeds.len());
                client_of.insert(id.to_string(), client);
                seeds.push(Seed::Member {
                    client,
                    actor: actor.to_string(),
                    sig: Signature {
                        block: block_of(client),
                        asn: v["asn"].as_u64().unwrap_or(0) as u32,
                        ja4h: text("ja4h"),
                        agent: text("agent"),
                    },
                    age: Duration::from_millis(before_ms - ts),
                    paths: Vec::new(),
                });
            }
        }
        if v["line"] == "hit" {
            if let (Some(client), Some(path)) = (client_of.get(id), v["path"].as_str()) {
                let (seen, paths) = walked.entry(*client).or_default();
                if paths.len() < PATHS_KEPT && seen.insert(path.to_string()) {
                    paths.push(path.to_string());
                }
            }
        }
        if closed.contains(id) {
            continue;
        }
        match v["line"].as_str() {
            Some("open") if left.len() < MOST_OPEN => {
                order.push(id.to_string());
                left.insert(
                    id.to_string(),
                    Left {
                        id: id.to_string(),
                        actor: actor.map(str::to_string),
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
    for (client, (_, walk)) in walked {
        if let Some(Seed::Member { paths, .. }) = first_seed.get(&client).map(|&i| &mut seeds[i]) {
            *paths = walk;
        }
    }
    let left: Vec<Left> = order
        .into_iter()
        .filter_map(|id| left.remove(&id))
        .map(|mut l| {
            l.actor = l.actor.map(|a| resolved(&a, &renames));
            l
        })
        .collect();
    seeds.extend(
        left.iter()
            .filter_map(|l| l.client.parse::<IpAddr>().ok())
            .map(|client| Seed::Closed { client }),
    );
    Back { left, seeds }
}

/// Close every visit the day files in `dir` hold open from before
/// `before_ms`, and answer the actors they hold, to be taken up
/// ([`Sessions::seed`](super::Sessions::seed)); with how many were closed.
pub fn recover(dir: &Path, before_ms: u64) -> (usize, Vec<Seed>) {
    let files = newest_two(dir);
    let read = || {
        files
            .iter()
            .filter_map(|file| File::open(file).ok())
            .flat_map(|f| BufReader::new(f).lines().map_while(Result::ok))
    };
    let back = read_back(read, before_ms);
    for v in &back.left {
        close_line(
            &Closing {
                id: &v.id,
                actor: v.actor.as_deref(),
                client: &v.client,
                seconds: v.last_ms.saturating_sub(v.opened_ms) / 1_000,
                variant: v.variant.as_deref(),
                ended: Ended::Restart,
            },
            &v.hits,
        );
    }
    (back.left.len(), back.seeds)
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
        let left = read_back(|| log.iter().cloned(), 8_000).left;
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

    /// **The actors come back with their merges**: each client of the day
    /// before the start, as its `open` line named it, and each merge since;
    /// a visit left open closes as the actor it was merged into.
    #[test]
    fn the_actors_come_back_with_their_merges() {
        let log = lines(&[
            r#"{"line":"open","visit":"a@1","actor":"actor-1","client":"85.11.167.33","asn":197170,"ja4h":"h1","agent":"x","ts":1000}"#,
            r#"{"line":"open","visit":"b@2","actor":"actor-2","client":"85.11.168.9","asn":197170,"ja4h":"h2","agent":"y","ts":2000}"#,
            r#"{"line":"close","visit":"b@2","actor":"actor-2","ts":2500}"#,
            r#"{"line":"link","actor":"actor-1","merged":"actor-2","clients":["85.11.168.9","85.11.167.33"],"why":"canary","ts":3000}"#,
            r#"{"line":"open","visit":"c@9","actor":"actor-9","client":"1.2.3.4","ts":9000}"#,
        ]);
        let back = read_back(|| log.iter().cloned(), 8_000);
        assert_eq!(
            back.seeds,
            [
                Seed::Member {
                    client: "85.11.167.33".parse().unwrap(),
                    actor: "actor-1".into(),
                    sig: Signature {
                        block: "85.11.167.0/24".into(),
                        asn: 197170,
                        ja4h: "h1".into(),
                        agent: "x".into(),
                    },
                    age: Duration::from_millis(7_000),
                    paths: vec![],
                },
                Seed::Member {
                    client: "85.11.168.9".parse().unwrap(),
                    actor: "actor-2".into(),
                    sig: Signature {
                        block: "85.11.168.0/24".into(),
                        asn: 197170,
                        ja4h: "h2".into(),
                        agent: "y".into(),
                    },
                    age: Duration::from_millis(6_000),
                    paths: vec![],
                },
                Seed::Merged {
                    gone: "actor-2".into(),
                    kept: "actor-1".into(),
                },
                Seed::Closed {
                    client: "85.11.167.33".parse().unwrap(),
                },
            ]
        );
        assert_eq!(back.left.len(), 1);
        assert_eq!(back.left[0].actor.as_deref(), Some("actor-1"));
        let renamed = lines(&[
            r#"{"line":"open","visit":"b@2","actor":"actor-2","client":"85.11.168.9","ts":2000}"#,
            r#"{"line":"link","actor":"actor-1","merged":"actor-2","clients":[],"why":"canary","ts":3000}"#,
        ]);
        let back = read_back(|| renamed.iter().cloned(), 8_000);
        assert_eq!(back.left[0].actor.as_deref(), Some("actor-1"));
    }

    /// **A client's paths come back with it, and a visit closed at the start
    /// is compared**: on 2026-12-19 two Google Cloud clients of two actors
    /// walked 97 % of one list within 26 s, and the 03:52Z deploy closed both
    /// visits before either was compared. Each client's paths of every visit
    /// of the day are held by its first seed, in order and once each; every
    /// visit left open is named, after the members and merges.
    #[test]
    fn a_clients_paths_come_back_and_a_visit_closed_at_start_is_compared() {
        let log = lines(&[
            r#"{"line":"open","visit":"34.96.52.10@1000","actor":"actor-f1","client":"34.96.52.10","asn":396982,"ja4h":"h1","agent":"k","ts":1000}"#,
            r#"{"line":"hit","visit":"34.96.52.10@1000","path":"/.env","how":"refused","ts":1000}"#,
            r#"{"line":"hit","visit":"34.96.52.10@1000","path":"/config.js","how":"refused","ts":1100}"#,
            r#"{"line":"hit","visit":"34.96.52.10@1000","path":"/.env","how":"refused","ts":1200}"#,
            r#"{"line":"close","visit":"34.96.52.10@1000","actor":"actor-f1","ts":1500}"#,
            r#"{"line":"open","visit":"34.34.246.230@2000","actor":"actor-a1","client":"34.34.246.230","asn":396982,"ja4h":"h2","agent":"k","ts":2000}"#,
            r#"{"line":"hit","visit":"34.34.246.230@2000","path":"/.env","how":"refused","ts":2100}"#,
            r#"{"line":"open","visit":"34.96.52.10@3000","actor":"actor-f1","client":"34.96.52.10","asn":396982,"ja4h":"h1","agent":"k","ts":3000}"#,
            r#"{"line":"hit","visit":"34.96.52.10@3000","path":"/lib/auth.js","how":"refused","ts":3100}"#,
            r#"{"line":"hit","visit":"34.34.246.230@2000","path":"/env.js","how":"refused","ts":3200}"#,
            r#"{"line":"hit","visit":"34.34.246.230@2000","path":"/after","how":"refused","ts":9000}"#,
        ]);
        let back = read_back(|| log.iter().cloned(), 8_000);
        let sig = |client: &str, ja4h: &str| Signature {
            block: block_of(client.parse().unwrap()),
            asn: 396982,
            ja4h: ja4h.into(),
            agent: "k".into(),
        };
        let paths = |ps: &[&str]| ps.iter().map(|p| p.to_string()).collect::<Vec<_>>();
        assert_eq!(
            back.seeds,
            [
                Seed::Member {
                    client: "34.96.52.10".parse().unwrap(),
                    actor: "actor-f1".into(),
                    sig: sig("34.96.52.10", "h1"),
                    age: Duration::from_millis(7_000),
                    paths: paths(&["/.env", "/config.js", "/lib/auth.js"]),
                },
                Seed::Member {
                    client: "34.34.246.230".parse().unwrap(),
                    actor: "actor-a1".into(),
                    sig: sig("34.34.246.230", "h2"),
                    age: Duration::from_millis(6_000),
                    paths: paths(&["/.env", "/env.js"]),
                },
                Seed::Member {
                    client: "34.96.52.10".parse().unwrap(),
                    actor: "actor-f1".into(),
                    sig: sig("34.96.52.10", "h1"),
                    age: Duration::from_millis(5_000),
                    paths: vec![],
                },
                Seed::Closed {
                    client: "34.34.246.230".parse().unwrap(),
                },
                Seed::Closed {
                    client: "34.96.52.10".parse().unwrap(),
                },
            ]
        );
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
        assert_eq!(recover(dir.path(), 10_000).0, 1);
    }
}
