//! A set from its declaration to the trial that waited for it: `receive` and
//! `waiting` over folders of a test's own, and `keep send` through a gateway in
//! this process.

use std::collections::BTreeMap;
use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cluster::card;
use cluster::dial::Connect;
use cluster::gateway::{Hub, KEEP};
use cluster::handshake::GroupKey;
use cluster::member::{AppMember, Identity, FROM_MEMBER};
use cluster::pipe::memory::{pair, MemoryRx, MemoryTx};
use cluster::reserve::Reservation;
use cluster::upgrade::artifacts::Probe;
use cluster::upgrade::sum::{hex, sha256};
use cluster::version::info::{BuildInfo, Opens};
use cluster::version::this_build;
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::client::conn::http1;
use hyper::Request;
use hyper_util::rt::TokioIo;
use tokio::io::duplex;
use tokio::time::sleep;
use web::cluster::{streams, Gateway};

use super::digest::READ_FOR;
use super::manifest::{still_fits, MANIFEST};
use super::receive::{declare, part_of, piece_of};
use super::send::link::{Failed, Link};
use super::send::{send, Sent};
use super::waiting::{self, take_up, Waiting};
use super::{Declared, Lacking, SetFile, Told, SET};
use crate::board::BOARD;
use crate::companions::{CompanionCfg, CompanionsCfg};
use crate::presence::capacity;
use crate::remote::{self, trial_job};
use crate::scratch::scratch;
use crate::{Answer, Req, Slot};

pub const COMMIT: &str = "22e9ecf8d1f0c4b7e9a3552f6c1d8e0b9a7f6e5d";

/// A client and a folder of packed files, installed under `dir`.
pub fn cfg(dir: &Path) -> CompanionsCfg {
    CompanionsCfg {
        sets: dir.join("sets"),
        files: vec![
            CompanionCfg {
                from: "client.exe".into(),
                to: dir.join("stable/client.exe"),
                required: true,
            },
            CompanionCfg {
                from: "packed".into(),
                to: dir.join("live/packed"),
                required: false,
            },
        ],
    }
}

fn write(path: PathBuf, bytes: &[u8]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

fn file(path: &str, bytes: &[u8]) -> SetFile {
    SetFile {
        path: path.into(),
        size: bytes.len() as u64,
        sha256: hex(&sha256(bytes)),
    }
}

fn of(files: &[(&str, &[u8])]) -> Declared {
    Declared {
        service: "game".into(),
        commit: COMMIT.into(),
        files: files.iter().map(|(path, bytes)| file(path, bytes)).collect(),
        plan: false,
    }
}

fn told(cfg: &CompanionsCfg, declared: &Declared) -> Told {
    declare(cfg, declared, Instant::now() + READ_FOR).unwrap()
}

fn refused(cfg: &CompanionsCfg, declared: &Declared) -> (u16, String) {
    let refusal = declare(cfg, declared, Instant::now() + READ_FOR).unwrap_err();
    (refusal.status, refusal.why)
}

/// The bytes arrive as a request would bring them, from where the piece ends.
fn arrive(cfg: &CompanionsCfg, whole: &[u8], bytes: &[u8]) {
    write(
        piece_of(&part_of(&cfg.sets, COMMIT), &hex(&sha256(whole))),
        bytes,
    );
}

fn lacks(files: &[(&str, &[u8], u64)], dropped: &[&str]) -> Told {
    Told::Lacks {
        files: files
            .iter()
            .map(|(path, bytes, held)| Lacking {
                path: path.to_string(),
                size: bytes.len() as u64,
                sha256: hex(&sha256(bytes)),
                held: *held,
            })
            .collect(),
        dropped: dropped.iter().map(|d| d.to_string()).collect(),
    }
}

const WHOLE: Told = Told::Whole { waited: None };

/// **A set is not there until every byte of it is**, and then it is there
/// whole: what is installed already is not asked for, a file is gone on from
/// where it ends, and no folder of the set's name stands before the end.
#[test]
fn a_set_is_whole_or_not_there() {
    let dir = scratch("set");
    let cfg = cfg(&dir);
    write(dir.join("live/packed/same.folder"), b"same");
    write(dir.join("live/packed/new.folder"), b"old");
    let declared = of(&[
        ("client.exe", b"client"),
        ("packed/new.folder", b"new"),
        ("packed/same.folder", b"same"),
    ]);
    let set = cfg.sets.join(COMMIT);

    let plan = Declared {
        plan: true,
        ..declared.clone()
    };
    let all = lacks(
        &[("client.exe", b"client", 0), ("packed/new.folder", b"new", 0)],
        &[],
    );
    assert_eq!(told(&cfg, &plan), all);
    assert!(!cfg.sets.exists(), "a plan changes nothing");

    assert_eq!(told(&cfg, &declared), all);
    arrive(&cfg, b"client", b"cli");
    arrive(&cfg, b"new", b"new");
    assert_eq!(
        told(&cfg, &declared),
        lacks(&[("client.exe", b"client", 3)], &[])
    );
    assert!(!set.exists());
    arrive(&cfg, b"client", b"client");
    assert_eq!(told(&cfg, &declared), WHOLE);

    assert_eq!(fs::read(set.join("client.exe")).unwrap(), b"client");
    assert_eq!(fs::read(set.join("packed/new.folder")).unwrap(), b"new");
    assert!(!set.join("packed/same.folder").exists());
    assert!(!part_of(&cfg.sets, COMMIT).exists());
    assert_eq!(still_fits(&cfg, "22e9ecf8d"), Ok(()));
    let _ = fs::remove_dir_all(&dir);
}

/// **Bytes that are not the declared ones never make a set**: the piece is let
/// go and asked for anew.
#[test]
fn a_file_that_arrived_wrong_is_dropped() {
    let dir = scratch("set");
    let cfg = cfg(&dir);
    let declared = of(&[("client.exe", b"client")]);
    told(&cfg, &declared);
    for wrong in [&b"cliemt"[..], b"client and more"] {
        arrive(&cfg, b"client", wrong);
        assert_eq!(
            told(&cfg, &declared),
            lacks(&[("client.exe", b"client", 0)], &["client.exe"])
        );
        assert!(!cfg.sets.join(COMMIT).exists());
        assert_eq!(
            told(&cfg, &declared),
            lacks(&[("client.exe", b"client", 0)], &[])
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

/// **A commit's set is never replaced by another**: the same bytes are whole
/// already, any others are refused, and the one in place is untouched.
#[test]
fn a_set_that_is_there_takes_the_same_bytes_only() {
    let dir = scratch("set");
    let cfg = cfg(&dir);
    let declared = of(&[("client.exe", b"client"), ("packed/a", b"a")]);
    told(&cfg, &declared);
    arrive(&cfg, b"client", b"client");
    arrive(&cfg, b"a", b"a");
    assert_eq!(told(&cfg, &declared), WHOLE);
    assert_eq!(told(&cfg, &declared), WHOLE);
    for other in [
        of(&[("client.exe", b"cliemt"), ("packed/a", b"a")]),
        of(&[("client.exe", b"client")]),
        of(&[
            ("client.exe", b"client"),
            ("packed/a", b"a"),
            ("packed/b", b"b"),
        ]),
    ] {
        let (status, why) = refused(&cfg, &other);
        assert_eq!(status, 409, "{why}");
    }
    let set = cfg.sets.join(COMMIT);
    assert_eq!(fs::read(set.join("client.exe")).unwrap(), b"client");
    let _ = fs::remove_dir_all(&dir);
}

/// A set laid by hand is one only when it is the declared one, and then it has
/// its manifest like any other.
#[test]
fn a_set_laid_by_hand_is_compared() {
    let dir = scratch("set");
    let cfg = cfg(&dir);
    let set = cfg.sets.join("22e9ecf8d");
    write(set.join("client.exe"), b"client");
    write(set.join("packed/a"), b"a");
    let (status, why) = refused(&cfg, &of(&[("client.exe", b"client")]));
    assert_eq!(status, 409);
    assert!(why.contains("packed/a, which is not declared"), "{why}");
    let more = of(&[
        ("client.exe", b"client"),
        ("packed/a", b"a"),
        ("packed/b", b"b"),
    ]);
    assert_eq!(refused(&cfg, &more).0, 409);
    assert!(!set.join(MANIFEST).exists());
    let same = of(&[("client.exe", b"client"), ("packed/a", b"a")]);
    assert_eq!(told(&cfg, &same), WHOLE);
    assert!(set.join(MANIFEST).is_file());
    let _ = fs::remove_dir_all(&dir);
}

/// **A folder left out must still be the declared one at the trial**: once
/// another set has gone in over it the set does not fit, and sending it again
/// brings what is lacking.
#[test]
fn a_file_left_out_is_checked_at_the_trial() {
    let dir = scratch("set");
    let cfg = cfg(&dir);
    let live = dir.join("live/packed/a");
    write(live.clone(), b"a");
    let declared = of(&[("client.exe", b"client"), ("packed/a", b"a")]);
    told(&cfg, &declared);
    arrive(&cfg, b"client", b"client");
    assert_eq!(told(&cfg, &declared), WHOLE);
    write(live.clone(), b"b");
    let why = still_fits(&cfg, COMMIT).unwrap_err();
    assert!(why.starts_with("packed/a of commit"), "{why}");
    assert_eq!(told(&cfg, &declared), lacks(&[("packed/a", b"a", 0)], &[]));
    arrive(&cfg, b"a", b"a");
    assert_eq!(told(&cfg, &declared), WHOLE);
    assert_eq!(still_fits(&cfg, COMMIT), Ok(()));
    let _ = fs::remove_dir_all(&dir);
}

/// Two files of the same bytes come over once and are both in the set.
#[test]
fn the_same_bytes_are_sent_once() {
    let dir = scratch("set");
    let cfg = cfg(&dir);
    let declared = of(&[
        ("client.exe", b"client"),
        ("packed/a", b"x"),
        ("packed/b", b"x"),
    ]);
    assert_eq!(
        told(&cfg, &declared),
        lacks(&[("client.exe", b"client", 0), ("packed/a", b"x", 0)], &[])
    );
    arrive(&cfg, b"client", b"client");
    arrive(&cfg, b"x", b"x");
    assert_eq!(told(&cfg, &declared), WHOLE);
    for name in ["packed/a", "packed/b"] {
        assert_eq!(fs::read(cfg.sets.join(COMMIT).join(name)).unwrap(), b"x");
    }
    let _ = fs::remove_dir_all(&dir);
}

/// What it has not had time to read, keep says, and goes on from when asked
/// again.
#[test]
fn a_declaration_answers_within_its_time() {
    let dir = scratch("set");
    let cfg = cfg(&dir);
    write(dir.join("live/packed/a"), b"a");
    let declared = of(&[("client.exe", b"client"), ("packed/a", b"a")]);
    let past = Instant::now();
    assert_eq!(
        declare(&cfg, &declared, past),
        Ok(Told::Reading { read: 1, of: 2 })
    );
    told(&cfg, &declared);
    assert_eq!(
        declare(&cfg, &declared, past),
        Ok(lacks(&[("client.exe", b"client", 0)], &[]))
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Answers as a binary of one commit.
struct Of(&'static str);

impl Probe for Of {
    fn build_info(&self, _: &Path) -> Option<BuildInfo> {
        Some(BuildInfo {
            kind: "game".into(),
            count: 1,
            hash: self.0.into(),
            local: String::new(),
            platform: String::new(),
            opens: Opens::default(),
        })
    }
}

/// The service `game` under `dir`, and what its supervisor is asked.
fn slot(dir: &Path, name: &str) -> (Slot, Receiver<Req>) {
    let (tx, rx) = mpsc::channel();
    let slot = Slot {
        name: name.into(),
        file: "server.exe".into(),
        stable: dir.join("stable/server.exe"),
        tx,
        status: None,
        reservation: Arc::new(Reservation::default()),
        trial_log: dir.join("trial.log"),
        companions: Some(cfg(dir)),
        copy_first: None,
        waiting: dir.join("game.waiting.json"),
    };
    (slot, rx)
}

/// **The order of the two does not matter**: a deploy refused for want of its
/// set is written down, and its trial starts, under its own name, once the set
/// is whole — and only then, and once.
#[test]
fn a_deploy_refused_for_its_set_starts_once_it_is_here() {
    let dir = scratch("set");
    let (slot, rx) = slot(&dir, "waits-for-its-set");
    let slots = [slot.clone()];
    let cfg = cfg(&dir);
    let server = Of("22e9ecf8d");
    let artifact = dir.join("stage/server.exe");
    write(artifact.clone(), b"server");
    let ask = serde_json::json!({
        "service": slot.name, "artifact": artifact, "deploy": "ab:7"
    });
    let (status, body) = trial_job(ask.to_string().as_bytes(), &slots, &server);
    assert_eq!(status, 409, "{body}");
    assert!(body.to_string().contains("once that set has been sent"));
    assert_eq!(
        waiting::read(&slot.waiting),
        Some(Waiting {
            artifact: artifact.clone(),
            commit: "22e9ecf8d".into(),
            deploy: Some("ab:7".into())
        })
    );
    assert!(!take_up(&slot, &slots, &server), "no set");

    // A set by hand, as far as it got, is not taken for a whole one.
    write(cfg.sets.join(COMMIT).join("client.exe"), b"cli");
    assert!(!take_up(&slot, &slots, &server), "no manifest");
    fs::remove_dir_all(cfg.sets.join(COMMIT)).unwrap();

    let declared = of(&[("client.exe", b"client")]);
    told(&cfg, &declared);
    arrive(&cfg, b"client", b"client");
    assert!(!take_up(&slot, &slots, &server), "not whole");
    assert_eq!(told(&cfg, &declared), WHOLE);

    BOARD.begin(&slot.name, "other.exe", None).unwrap();
    assert!(!take_up(&slot, &slots, &server), "another trial runs");
    BOARD.end(&slot.name, true, "proven");

    assert!(take_up(&slot, &slots, &server));
    let asked = rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let Req::Switch {
        path,
        companions,
        reply,
        ..
    } = asked
    else {
        panic!("not a trial");
    };
    assert_eq!(path, artifact);
    assert_eq!(companions.len(), 1);
    assert_eq!(
        BOARD.trials(&slot.name).running.unwrap().deploy.as_deref(),
        Some("ab:7")
    );
    assert_eq!(waiting::read(&slot.waiting), None);
    let proven = Answer {
        status: 200,
        reason: "OK",
        body: "proven".into(),
    };
    reply.send(proven).map_err(|_| ()).unwrap();
    assert!(!take_up(&slot, &slots, &server), "once");
    let _ = fs::remove_dir_all(&dir);
}

/// **An older build never goes in over a newer one**: with another commit's
/// binary staged in its place, the deploy waits no more.
#[test]
fn a_deploy_whose_binary_was_replaced_waits_no_more() {
    let dir = scratch("set");
    let (slot, rx) = slot(&dir, "replaced");
    let slots = [slot.clone()];
    let waiting = Waiting {
        artifact: dir.join("stage/server.exe"),
        commit: "22e9ecf8d".into(),
        deploy: None,
    };
    waiting::write(&slot.waiting, &waiting).unwrap();
    let declared = of(&[("client.exe", b"client")]);
    told(&cfg(&dir), &declared);
    arrive(&cfg(&dir), b"client", b"client");
    assert_eq!(told(&cfg(&dir), &declared), WHOLE);
    assert!(!take_up(&slot, &slots, &Of("4be2fbd5e")));
    assert_eq!(waiting::read(&slot.waiting), None);
    assert!(rx.try_recv().is_err());
    let _ = fs::remove_dir_all(&dir);
}

/// **Only what the gateway says a member sent is taken**: a set from anyone
/// else, declared or its bytes, is refused before it is looked at.
#[tokio::test(flavor = "multi_thread")]
async fn a_set_is_taken_from_a_member_alone() {
    let dir = scratch("set");
    let (slot, _rx) = slot(&dir, "game");
    let slots = Arc::new(vec![slot]);
    let declared = of(&[("client.exe", b"client")]);
    let sum = hex(&sha256(b"client"));
    let piece = format!("{SET}/game/{COMMIT}/{sum}/0");
    let json = serde_json::to_vec(&declared).unwrap();
    let mut came = Vec::new();
    for member in [false, true] {
        for (method, path, body) in [
            ("POST", SET, json.clone()),
            ("PUT", piece.as_str(), b"client".to_vec()),
        ] {
            let (here, there) = duplex(1 << 20);
            remote::serve(there, slots.clone());
            let (mut sender, connection) = http1::handshake(TokioIo::new(here)).await.unwrap();
            tokio::spawn(connection);
            let mut req = Request::builder().method(method).uri(path);
            if member {
                req = req.header(FROM_MEMBER, "00000000000000aa");
            }
            let req = req.body(Full::new(Bytes::from(body))).unwrap();
            let res = sender.send_request(req).await.unwrap();
            came.push(res.status().as_u16());
            let _ = res.into_body().collect().await;
        }
        assert_eq!(dir.join("sets").exists(), member);
    }
    assert_eq!(came, [403, 403, 200, 200]);
    let _ = fs::remove_dir_all(&dir);
}

fn key(byte: u8) -> GroupKey {
    GroupKey::from_bytes([byte; 32])
}

/// A member's way to the gateway in this process.
struct ToGateway(Arc<Gateway>);

impl Connect for ToGateway {
    type Tx = MemoryTx;
    type Rx = MemoryRx;
    async fn connect(&mut self) -> Result<(MemoryTx, MemoryRx), String> {
        let (m, g) = pair(8 << 20);
        let gateway = self.0.clone();
        let ip = IpAddr::from([10, 0, 0, 9]);
        tokio::spawn(async move {
            let hub = gateway.hub.clone();
            hub.serve(KEEP, ip, g.tx, g.rx, move |s| {
                streams::serve(&gateway, ip, s)
            })
            .await;
        });
        Ok((m.tx, m.rx))
    }
}

/// A gateway with the keep of machine `box`, which runs `slot`.
async fn gateway_with_keep(slot: Slot) -> (Arc<Gateway>, Arc<AppMember>) {
    let gateway = Gateway::with_hub(Hub::new(key(3), "gw"));
    let keep = AppMember::new(
        Identity {
            app: KEEP.into(),
            node: 0xb0,
            host: "box".into(),
            card: card::this(),
            build: this_build(),
            model: None,
            repos: Vec::new(),
            leaseholder: true,
        },
        key(3),
        vec!["https://gw".into()],
        remote::table(),
        Box::new(capacity),
        None,
        Instant::now(),
    );
    let slots = Arc::new(vec![slot]);
    let (run, to) = (keep.clone(), ToGateway(gateway.clone()));
    tokio::spawn(async move {
        run.run(0, to, move |conn| remote::serve(conn, Arc::clone(&slots)))
            .await
    });
    let deadline = Instant::now() + Duration::from_secs(20);
    while !gateway.hub.member(KEEP, 0xb0).is_some_and(|m| m.ready()) {
        assert!(Instant::now() < deadline, "the keep was not admitted");
        sleep(Duration::from_millis(20)).await;
    }
    (gateway, keep)
}

/// `len` bytes that do not repeat within a piece.
fn bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    let mut out = Vec::with_capacity(len + 8);
    while out.len() < len {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.truncate(len);
    out
}

fn link(gateway: &Arc<Gateway>, key: GroupKey) -> Link {
    Link::join(key, "https://gw".into(), "BOX", ToGateway(gateway.clone()))
}

/// **A set sent through a gateway arrives whole over connections that break**:
/// the keep's socket is cut in the middle of a piece, and the sending goes on
/// from what had arrived.
#[tokio::test(flavor = "multi_thread")]
async fn a_set_is_sent_through_a_gateway_over_a_broken_connection() {
    let dir = scratch("set");
    let (slot, _rx) = slot(&dir, "game");
    let client = bytes((96 << 20) + 5, 1);
    let folder = bytes(3 << 20, 2);
    write(dir.join("built/client.exe"), &client);
    write(dir.join("built/a.folder"), &folder);
    write(dir.join("live/packed/same.folder"), b"same");
    let declared = of(&[
        ("client.exe", &client),
        ("packed/a.folder", &folder),
        ("packed/same.folder", b"same"),
    ]);
    let sources = BTreeMap::from([
        (hex(&sha256(&client)), dir.join("built/client.exe")),
        (hex(&sha256(&folder)), dir.join("built/a.folder")),
    ]);
    let (gateway, keep) = gateway_with_keep(slot).await;
    let link = link(&gateway, key(3));

    let piece = piece_of(&part_of(&dir.join("sets"), COMMIT), &hex(&sha256(&client)));
    let cut = tokio::spawn(async move {
        loop {
            let held = fs::metadata(&piece).map_or(0, |m| m.len());
            if held > 8 << 20 {
                keep.close_all("cut");
                return held;
            }
            sleep(Duration::from_millis(1)).await;
        }
    });
    let sent = send(&link, &declared, &sources).await.unwrap();
    assert_eq!(sent, Sent::Whole(None));
    let held = cut.await.unwrap();
    assert!(held < client.len() as u64, "cut at {held}, past the end");

    let set = dir.join("sets").join(COMMIT);
    assert!(fs::read(set.join("client.exe")).unwrap() == client);
    assert!(fs::read(set.join("packed/a.folder")).unwrap() == folder);
    assert!(!set.join("packed/same.folder").exists());
    link.leave();
    let _ = fs::remove_dir_all(&dir);
}

/// **Without the group key nothing is sent**: the cluster admits no such
/// member, and the keep hears nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_sender_without_the_group_key_is_not_admitted() {
    let dir = scratch("set");
    let (slot, _rx) = slot(&dir, "game");
    let (gateway, _keep) = gateway_with_keep(slot).await;
    let link = link(&gateway, key(4));
    let failed = link.declare(&of(&[("client.exe", b"client")])).await;
    assert_eq!(
        failed,
        Err(Failed::Broken(
            "the cluster has not admitted this command".into()
        ))
    );
    assert!(!dir.join("sets").exists());
    let _ = fs::remove_dir_all(&dir);
}

/// How fast a client's size goes through the gateway in this process, its disk
/// and its digests included. A measurement, run by name:
/// `cargo test -p keep a_clients_size -- --ignored --nocapture`.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "a measurement of 300 MB"]
async fn a_clients_size_through_a_gateway() {
    let dir = scratch("set");
    let (slot, _rx) = slot(&dir, "game");
    let client = bytes(300 << 20, 7);
    write(dir.join("client.exe"), &client);
    let declared = of(&[("client.exe", &client)]);
    let sources = BTreeMap::from([(hex(&sha256(&client)), dir.join("client.exe"))]);
    let (gateway, _keep) = gateway_with_keep(slot).await;
    let link = link(&gateway, key(3));
    let started = Instant::now();
    let sent = send(&link, &declared, &sources).await.unwrap();
    assert_eq!(sent, Sent::Whole(None));
    let secs = started.elapsed().as_secs_f64();
    println!("{} MB in {secs:.2} s", client.len() >> 20);
    let _ = fs::remove_dir_all(&dir);
}
