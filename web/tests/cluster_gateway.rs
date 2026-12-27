//! The gateway with members, over real sockets (`docs/replicated_substrate.md`
//! §5, §14.1): members dial `/v1/cluster/zend` over a real WebSocket and serve
//! an axum router on the streams the gateway opens; a plain daemon stands in as
//! the route's configured upstream. The modes, dispatch, UI-pinning, claims,
//! aggregate and socket-drop tables run here.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::ws::{Message as WsMessage, WebSocketUpgrade};
use axum::extract::{ConnectInfo, Path as UrlPath};
use axum::http::{HeaderMap, Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::Router;
use cluster::dial::Connect;
use cluster::dispatch::{Dispatch, KeySource, Merge, Route, RouteTable};
use cluster::frame::{BuildId, Capacity, MemberState, ModelId};
use cluster::gateway::Hub;
use cluster::handshake::GroupKey;
use cluster::machines::MachineTable;
use cluster::member::{AppMember, Check, Identity, Link};
use cluster::pipe::socket::{split, SocketRx, SocketTx};
use cluster::pipe::tungstenite::Tungstenite;
use cluster::pipe::Heard;
use cluster::session::VirtualConn;
use futures_util::{SinkExt, StreamExt};
use http_body_util::BodyExt;
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tokio::net::TcpStream;
use tokio::time::sleep;
use tokio_tungstenite::tungstenite::Message as TMessage;
use tokio_tungstenite::{connect_async, MaybeTlsStream, WebSocketStream};
use tower::Service;
use web::auth::{Person, Principal, Role, Roles};
use web::cluster::bearer_key::BearerKey;
use web::cluster::ops_key::OpsKey;
use web::cluster::service_key::ServiceKey;
use web::cluster::{ClusterPeer, Gateway};
use web::config::{ServiceKeyConfig, ServiceTopics};
use web::{Builder, Config};

fn key() -> GroupKey {
    GroupKey::from_bytes([5; 32])
}

async fn spawn(router: Router) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
        .unwrap();
    });
    addr
}

fn header(h: &HeaderMap, name: &str) -> String {
    h.get(name)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string()
}

/// The configured upstream: says it answered, and what hop mark it saw.
fn dumb_daemon() -> Router {
    Router::new().fallback(|headers: HeaderMap| async move {
        axum::Json(json!({"by": "dumb", "hop": header(&headers, "x-tokera-hop")}))
    })
}

/// What every member declares.
fn table() -> RouteTable {
    RouteTable::new(vec![
        Route::new(&[], "/v1/where", Dispatch::Best),
        Route::new(&[], "/v1/conversations/:id", Dispatch::sticky_path("id")),
        Route::new(
            &["POST"],
            "/v1/chat/completions",
            Dispatch::Sticky(vec![
                KeySource::Header("x-tokera-conversation".into()),
                KeySource::Body("conv_id".into()),
            ]),
        ),
        Route::new(&[], "/v1/status", Dispatch::Aggregate(Merge::Envelope)),
        Route::new(&[], "/v1/hang", Dispatch::Best),
        Route::new(&[], "/v1/held", Dispatch::Best),
        Route::new(&[], "/v1/stream", Dispatch::Best),
        Route::new(&[], "/ws/echo", Dispatch::Best),
        Route::new(&[], "/ws/logs", Dispatch::Aggregate(Merge::Lines)),
    ])
    .unwrap()
}

/// A member's own router: what a daemon would serve, reduced to what the
/// tables need.
fn member_api(node: u64, app: Arc<AppMember>) -> Router {
    let me = format!("member-{node}");
    let who = me.clone();
    let page = me.clone();
    let status = me.clone();
    let line = me.clone();
    Router::new()
        .route(
            "/v1/where",
            get(move |headers: HeaderMap| async move {
                axum::Json(json!({
                    "by": who,
                    "hop": header(&headers, "x-tokera-hop"),
                    "cookie": header(&headers, "cookie"),
                    "email": header(&headers, "x-tokera-email"),
                    "from_member": header(&headers, "x-tokera-from-member"),
                }))
            }),
        )
        .route(
            "/v1/conversations/:id",
            get(move |UrlPath(id): UrlPath<String>| async move {
                match app.claim(id.as_bytes()) {
                    Check::Held(holder) => (
                        StatusCode::CONFLICT,
                        [("x-tokera-holder", format!("{holder:016x}"))],
                        "held elsewhere",
                    )
                        .into_response(),
                    _ => format!("{me} serves {id}").into_response(),
                }
            }),
        )
        .route(
            "/v1/status",
            get(move || async move {
                if node == 9 {
                    sleep(Duration::from_secs(30)).await;
                }
                axum::Json(json!({"state": "ready", "by": status}))
            }),
        )
        .route(
            "/v1/hang",
            get(|| async {
                sleep(Duration::from_secs(600)).await;
                "never"
            }),
        )
        // A key whose holder this member knows of and the gateway does not.
        .route(
            "/v1/held",
            get(|| async {
                (
                    StatusCode::CONFLICT,
                    [("x-tokera-holder", "00000000000000aa")],
                    "held elsewhere",
                )
            }),
        )
        .route(
            "/v1/stream",
            get(|| async {
                let first =
                    futures_util::stream::once(async { Ok::<_, Infallible>("first chunk") });
                let rest = futures_util::stream::once(async {
                    sleep(Duration::from_secs(600)).await;
                    Ok::<_, Infallible>("never")
                });
                Body::from_stream(first.chain(rest))
            }),
        )
        .route(
            "/ws/echo",
            get(|ws: WebSocketUpgrade| async move {
                ws.on_upgrade(|mut socket| async move {
                    while let Some(Ok(m)) = socket.recv().await {
                        if socket.send(m).await.is_err() {
                            return;
                        }
                    }
                })
            }),
        )
        .route(
            "/ws/logs",
            get(move |ws: WebSocketUpgrade| async move {
                ws.on_upgrade(move |mut socket| async move {
                    let text = json!({"msg": "hello", "from": line}).to_string();
                    let _ = socket.send(WsMessage::Text(text)).await;
                    while socket.recv().await.is_some() {}
                })
            }),
        )
        .fallback(move || async move { format!("<p>page from {page}</p>") })
}

/// Serve `router` on a stream the gateway opened, as a member's host does.
fn serve_stream(conn: VirtualConn, router: Router) {
    tokio::spawn(async move {
        let svc = service_fn(move |req: Request<Incoming>| {
            let mut router = router.clone();
            async move {
                let mut req = req.map(Body::new);
                req.extensions_mut().insert(ClusterPeer { cluster: 0 });
                router.call(req).await
            }
        });
        let _ = hyper::server::conn::http1::Builder::new()
            .serve_connection(TokioIo::new(conn), svc)
            .with_upgrades()
            .await;
    });
}

type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct Dial(String);

impl Connect for Dial {
    type Tx = SocketTx;
    type Rx = SocketRx<Ws, Tungstenite>;
    async fn connect(&mut self) -> Result<(SocketTx, SocketRx<Ws, Tungstenite>), String> {
        let (ws, _) = connect_async(self.0.as_str())
            .await
            .map_err(|e| e.to_string())?;
        Ok(split::<Tungstenite, _, _>(ws, Heard::new()))
    }
}

struct Member {
    app: Arc<AppMember>,
    task: tokio::task::JoinHandle<()>,
}

impl Member {
    fn leave(&self) {
        self.app.close_all("test");
        self.task.abort();
    }
}

fn member(gateway: SocketAddr, node: u64, power: u32) -> Member {
    joined(gateway, node, power, true)
}

/// A member that reports `Ready` when `ready`, and `Loading` otherwise.
fn joined(gateway: SocketAddr, node: u64, power: u32, ready: bool) -> Member {
    let ready = Arc::new(AtomicBool::new(ready));
    let app = AppMember::new(
        Identity {
            app: "zend".into(),
            node,
            host: format!("m{node}"),
            card: node,
            build: BuildId {
                count: 7,
                hash: "h7".into(),
                local: String::new(),
            },
            model: Some(ModelId {
                arch: "Qwen4Exp".into(),
                weights: [1; 32],
                tokenizer: [2; 32],
                rope: "yarn".into(),
                describe: "Flash-Next".into(),
            }),
            repos: vec![],
            leaseholder: true,
        },
        key(),
        vec![format!("ws://{gateway}")],
        table(),
        Box::new(move || Capacity {
            state: if ready.load(Ordering::SeqCst) {
                MemberState::Ready
            } else {
                MemberState::Loading
            },
            power,
            idle: true,
            slots_free: 2,
            decodes: 0,
            prefill_backlog: 0,
            vram_free_mib: 1000,
            cores: 8,
            ..Capacity::default()
        }),
        None,
        Instant::now(),
    );
    let router = member_api(node, app.clone());
    let url = format!("ws://{gateway}/v1/cluster/zend");
    let task = tokio::spawn({
        let app = app.clone();
        async move {
            app.run(0, Dial(url), move |conn| serve_stream(conn, router.clone()))
                .await;
        }
    });
    Member { app, task }
}

fn content_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

async fn gateway(dumb: SocketAddr) -> (SocketAddr, Arc<Hub>) {
    gateway_keyed(dumb, None, None).await
}

/// The admin the tests' ops key acts as, the one admin their role table names.
const OPS_ADMIN: &str = "op@tokera.test";

/// [`gateway`], with its status key and its ops key — the latter acting as
/// [`OPS_ADMIN`], whom the role table makes an admin.
async fn gateway_keyed(
    dumb: SocketAddr,
    status_key: Option<BearerKey>,
    ops_key: Option<BearerKey>,
) -> (SocketAddr, Arc<Hub>) {
    let yaml = format!(
        r#"
cluster: {{group_key_file: "secrets/group.key", machines_file: "../host/machines.yaml"}}
sites:
  - name: zend
    hosts: ["code.test"]
    default: true
    api:
      - {{prefix: /, upstream: "http://{dumb}", cluster: zend}}
      - {{prefix: /plain, upstream: "http://{dumb}"}}
"#
    );
    let mut cfg = Config::from_yaml(&yaml, content_dir()).unwrap();
    cfg.roles = Roles::new(vec![Person {
        who: Principal::Email(OPS_ADMIN.into()),
        role: Role::Admin,
    }])
    .unwrap();
    let hub = Hub::new(key(), "gw-test");
    // The tests' members run on `m1` to `m9`; `m2` ranks first and is filled
    // to two units before `m1` takes any (`docs/static_placement.md` §3.2),
    // and the rest follow by their number.
    let others: String = (3..=9)
        .map(|n| format!("m{n}:\n  conversations: {{rank: {n}, min: 8}}\n"))
        .collect();
    hub.set_machines(
        MachineTable::from_yaml(&format!(
            "m1:\n  conversations: {{rank: 2, min: 8}}\n\
             m2:\n  conversations: {{rank: 1, min: 2, max: 8}}\n{others}"
        ))
        .unwrap(),
    );
    let ops_key = ops_key.map(|k| OpsKey::new(k, OPS_ADMIN));
    let router = Builder::new(cfg)
        .cluster(Gateway::with_hub_and_keys(hub.clone(), status_key, ops_key))
        .router();
    (spawn(router).await, hub)
}

struct Got {
    status: u16,
    headers: HeaderMap,
    body: String,
}

impl Got {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or(Value::Null)
    }
}

async fn ask(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> Got {
    let stream = TcpStream::connect(addr).await.unwrap();
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .unwrap();
    tokio::spawn(conn);
    let mut req = Request::builder()
        .method(method)
        .uri(path)
        .header("host", "code.test");
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    let res = sender
        .send_request(req.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    let status = res.status().as_u16();
    let headers = res.headers().clone();
    let body =
        String::from_utf8_lossy(&res.into_body().collect().await.unwrap().to_bytes()).into_owned();
    Got {
        status,
        headers,
        body,
    }
}

async fn fetch(addr: SocketAddr, path: &str) -> Got {
    ask(addr, "GET", path, &[], "").await
}

fn both_ready(hub: &Hub) -> bool {
    let status = hub.status(0);
    status.members.iter().filter(|m| m.state == "ready").count() == 2
}

async fn until(what: &str, mut ok: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ok() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        sleep(Duration::from_millis(10)).await;
    }
}

/// **Modes** (§5.7): a route with `cluster:` and no ready member goes to its
/// configured URL, marked dumb; the first ready member switches it; the last
/// leaving reverts it; a route without `cluster:` never switches.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_mode_follows_the_ready_members() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, hub) = gateway(dumb).await;

    let r = fetch(gw, "/v1/where").await.json();
    assert_eq!(r, json!({"by": "dumb", "hop": "dumb"}));

    let m = member(gw, 1, 100);
    until("clustered", || hub.clustered("zend")).await;
    let r = fetch(gw, "/v1/where").await.json();
    assert_eq!(r["by"], "member-1");
    assert_eq!(r["hop"], "", "a member is never sent the dumb mark");
    assert_eq!(fetch(gw, "/plain/x").await.json()["by"], "dumb");

    m.leave();
    until("dumb again", || !hub.clustered("zend")).await;
    assert_eq!(fetch(gw, "/v1/where").await.json()["by"], "dumb");
}

/// **While every member is loading, the first of them to join answers**
/// (§5.7): not the configured upstream — usually one of those members — and
/// not each loading member in turn, but the one admitted first, so its loading
/// page and its own endpoints stand in for the app. Joined first is not the
/// lowest node: 5 joins before 1, and 5 answers. With no member admitted the
/// upstream serves again, and a route without `cluster:` always goes to it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn while_every_member_loads_the_first_to_join_answers() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, hub) = gateway(dumb).await;
    let first = joined(gw, 5, 100, false);
    until("the first admitted", || hub.admitted("zend")).await;
    let second = joined(gw, 1, 100, false);
    until("both admitted", || hub.status(0).members.len() == 2).await;
    assert!(!hub.clustered("zend"), "loading, so not clustered");

    for _ in 0..4 {
        assert_eq!(
            fetch(gw, "/v1/where").await.json()["by"],
            "member-5",
            "every request goes to the member that joined first"
        );
    }
    assert_eq!(fetch(gw, "/plain/x").await.json()["by"], "dumb");

    first.leave();
    second.leave();
    until("gone", || !hub.admitted("zend")).await;
    assert_eq!(
        fetch(gw, "/v1/where").await.json()["by"],
        "dumb",
        "no member admitted: the configured upstream serves"
    );
}

/// **Dispatch, claims and pinning** (§5.2–§5.4): `Best` takes the member the
/// machine table ranks first; a sticky key stays with the member that claimed it;
/// a body key is read from the buffered body; a page's UI requests stay on one
/// member through its cookie, which API requests ignore; the cookie and the
/// session token never reach a member; `x-tokera-node` is an admin's, and
/// `x-tokera-prefer-host` anyone's.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn requests_go_where_their_dispatch_says() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, hub) = gateway(dumb).await;
    let a = member(gw, 1, 100);
    let b = member(gw, 2, 300);
    until("both ready", || both_ready(&hub)).await;

    assert_eq!(fetch(gw, "/v1/where").await.json()["by"], "member-2");
    let prefer = [("x-tokera-prefer-host", "M1")];
    let preferred = ask(gw, "GET", "/v1/where", &prefer, "").await;
    assert_eq!(preferred.json()["by"], "member-1");

    // The first request for a conversation lands Best and is claimed there;
    // every later one follows the claim.
    let first = fetch(gw, "/v1/conversations/c-1").await;
    assert_eq!(first.body, "member-2 serves c-1");
    until("the claim reached the gateway", || {
        hub.status(0).claims.iter().any(|c| c.key == "c-1")
    })
    .await;
    for _ in 0..5 {
        assert_eq!(
            fetch(gw, "/v1/conversations/c-1").await.body,
            "member-2 serves c-1"
        );
    }
    // The other member, told of the claim, refuses it.
    assert_eq!(a.app.claim(b"c-1"), Check::Held(2));

    // UI requests: the first is pinned and the cookie set; the rest follow it.
    let page = fetch(gw, "/index.html").await;
    let cookie = header(&page.headers, "set-cookie");
    assert!(cookie.starts_with("tokera_ui_zend="), "{cookie}");
    let pair = cookie.split(';').next().unwrap().to_string();
    for path in ["/app.js", "/style.css", "/", "/index.html"] {
        let again = ask(gw, "GET", path, &[("cookie", &pair)], "").await;
        assert_eq!(again.body, page.body, "{path}");
        assert!(header(&again.headers, "set-cookie").is_empty());
    }
    // An API request ignores the pin, and no member sees a cookie.
    let api = ask(gw, "GET", "/v1/where", &[("cookie", &pair)], "")
        .await
        .json();
    assert_eq!(api["by"], "member-2");
    assert_eq!(api["cookie"], "");

    // Addressing one member is an admin's.
    let refused = ask(
        gw,
        "GET",
        "/v1/where",
        &[("x-tokera-node", "0000000000000001")],
        "",
    )
    .await;
    assert_eq!(refused.status, 403);
    a.leave();
    b.leave();
}

/// **A body key** is read from the buffered body — at most 8 MiB — and a header
/// key ahead of it wins without the body being read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_body_key_routes_by_the_buffered_body() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, hub) = gateway(dumb).await;
    let a = member(gw, 1, 100);
    let b = member(gw, 2, 300);
    until("both ready", || both_ready(&hub)).await;
    // The weaker member holds the conversation, so `Best` would go elsewhere.
    assert!(matches!(a.app.claim(b"c-body"), Check::Took(_)));
    until("the claim reached the gateway", || {
        hub.status(0).claims.iter().any(|c| c.key == "c-body")
    })
    .await;
    // The members' fallback answers any method with the page, naming itself.
    let by_body = ask(
        gw,
        "POST",
        "/v1/chat/completions",
        &[],
        r#"{"conv_id":"c-body"}"#,
    )
    .await;
    assert_eq!(by_body.body, "<p>page from member-1</p>");
    let fresh = ask(
        gw,
        "POST",
        "/v1/chat/completions",
        &[],
        r#"{"messages":[]}"#,
    )
    .await;
    assert_eq!(fresh.body, "<p>page from member-2</p>");
    let by_header = ask(
        gw,
        "POST",
        "/v1/chat/completions",
        &[("x-tokera-conversation", "c-body")],
        r#"{"conv_id":"another"}"#,
    )
    .await;
    assert_eq!(by_header.body, "<p>page from member-1</p>");
    let too_big = format!(r#"{{"conv_id":"c","pad":"{}"}}"#, "x".repeat(9 << 20));
    let r = ask(gw, "POST", "/v1/chat/completions", &[], &too_big).await;
    assert_eq!(r.status, 413);
    a.leave();
    b.leave();
}

/// **Aggregates** (§5.5): `/v1/status` answers an envelope of every ready
/// member, with the group block, marked `x-tokera-aggregate`; a member past
/// the 3 s deadline is listed as such and does not hold the answer up.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_aggregate_lists_every_member_and_marks_the_late() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, hub) = gateway(dumb).await;
    let _a = member(gw, 1, 100);
    let _slow = member(gw, 9, 100);
    until("both ready", || both_ready(&hub)).await;
    let t = Instant::now();
    let r = fetch(gw, "/v1/status").await;
    let took = t.elapsed();
    assert!(took < Duration::from_millis(3_800), "{took:?}");
    assert_eq!(header(&r.headers, "x-tokera-aggregate"), "1");
    let v = r.json();
    let members = v["members"].as_array().unwrap();
    assert_eq!(members.len(), 2);
    let fast = members
        .iter()
        .find(|m| m["node"] == "0000000000000001")
        .unwrap();
    assert_eq!(fast["status"], 200);
    assert_eq!(fast["body"]["by"], "member-1");
    assert_eq!(fast["host"], "m1");
    let slow = members
        .iter()
        .find(|m| m["node"] == "0000000000000009")
        .unwrap();
    assert_eq!(
        (slow["status"].clone(), slow["error"].clone()),
        (json!(504), json!("deadline"))
    );
    assert_eq!(v["group"]["members"], 2);
    assert_eq!(v["group"]["model_lock"], "Flash-Next");
    assert_eq!(v["group"]["floor"]["count"], 7);
}

/// **A merged socket** (§5.2 `/ws/logs`): one browser WebSocket carries every
/// member's lines, each tagged with its node.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_merged_socket_carries_every_members_lines() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, hub) = gateway(dumb).await;
    let _a = member(gw, 1, 100);
    let _b = member(gw, 2, 100);
    until("both ready", || both_ready(&hub)).await;
    let (mut ws, _) = connect_async(format!("ws://{gw}/ws/logs")).await.unwrap();
    let mut from = Vec::new();
    while from.len() < 2 {
        let TMessage::Text(t) = ws.next().await.unwrap().unwrap() else {
            continue;
        };
        let v: Value = serde_json::from_str(&t).unwrap();
        assert_eq!(v["msg"], "hello");
        // Each line is tagged with the member that sent it.
        let node = v["node"].as_str().unwrap().to_string();
        let n = u64::from_str_radix(&node, 16).unwrap();
        assert_eq!(v["from"], format!("member-{n}"));
        assert_eq!(v["host"], format!("m{n}"));
        from.push(node);
    }
    from.sort();
    assert_eq!(from, ["0000000000000001", "0000000000000002"]);
    let _ = ws.close(None).await;
}

/// **A dropped socket** (§5.6): an exchange with no response head yet gets a
/// `503`; a body in progress is aborted rather than ended; a tunnelled
/// WebSocket closes `1011`; nothing is replayed on another member.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dropped_socket_fails_what_rides_it() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, hub) = gateway(dumb).await;
    let m = member(gw, 1, 100);
    until("ready", || hub.clustered("zend")).await;

    // A response not yet begun.
    let hanging = tokio::spawn(fetch(gw, "/v1/hang"));
    // A body under way.
    let stream = TcpStream::connect(gw).await.unwrap();
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .unwrap();
    tokio::spawn(conn);
    let res = sender
        .send_request(
            Request::get("/v1/stream")
                .header("host", "code.test")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), 200);
    let mut body = res.into_body();
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert_eq!(&first[..], b"first chunk");
    // A tunnelled socket.
    let (mut ws, _) = connect_async(format!("ws://{gw}/ws/echo")).await.unwrap();
    ws.send(TMessage::Text("ping".into())).await.unwrap();
    assert_eq!(
        ws.next().await.unwrap().unwrap(),
        TMessage::Text("ping".into())
    );

    sleep(Duration::from_millis(100)).await;
    m.leave();

    let hung = hanging.await.unwrap();
    assert_eq!(hung.status, 503, "{}", hung.body);
    let rest = body.frame().await;
    assert!(
        matches!(rest, Some(Err(_))),
        "the body was ended, not aborted: {rest:?}"
    );
    match ws.next().await {
        Some(Ok(TMessage::Close(Some(frame)))) => assert_eq!(u16::from(frame.code), 1011),
        other => panic!("expected a 1011 close, got {other:?}"),
    }
    let failures = hub.status(0).traffic;
    assert!(failures.failed_before_head >= 1);
    assert!(failures.aborted_mid_body >= 1);
    assert!(failures.tunnels_closed >= 1);
}

/// Open `/v1/stream` through the gateway and read its first chunk; the body is
/// still streaming when this returns. Dropping the returned connection task
/// closes the client's socket.
async fn open_stream(gw: SocketAddr) -> (Incoming, tokio::task::JoinHandle<()>) {
    let stream = TcpStream::connect(gw).await.unwrap();
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .unwrap();
    let conn = tokio::spawn(async move {
        let _ = conn.await;
    });
    let res = sender
        .send_request(
            Request::get("/v1/stream")
                .header("host", "code.test")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), 200);
    let mut body = res.into_body();
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert_eq!(&first[..], b"first chunk");
    (body, conn)
}

fn in_flight(hub: &Hub, node: &str) -> u32 {
    hub.status(0)
        .members
        .iter()
        .find(|m| m.node == node)
        .map_or(0, |m| m.in_flight)
}

/// **`Best` fills the first-ranked member to its `min`, counting the requests
/// in flight** (`docs/static_placement.md` §3.2) from the pick until the
/// answer's last byte: two streams still answering on the member ranked first
/// fill it to its two, so the next request goes to the other; once the clients
/// go away the streams end, and the first-ranked member takes new work again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn best_fills_the_first_member_to_its_min() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, hub) = gateway(dumb).await;
    let a = member(gw, 1, 100);
    let b = member(gw, 2, 300);
    until("both ready", || both_ready(&hub)).await;
    const B: &str = "0000000000000002";

    assert_eq!(fetch(gw, "/v1/where").await.json()["by"], "member-2");
    let first = open_stream(gw).await;
    let second = open_stream(gw).await;
    assert_eq!(in_flight(&hub, B), 2, "both streams are still answering");
    assert_eq!(
        fetch(gw, "/v1/where").await.json()["by"],
        "member-1",
        "member 2 is at its min: member 1, below its own, takes it"
    );
    assert_eq!(in_flight(&hub, "0000000000000001"), 0, "that answer ended");

    for (body, conn) in [first, second] {
        drop(body);
        conn.abort();
    }
    until("the streams ended", || in_flight(&hub, B) == 0).await;
    assert_eq!(fetch(gw, "/v1/where").await.json()["by"], "member-2");
    a.leave();
    b.leave();
}

/// **A key held through another cluster** (§5.4): the member reached answers
/// `409` naming the holder, and the gateway answers `503` with `Retry-After`,
/// since the next attempt may land on a gateway the holder is joined to.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_holder_elsewhere_is_answered_retry() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, hub) = gateway(dumb).await;
    let _m = member(gw, 1, 100);
    until("ready", || hub.clustered("zend")).await;
    let r = fetch(gw, "/v1/held").await;
    assert_eq!(r.status, 503, "{}", r.body);
    assert_eq!(header(&r.headers, "retry-after"), "1");
    assert_eq!(hub.status(0).traffic.holder_elsewhere, 1);
}

/// **The status page** is an admin's, and with no sign-in configured nobody is.
#[tokio::test]
async fn the_status_page_is_an_admins() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, hub) = gateway(dumb).await;
    assert_eq!(fetch(gw, "/gateway").await.status, 401);
    assert_eq!(fetch(gw, "/gateway/status.json").await.status, 401);
    for command in ["drain-gateway", "undrain-gateway"] {
        let path = format!("/gateway/command/{command}");
        assert_eq!(ask(gw, "POST", &path, &[], "").await.status, 401);
    }
    let member_command = "/gateway/member/zend/0000000000000001/v1/cluster/command/drain";
    assert_eq!(ask(gw, "POST", member_command, &[], "").await.status, 401);
    assert!(!hub.draining(), "a refused command does nothing");
}

/// **The status key** reads the status and nothing else: presented, the data
/// answers; the page and the commands still refuse it, and any other key is
/// refused like no key at all. (Nor does it name anybody on a site route —
/// [`the_ops_key_reaches_every_site_route_and_no_key_leaves_the_gateway`].)
#[tokio::test]
async fn the_status_key_reads_the_status_and_nothing_else() {
    let dumb = spawn(dumb_daemon()).await;
    let key = "5a".repeat(32);
    let (gw, hub) = gateway_keyed(dumb, BearerKey::from_hex(&key), None).await;
    let bearer = format!("Bearer {key}");
    let with_key = [("authorization", bearer.as_str())];

    let status = ask(gw, "GET", "/gateway/status.json", &with_key, "").await;
    assert_eq!(status.status, 200, "{}", status.body);
    assert!(status.json()["members"].is_array(), "{}", status.body);

    let wrong = format!("Bearer {}", "5b".repeat(32));
    let refused = ask(
        gw,
        "GET",
        "/gateway/status.json",
        &[("authorization", wrong.as_str())],
        "",
    )
    .await;
    assert_eq!(refused.status, 401);

    assert_eq!(ask(gw, "GET", "/gateway", &with_key, "").await.status, 401);
    let drain = ask(gw, "POST", "/gateway/command/drain-gateway", &with_key, "").await;
    assert_eq!(drain.status, 401);
    assert!(!hub.draining());
}

/// **The ops key is honoured only from the estate's own machines.** The same
/// key, through a Cloudflare edge from a visitor on the internet, is nobody:
/// the status page is refused it, and the gateway's commands do not run.
#[tokio::test]
async fn the_ops_key_is_nobody_from_the_internet() {
    let ops = "6c".repeat(32);
    let yaml = r#"
cluster: {group_key_file: "secrets/group.key", machines_file: "../host/machines.yaml"}
sites:
  - name: zend
    hosts: ["code.test"]
    default: true
    api:
      - {prefix: /, upstream: "http://127.0.0.1:9", cluster: zend}
"#;
    let mut cfg = Config::from_yaml(yaml, content_dir()).unwrap();
    cfg.roles = Roles::new(vec![Person {
        who: Principal::Email(OPS_ADMIN.into()),
        role: Role::Admin,
    }])
    .unwrap();
    let hub = Hub::new(key(), "gw-test");
    let ops_key = BearerKey::from_hex(&ops).map(|k| OpsKey::new(k, OPS_ADMIN));
    let mut router = Builder::new(cfg)
        .cluster(Gateway::with_hub_and_keys(hub.clone(), None, ops_key))
        .router();
    let mut req = Request::post("/gateway/command/drain-gateway")
        .header("host", "code.test")
        .header("authorization", format!("Bearer {ops}"))
        .header("cf-connecting-ip", "203.0.113.9")
        .body(Body::empty())
        .unwrap();
    let edge: SocketAddr = "172.68.10.4:443".parse().unwrap();
    req.extensions_mut().insert(ConnectInfo(edge));
    let res = router.call(req).await.unwrap();
    assert_ne!(res.status(), StatusCode::OK);
    assert!(!hub.draining(), "the command did not run");
}

/// **The ops key is an admin with no session**, so an emergency needs no
/// browser: presented, the page answers, the gateway's own commands run, and
/// an upgrade command is judged on its merits — here a `raise-floor` with no
/// pending floor is refused as a conflict, not as unauthenticated. Any other
/// key is nobody, and the status key still reads only the status.
#[tokio::test]
async fn the_ops_key_is_an_admin_without_a_session() {
    let dumb = spawn(dumb_daemon()).await;
    let ops = "6c".repeat(32);
    let status = "5a".repeat(32);
    let (gw, hub) = gateway_keyed(
        dumb,
        BearerKey::from_hex(&status),
        BearerKey::from_hex(&ops),
    )
    .await;
    let bearer = format!("Bearer {ops}");
    let with_ops = [("authorization", bearer.as_str())];

    assert_eq!(ask(gw, "GET", "/gateway", &with_ops, "").await.status, 200);
    let read = ask(gw, "GET", "/gateway/status.json", &with_ops, "").await;
    assert_eq!(read.status, 200, "{}", read.body);

    let raise = ask(
        gw,
        "POST",
        "/gateway/upgrade/raise-floor",
        &with_ops,
        r#"{"app":"zend"}"#,
    )
    .await;
    assert_eq!(raise.status, 409, "judged, not refused: {}", raise.body);

    let drain = ask(gw, "POST", "/gateway/command/drain-gateway", &with_ops, "").await;
    assert_eq!(drain.status, 200, "{}", drain.body);
    assert!(hub.draining(), "the ops key's command ran");
    let undrain = ask(
        gw,
        "POST",
        "/gateway/command/undrain-gateway",
        &with_ops,
        "",
    )
    .await;
    assert_eq!(undrain.status, 200, "{}", undrain.body);
    assert!(!hub.draining());

    let wrong = format!("Bearer {}", "6d".repeat(32));
    let with_wrong = [("authorization", wrong.as_str())];
    assert_eq!(
        ask(gw, "GET", "/gateway", &with_wrong, "").await.status,
        401
    );
    let refused = ask(
        gw,
        "POST",
        "/gateway/upgrade/raise-floor",
        &with_wrong,
        r#"{"app":"zend"}"#,
    )
    .await;
    assert_eq!(refused.status, 401);

    let status_bearer = format!("Bearer {status}");
    let with_status = [("authorization", status_bearer.as_str())];
    assert_eq!(
        ask(gw, "GET", "/gateway", &with_status, "").await.status,
        401
    );
}

/// An upstream that says who the gateway named to it, and whether any
/// `Authorization` reached it.
fn witness_daemon() -> Router {
    Router::new().fallback(|headers: HeaderMap| async move {
        axum::Json(json!({
            "email": header(&headers, "x-tokera-email"),
            "provider": header(&headers, "x-tokera-provider"),
            "authorization": header(&headers, "authorization"),
        }))
    })
}

/// **The ops key is its admin on every site route too**, so a shell watches
/// what an admin sees — and neither key ever reaches the upstream: the ops key
/// is taken off what it identified, the status key off what it could not, and
/// a key nobody knows passes through untouched as the caller's own.
#[tokio::test]
async fn the_ops_key_reaches_every_site_route_and_no_key_leaves_the_gateway() {
    let witness = spawn(witness_daemon()).await;
    let ops = "6c".repeat(32);
    let status = "5a".repeat(32);
    let (gw, _hub) = gateway_keyed(
        witness,
        BearerKey::from_hex(&status),
        BearerKey::from_hex(&ops),
    )
    .await;
    for method in ["GET", "POST"] {
        let bearer = format!("Bearer {ops}");
        let with_ops = [("authorization", bearer.as_str())];
        let seen = ask(gw, method, "/plain/v1/pulse", &with_ops, "").await;
        assert_eq!(seen.status, 200, "{}", seen.body);
        let seen = seen.json();
        assert_eq!(seen["email"], OPS_ADMIN, "{method}: the admin is named");
        assert_eq!(seen["provider"], "ops-key");
        assert_eq!(
            seen["authorization"], "",
            "{method}: the ops key stays here"
        );
    }

    let bearer = format!("Bearer {status}");
    let with_status = [("authorization", bearer.as_str())];
    let seen = ask(gw, "GET", "/plain/v1/pulse", &with_status, "").await;
    let seen = seen.json();
    assert_eq!(seen["email"], "", "the status key names nobody on a site");
    assert_eq!(seen["authorization"], "", "and it stays here too");

    let other = format!("Bearer {}", "6d".repeat(32));
    let with_other = [("authorization", other.as_str())];
    let seen = ask(gw, "GET", "/plain/v1/pulse", &with_other, "").await;
    let seen = seen.json();
    assert_eq!(seen["email"], "");
    assert_eq!(seen["authorization"], other, "not the gateway's to take");
}

/// **A service key is its service on its own routes, from a trusted backend,
/// and the key never leaves the gateway** (`docs/mcp_file_tools.md` §4).
#[tokio::test]
async fn a_service_key_is_its_service_on_its_routes_only() {
    let witness = spawn(Router::new().fallback(|headers: HeaderMap| async move {
        axum::Json(json!({
            "user": header(&headers, "x-tokera-user"),
            "provider": header(&headers, "x-tokera-provider"),
            "authorization": header(&headers, "authorization"),
        }))
    }))
    .await;
    let yaml = format!(
        r#"
server: {{trusted_backends: ["127.0.0.1"]}}
cluster: {{group_key_file: "secrets/group.key", machines_file: "../host/machines.yaml"}}
sites:
  - name: zend
    hosts: ["code.test"]
    default: true
    api:
      - {{prefix: /, upstream: "http://{witness}"}}
"#
    );
    let cfg = Config::from_yaml(&yaml, content_dir()).unwrap();
    let service = "5e".repeat(32);
    let yenbot = ServiceKey::new(
        BearerKey::from_hex(&service).unwrap(),
        &ServiceKeyConfig {
            name: "yenbot".into(),
            key_file: "unused".into(),
            routes: vec!["/v1/models".into()],
            topics: ServiceTopics::default(),
        },
    );
    let gw = Gateway::with_hub_and_services(Hub::new(key(), "gw-test"), None, None, vec![yenbot]);
    let addr = spawn(Builder::new(cfg).cluster(gw).router()).await;
    let bearer = format!("Bearer {service}");
    let with_key = [("authorization", bearer.as_str())];

    let seen = ask(addr, "GET", "/v1/models", &with_key, "").await.json();
    assert_eq!(seen["user"], "service:yenbot");
    assert_eq!(seen["provider"], "service-key");
    assert_eq!(seen["authorization"], "", "the key stays at the gateway");

    let seen = ask(addr, "GET", "/v1/conversations", &with_key, "")
        .await
        .json();
    assert_eq!(seen["user"], "", "not a route the key names");
    assert_eq!(seen["authorization"], "", "and still never forwarded");
}

/// **The cluster socket** refuses an app that is none of the three, and a
/// request that is not an HTTP/1.1 upgrade.
#[tokio::test]
async fn the_endpoint_refuses_what_cannot_be_a_member() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, _hub) = gateway(dumb).await;
    assert_eq!(fetch(gw, "/v1/cluster/other").await.status, 404);
    // A plain GET with no upgrade is refused by the WebSocket handshake.
    assert_eq!(fetch(gw, "/v1/cluster/zend").await.status, 400);
}

/// **Which member a request came from** (§9.3): a request a member's own
/// stream carried reaches the member it is routed to naming the sender; a
/// client claiming to be a member is not believed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_a_members_own_stream_names_it() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, hub) = gateway(dumb).await;
    let m = member(gw, 3, 100);
    until("joined", || hub.status(0).members.len() == 1).await;
    until("clustered", || hub.clustered("zend")).await;

    let forged = ask(
        gw,
        "GET",
        "/v1/where",
        &[("x-tokera-from-member", "00000000000000aa")],
        "",
    )
    .await;
    assert_eq!(forged.json()["from_member"], "", "{}", forged.body);

    let conn = m.app.open_up().expect("a socket to open a stream on");
    let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(conn))
        .await
        .unwrap();
    tokio::spawn(connection);
    let res = sender
        .send_request(
            Request::get("/v1/where")
                .header("host", "code.test")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let got: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(got["from_member"], "0000000000000003");
    m.leave();
}

/// **A member dialling the real endpoint** over a real WebSocket is joined.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_member_dialling_in_is_joined() {
    let dumb = spawn(dumb_daemon()).await;
    let (gw, _hub) = gateway(dumb).await;
    let m = member(gw, 1, 100);
    until("joined", || m.app.link() == Link::Joined).await;
    m.leave();
}
