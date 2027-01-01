//! GUI/API integration harness.
//!
//! Boots zend as the host serves it — the host's shared endpoints and zend's
//! own routes in one router, behind the host's `web` server with the UIs picked
//! by host name and read from disk — on an ephemeral port, with a model-less
//! [`ZendSession`], and drives it over real HTTP/WS. The model only loads on
//! `start_loading`, so everything here runs with no GPU and no GGUF on disk —
//! this is the live-daemon contract gate for the GUI (docs/zend_ui_redesign.md
//! §7) and runs in CPU CI.
//!
//! What it proves end-to-end against a running server:
//!   * the server serves zend's GUI shell, its `zend-api.*` seam scripts, and
//!     the shared front-end at `/common/`, from `zend/web/` on disk,
//!   * `/v1/status`, `/v1/me` and `/v1/conversations` answer with the shapes
//!     the live adapter consumes — zend's own fields under `tenants.zend`,
//!   * unknown paths 404 and model-gated writes return 503,
//!   * `/ws/logs` frames each line as structured JSON
//!     `{ts,level,target,msg,tenant,seq}` over a real WebSocket.

use std::io::Write;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use host::access::LocalSignin;
use host::endpoints::{declared, routes, Shared};
use host::logs::LogBus;
use host::model::ModelView;
use host::open_routes::listed;
use host::run::merge_routes;
use host::server::{builder, Listen};
use host::stopping::Stopping;
use host::telemetry::Telemetry;
use host::ui::{build_id, COMMON};
use host::Reports;
use web::auth::{Role, Roles};
use web::log_file::RotatingFileLog;
use web::Roots;
use zend::api;
use zend::config::DaemonConfig;
use zend::model::MODEL;
use zend::session::ZendSession;
use zend::tenant::{zend_ui, ZendReports, WEB};

struct Harness {
    addr: SocketAddr,
    /// The log file feeding the host's bus, as the process's subscriber writes
    /// it.
    log: RotatingFileLog,
    _tmp: tempfile::TempDir,
}

/// Boot the assembled server on `127.0.0.1:0` and return the bound address.
/// The temp workspace + log bus are kept alive by the returned guard.
async fn boot() -> Harness {
    let tmp = tempfile::tempdir().expect("tempdir");
    // `boss` is the admin and `friend` a user, so a test can say which caller
    // it means by which subject it sends; any other subject is a guest.
    let roles: Roles = serde_yaml::from_str(
        "people:\n  - sub: boss\n    role: admin\n  - sub: friend\n    role: user\n",
    )
    .unwrap();
    let mut config =
        DaemonConfig::new(zend::workspace::single_repo(tmp.path(), "project").expect("workspace"));
    // The session reads the same table the routes are graded by, as the tenant
    // hands it over at start (`zend::tenant`).
    config.roles = roles.clone();
    let session = Arc::new(ZendSession::new(config));
    let log = LogBus::new(&["zend"]);
    let log_file = RotatingFileLog::new(tmp.path(), "harness.log").expect("log file");
    log.attach(&log_file);
    let shared = Arc::new(Shared {
        started_at_ms: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64,
        build: build_id(&[&WEB, &COMMON], "harness"),
        model: ModelView::of_model(&MODEL),
        tenants: vec![(
            "zend",
            Arc::new(ZendReports::new(Arc::clone(&session))) as Arc<dyn Reports>,
        )],
        log: Arc::clone(&log),
        telemetry: Telemetry::new(ModelView::of_model(&MODEL)),
        roles: roles.clone(),
        cluster: None,
        stopping: Arc::new(Stopping::new()),
        host: "harness".into(),
    });
    let all = merge_routes(
        routes(shared, Roots::embedded(&[&COMMON])),
        vec![("zend", api::routes(session, roles))],
    )
    .expect("zend's routes do not overlap the host's");
    let listen = Listen {
        bind: "127.0.0.1".parse().unwrap(),
        port: 0,
        tls_port: None,
        gateways: Vec::new(),
    };
    let app = builder(
        &listen,
        &[("zend", zend_ui())],
        all.router,
        LocalSignin::default(),
        None,
    )
    .expect("the site table builds")
    .router();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local_addr");
    tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    Harness {
        addr,
        log: log_file,
        _tmp: tmp,
    }
}

/// A client signed in as `sub`, on the gateway's headers — a loopback peer is
/// trusted to state them.
fn signed_in(sub: &str) -> reqwest::Client {
    let mut h = reqwest::header::HeaderMap::new();
    h.insert("x-tokera-user", sub.parse().unwrap());
    h.insert("x-tokera-provider", "google".parse().unwrap());
    reqwest::Client::builder()
        .default_headers(h)
        .build()
        .unwrap()
}

/// **zend's conversations and chat are the role table's people's**: signed
/// out they ask for a sign-in, and a guest — signed in, not listed — is
/// refused. Nothing a stranger sends reaches the model or lists a
/// conversation.
#[tokio::test]
async fn conversations_and_chat_are_the_tables_people_only() {
    let hz = boot().await;
    let base = format!("http://{}", hz.addr);
    let chat = serde_json::json!({ "model": "zen-code", "conv_id": "c1", "messages": [] });
    for (who, client, status) in [
        ("signed out", reqwest::Client::new(), 401),
        ("a guest", signed_in("stranger"), 403),
    ] {
        let r = client
            .get(format!("{base}/v1/conversations"))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), status, "{who} listed conversations");
        let r = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&chat)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), status, "{who} reached chat");
        let r = client
            .get(format!("{base}/v1/conversations/c1/files"))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), status, "{who} read a conversation's files");
        let r = client
            .get(format!("{base}/v1/models"))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), status, "{who} read the model list");
    }
}

/// **A caller nobody has named is refused on every route of zend's and the
/// host's but the listed ones**, asked over HTTP method by method — and a
/// caller who names themselves through a page or under a name that is not this
/// server's is nobody.
#[tokio::test]
async fn an_anonymous_caller_reaches_only_the_open_routes() {
    let hz = boot().await;
    let base = format!("http://{}", hz.addr);
    let client = reqwest::Client::new();
    let mut tables = api::declared(Roles::default());
    tables.extend(declared(Roles::default()));
    for g in &tables {
        for method in &g.methods {
            let uri = g.example();
            let ask = || client.request(method.parse().unwrap(), format!("{base}{uri}"));
            let anonymous = ask().send().await.unwrap().status();
            let forged = ask()
                .header("x-tokera-user", "boss")
                .header("x-tokera-provider", "google")
                .header("sec-fetch-site", "cross-site")
                .send()
                .await
                .unwrap()
                .status();
            if g.min > Role::Unauthenticated {
                assert_eq!(anonymous, 401, "{method} {uri}");
                assert_eq!(forged, 401, "{method} {uri} believed a forged name");
            } else {
                assert!(listed(g), "{method} {uri} is open and not listed");
            }
        }
    }
}

#[tokio::test]
async fn serves_gui_shell_and_seam_scripts() {
    let hz = boot().await;
    let base = format!("http://{}", hz.addr);
    let client = reqwest::Client::new();

    // GUI shell at root
    let r = client.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let ct = r
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    assert!(ct.contains("text/html"), "content-type was {ct}");
    let body = r.text().await.unwrap();
    assert!(body.contains("id=\"app\""), "shell missing #app root");
    assert!(
        body.contains("zend-api.js"),
        "shell missing seam script tag"
    );

    // the seam scripts the GUI loads must all be served, and the shared
    // front-end at `/common/`
    for path in [
        "zend-api.js",
        "zend-api.mock.js",
        "zend-api.live.js",
        "favicon.png",
        "common/base.css",
        "common/lib/dom.js",
        "common/lib/estate.css",
    ] {
        let r = client.get(format!("{base}/{path}")).send().await.unwrap();
        assert_eq!(r.status(), 200, "asset {path} not served");
    }
    // a pretty URL resolves to its page
    let r = client.get(format!("{base}/perf")).send().await.unwrap();
    assert_eq!(r.status(), 200);
}

#[tokio::test]
async fn model_independent_api_contract() {
    let hz = boot().await;
    let base = format!("http://{}", hz.addr);
    let client = reqwest::Client::new();

    // status answers with a `state` field even before any model load, and
    // zend's own line under its name
    let r = client
        .get(format!("{base}/v1/status"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let v: serde_json::Value = r.json().await.unwrap();
    assert_eq!(v["state"], "loading", "status: {v}");
    assert_eq!(v["loading"]["current"], "pack", "status: {v}");
    assert_eq!(v["tenants"]["zend"]["state"], "loading", "status: {v}");
    assert!(
        v["tenants"]["zend"].get("ingest_backlog").is_some(),
        "zend's line carries its backlog: {v}"
    );
    // build id for the hot-reload check (frontend force-reloads when it changes)
    assert!(
        v.get("build")
            .and_then(|b| b.as_str())
            .is_some_and(|s| s.len() == 16),
        "status missing build id: {v}"
    );

    // signed out is an answer: the role, and zend's modes for it
    let r = client.get(format!("{base}/v1/me")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let v: serde_json::Value = r.json().await.unwrap();
    assert_eq!(
        v,
        serde_json::json!({
            "role": "unauthenticated",
            "tenants": {"zend": {"tool_modes": ["none", "restricted"], "default_tools": "restricted"}},
        })
    );

    // Everything below is the admin's: zend's conversations and chat are the
    // role table's people's (`conversations_and_chat_are_the_tables_people_only`),
    // and the conversations these name no owner, which makes them an admin's.
    let client = signed_in("boss");

    // conversations: model-less + empty tempdir -> an empty list, well-shaped
    let r = client
        .get(format!("{base}/v1/conversations"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let v: serde_json::Value = r.json().await.unwrap();
    assert!(
        v["conversations"].is_array(),
        "conversations not an array: {v}"
    );

    // an unknown asset -> 404; an unknown API path -> 404
    for path in ["no-such-asset.js", "v1/no-such-route"] {
        let r = client.get(format!("{base}/{path}")).send().await.unwrap();
        assert_eq!(r.status(), 404, "{path}");
    }

    // the substrate views are an admin's: signed out, refused; a user, refused
    let r = reqwest::Client::new()
        .get(format!("{base}/v1/substrate/zend/system-prompt"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 401);
    let r = signed_in("friend")
        .get(format!("{base}/v1/substrate/zend/system-prompt"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 403);

    // **A turn must name its conversation.** There is no default conversation
    // for unaddressed turns to accumulate on, so a chat request without a
    // `conv_id` is refused outright rather than filed somewhere. Checked here
    // rather than in a unit test because the refusal is the handler's, and it
    // has to happen before the session is touched — which is why it answers
    // 400 with no engine loaded, where every model-gated route below answers
    // 503.
    for body in [
        serde_json::json!({ "model": "zen-code", "messages": [] }),
        serde_json::json!({ "model": "zen-code", "conv_id": "   ", "messages": [] }),
    ] {
        let r = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 400, "expected a refusal for {body}");
        let v: serde_json::Value = r.json().await.unwrap();
        assert_eq!(v["error"]["code"], "missing_conv_id", "body was {v}");
        assert_eq!(v["error"]["param"], "conv_id", "body was {v}");
    }

    // `passthrough` carries the client's own context and never reaches the
    // substrate, so it names no conversation and must not be refused for it.
    // Model-gated like every other engine route, hence 503 and not 400.
    let r = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({ "model": "passthrough", "messages": [] }))
        .send()
        .await
        .unwrap();
    assert_ne!(r.status(), 400, "passthrough must not require a conv_id");

    // archive is a model-gated write -> 503 when no engine is loaded
    let r = client
        .post(format!("{base}/v1/conversations/whatever/archive"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 503);

    // conversation history is model-gated -> 503 without an engine
    let r = client
        .get(format!("{base}/v1/conversations/whatever"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 503);

    // so is the projection panel's data: one point in full, and the context
    // for a point the client already holds
    let r = client
        .get(format!("{base}/v1/conversations/whatever/projections/0/0"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 503);
    let r = client
        .post(format!(
            "{base}/v1/conversations/whatever/projection-context"
        ))
        .json(&serde_json::json!({ "turns": [] }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 503);
}

/// A conversation's files are its substrate's (`docs/replicated_substrate.md`
/// §10.2): until the model and its substrate load, every files route
/// answers `503`.
#[tokio::test]
async fn conversation_files_wait_for_the_substrate() {
    let hz = boot().await;
    let base = format!("http://{}", hz.addr);
    // `c1` names no owner, so it is the admin's to open.
    let client = signed_in("boss");
    let r = client
        .get(format!("{base}/v1/conversations/c1/files"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 503);
    let form = reqwest::multipart::Form::new().part(
        "file",
        reqwest::multipart::Part::text("fn main() {}\n").file_name("main.rs"),
    );
    let r = client
        .post(format!("{base}/v1/conversations/c1/files"))
        .multipart(form)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 503);
    let r = client
        .get(format!("{base}/v1/conversations/c1/files/7"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 503);
    let r = client
        .delete(format!("{base}/v1/conversations/c1/files/7"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 503);
}

/// The logs are an admin's: they hold every caller's lines and name paths on
/// this host. Anyone else is refused, the socket's upgrade and the search
/// alike, with a status the browser can read.
#[tokio::test]
async fn the_logs_are_refused_to_anyone_but_an_admin() {
    let hz = boot().await;
    for (client, status) in [
        (reqwest::Client::new(), 401),
        (signed_in("someone"), 403),
        (signed_in("friend"), 403),
    ] {
        for path in ["/ws/logs", "/v1/logs?limit=1"] {
            let r = client
                .get(format!("http://{}{path}", hz.addr))
                .send()
                .await
                .unwrap();
            assert_eq!(r.status(), status, "{path}");
        }
    }
    let r = signed_in("boss")
        .get(format!("http://{}/v1/logs?limit=1", hz.addr))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
}

#[tokio::test]
async fn ws_logs_streams_structured_json() {
    use futures_util::StreamExt;
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;

    let mut hz = boot().await;

    // One formatted line into the log file, as the subscriber writes it.
    writeln!(
        hz.log,
        "2026-01-01T00:00:01.0Z  INFO zend::harness: structured frame check"
    )
    .unwrap();

    // Signed in, on the gateway's headers — a loopback peer is trusted.
    let mut req = format!("ws://{}/ws/logs", hz.addr)
        .into_client_request()
        .unwrap();
    req.headers_mut()
        .insert("x-tokera-user", "boss".parse().unwrap());
    req.headers_mut()
        .insert("x-tokera-provider", "google".parse().unwrap());
    let (mut ws, _resp) = tokio_tungstenite::connect_async(req)
        .await
        .expect("ws connect");

    // The first replayed frame is our line, read back from the file, framed as
    // structured JSON. A replayed line carries no bus position.
    let msg = ws.next().await.expect("a frame").expect("frame ok");
    let text = msg.into_text().expect("text frame");
    let v: serde_json::Value = serde_json::from_str(&text).expect("frame is JSON");
    for field in ["ts", "level", "target", "msg", "tenant", "seq"] {
        assert!(v.get(field).is_some(), "frame missing {field}: {v}");
    }
    assert_eq!(v["level"], "INFO");
    assert_eq!(v["target"], "zend::harness");
    assert_eq!(v["tenant"], "zend");
    assert_eq!(v["msg"], "structured frame check");
    assert_eq!(v["seq"], 0);
}
